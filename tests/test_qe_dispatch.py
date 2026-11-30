from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from relaxgen.dispatch import qe_dispatch
from relaxgen.dispatch.qe_dispatch import (
    JobInfo, QueuedJob, failed_attempt, take_over_from_cpu, tick, worker, write_json_atomic, zero_progress,
)

NOW = datetime(2026, 10, 22, 12, 0, 0)


class FakeSlurm:
    def __init__(self, waits: dict[str, list[float]] | None = None) -> None:
        self.jobs: dict[str, JobInfo] = {}
        self.waits = waits or {}
        self.submitted: list[list[str]] = []
        self.cancelled: list[str] = []
        self.others: list[QueuedJob] = []
        self.balances: dict[str, float] = {}
        self.next_id = 1000

    def available_su(self, account):
        return self.balances.get(account)

    def active_jobs(self, name: str) -> dict[str, JobInfo]:
        return {k: j for k, j in self.jobs.items() if j.state in {"PENDING", "RUNNING"}}

    def finished_jobs(self, keys):
        return {k: self.jobs[k] for k in keys if k in self.jobs}

    def recent_waits(self, partitions):
        return [w for p in partitions for w in self.waits.get(p, [])]

    def submit(self, command):
        self.next_id += 1
        self.submitted.append(list(command))
        index = next(arg for arg in command if arg.startswith("--array=")).split("=")[1]
        reason = "JobHeldUser" if "--hold" in command else "Priority"
        self.jobs[f"{self.next_id}_{index}"] = JobInfo(f"{self.next_id}_{index}", "PENDING", NOW, None, reason=reason)
        return str(self.next_id)

    def cancel(self, keys):
        self.cancelled.extend(keys)
        for key in keys:
            self.jobs[key].state = "CANCELLED"

    def pending_jobs(self, partitions):
        campaign = [QueuedJob(k, "qd_test", j.reason, True, frozenset(), frozenset())
                    for k, j in self.jobs.items() if j.state == "PENDING"]
        return campaign + self.others

    def hold(self, keys):
        for key in keys:
            self.jobs[key].reason = "JobHeldUser"

    def release(self, keys):
        for key in keys:
            self.jobs[key].reason = "Priority"

    def job_nodes(self, keys):
        return {k: self.nodes[k] for k in keys if k in getattr(self, "nodes", {})}

    def exclude_nodes(self, key, nodes):
        self.__dict__.setdefault("exclusions", {})[key] = list(nodes)


def backend(name, kind, *, max_jobs, cores=0, runtime=3000.0, wait=600.0, check=None, partitions=None):
    return {
        "name": name, "kind": kind, "launcher": "slurm/run_qe_scf_cpu_slurm_uva.sh",
        "sbatch_args": [], "env": {}, "max_jobs": max_jobs, "cores": cores,
        "wait_partitions": partitions or [name], "runtime_prior_seconds": runtime,
        "wait_prior_seconds": wait, "check": check,
    }


class SlurmCLITest(unittest.TestCase):
    def test_array_element_cancelled_before_it_started_is_seen_as_finished(self):
        output = ("21910895_[387]|CANCELLED by 15986613|2026-10-24T10:00:00|None|standard-afton\n"
                  "21905996_389|COMPLETED|2026-10-24T09:00:00|2026-10-24T09:30:00|standard-afton\n")
        with mock.patch.object(qe_dispatch.SlurmCLI, "_run", return_value=output) as run:
            jobs = qe_dispatch.SlurmCLI("me").finished_jobs(["21910895_387", "21905996_389"])
        # "sacct -j 21910895_387" lists nothing for an element that never started.
        self.assertIn("21905996,21910895", run.call_args[0][0])
        self.assertEqual(jobs["21910895_387"].state, "CANCELLED")
        self.assertEqual(jobs["21905996_389"].state, "COMPLETED")

    def test_pending_jobs_parses_gpu_requests_and_constraints(self):
        output = ("6782961_25|qd_cs_b01|Priority|gres/gpu:1|N/A|cpu:4|h100_94gb|a100_80gb|\n"
                  "6790001|eval_x|Resources|gres/gpu:a100:2|N/A|N/A|(null)|\n"
                  "6790002|prep|Priority|N/A|N/A|N/A|(null)|\n")
        with mock.patch.object(qe_dispatch.SlurmCLI, "_run", return_value=output):
            relax, evaluation, cpu_only = qe_dispatch.SlurmCLI("me").pending_jobs(["gpu"])
        self.assertEqual(relax.features, {"h100_94gb", "a100_80gb"})
        self.assertEqual((evaluation.gpu, evaluation.gpu_types, evaluation.features), (True, {"a100"}, set()))
        self.assertFalse(cpu_only.gpu)


class DispatchTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.dispatch = root / "dispatch"
        tasks = []
        for index in range(10):
            task_dir = root / "tasks" / f"{index:04d}"
            task_dir.mkdir(parents=True)
            tasks.append({"task_index": index, "status": str(task_dir / "status.json")})
        self.tasks = tasks
        self.manifest = root / "scf_manifest.json"
        write_json_atomic(self.manifest, {"tasks": tasks})
        for sub in ("claims", "events", "slurm"):
            (self.dispatch / sub).mkdir(parents=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def configure(self, backends, budget=1000):
        write_json_atomic(self.dispatch / "config.json", {
            "manifest": str(self.manifest), "job_name": "qd_test", "max_attempts": 2,
            "claim_stale_seconds": 900, "cpu_core_budget": budget, "cpu_preference_margin": 1.0,
            "check_tolerances": {"energy_mev": 0.1, "max_force_ev_per_angstrom": 1e-3},
            "backends": backends,
        })

    def submitted_backends(self, summary):
        return [(d["task"], d["backend"]) for d in summary["decisions"] if d["action"] == "submit"]

    def test_gpu_fills_head_and_unchecked_cpu_stays_off(self):
        check = {"summary": str(Path(self.tmp.name) / "missing" / "backend_check_summary.json"), "task_index": 0}
        self.configure([backend("gpu", "gpu", max_jobs=3),
                        backend("cpu", "cpu", max_jobs=4, cores=168, runtime=100, wait=0, check=check)])
        summary = tick(self.dispatch, FakeSlurm(), now=NOW)
        self.assertEqual(self.submitted_backends(summary), [(0, "gpu"), (1, "gpu"), (2, "gpu")])
        cpu = next(b for b in summary["backends"] if b["name"] == "cpu")
        self.assertFalse(cpu["enabled"])

    def test_stop_file_blocks_ticks_until_removed(self):
        self.configure([backend("gpu", "gpu", max_jobs=3)])
        slurm = FakeSlurm()
        (self.dispatch / "STOP").touch()
        self.assertEqual(tick(self.dispatch, slurm, now=NOW), {"skipped": "STOP file present"})
        self.assertEqual(slurm.submitted, [])
        (self.dispatch / "STOP").unlink()
        self.assertEqual(len(self.submitted_backends(tick(self.dispatch, slurm, now=NOW))), 3)

    def test_job_logs_go_to_log_dir_when_config_sets_it(self):
        self.configure([backend("gpu", "gpu", max_jobs=1)])
        config = json.loads((self.dispatch / "config.json").read_text())
        log_dir = Path(self.tmp.name) / "logs"
        write_json_atomic(self.dispatch / "config.json", {**config, "log_dir": str(log_dir)})
        slurm = FakeSlurm()
        tick(self.dispatch, slurm, now=NOW)
        self.assertIn(f"--output={log_dir}/%x-%A_%a.out", slurm.submitted[-1])
        self.assertIn(f"--error={log_dir}/%x-%A_%a.err", slurm.submitted[-1])

    def test_cpu_takes_tail_when_gpu_queue_is_slow(self):
        # GPU: 2 slots, 1 h runs, 10 h wait.  CPU: 2 h total, two 168-core jobs fit the budget.
        self.configure(
            [backend("gpu", "gpu", max_jobs=2, runtime=3600, wait=36000),
             backend("cpu", "cpu", max_jobs=5, cores=168, runtime=3600, wait=3600)],
            budget=400,
        )
        summary = tick(self.dispatch, FakeSlurm(), now=NOW)
        cpu_tasks = sorted(t for t, b in self.submitted_backends(summary) if b == "cpu")
        self.assertEqual(cpu_tasks, [8, 9])
        gpu_tasks = sorted(t for t, b in self.submitted_backends(summary) if b == "gpu")
        self.assertEqual(gpu_tasks, [0, 1])

    def test_gpu_capped_at_zero_jobs_leaves_every_unit_to_cpu(self):
        self.configure(
            [backend("gpu", "gpu", max_jobs=0, runtime=3000, wait=600),
             backend("cpu", "cpu", max_jobs=10, cores=84, runtime=3600, wait=3600)],
        )
        summary = tick(self.dispatch, FakeSlurm(), now=NOW)
        self.assertEqual(sorted(self.submitted_backends(summary)), [(i, "cpu") for i in range(10)])

    def test_real_waits_override_priors(self):
        self.configure([backend("gpu", "gpu", max_jobs=1, wait=99999, partitions=["gpu-a100"])])
        summary = tick(self.dispatch, FakeSlurm(waits={"gpu-a100": [60, 300, 600]}), now=NOW)
        self.assertEqual(summary["backends"][0]["wait_seconds"], 300)

    def yielding_gpu(self, max_jobs=3):
        rule = {"partitions": ["gpu"], "features": ["h100_94gb", "a100_80gb"], "gres_types": ["a100"]}
        self.configure([{**backend("gpu", "gpu", max_jobs=max_jobs), "yield_to": rule}])

    def holds(self, summary, action):
        return sorted(k for d in summary["decisions"] if d["action"] == action for k in d["jobs"])

    def test_queued_jobs_are_held_while_another_gpu_job_of_the_user_waits(self):
        self.yielding_gpu(max_jobs=3)
        slurm = FakeSlurm()
        tick(self.dispatch, slurm, now=NOW)
        first = sorted(slurm.jobs)
        slurm.others = [QueuedJob("7000", "eval_x", "Priority", True, frozenset(), frozenset())]
        summary = tick(self.dispatch, slurm, now=NOW + timedelta(minutes=10))
        self.assertEqual(self.holds(summary, "hold"), first)
        self.assertEqual(summary["backends"][0]["yielding_to"], ["7000"])
        # A job submitted while yielding is queued held.
        slurm.jobs[first[0]].state = "COMPLETED"
        write_json_atomic(Path(self.tasks[0]["status"]), {"scientifically_converged": True})
        summary = tick(self.dispatch, slurm, now=NOW + timedelta(minutes=20))
        self.assertEqual(self.submitted_backends(summary), [(3, "gpu")])
        self.assertIn("--hold", slurm.submitted[-1])
        # Once the other job has started, every hold placed here is lifted.
        slurm.others = []
        summary = tick(self.dispatch, slurm, now=NOW + timedelta(minutes=30))
        self.assertEqual(self.holds(summary, "release"), sorted(k for k, j in slurm.jobs.items() if j.state == "PENDING"))
        self.assertTrue(all(j.reason == "Priority" for j in slurm.jobs.values() if j.state == "PENDING"))

    def test_jobs_that_cannot_use_the_backend_gpus_are_not_yielded_to(self):
        self.yielding_gpu()
        slurm = FakeSlurm()
        none = frozenset()
        slurm.others = [
            QueuedJob("7001", "rtx", "Priority", True, none, frozenset({"rtx_6000"})),
            QueuedJob("7002", "a40", "Resources", True, frozenset({"nvidia_a40"}), none),
            QueuedJob("7003", "held", "JobHeldUser", True, none, none),
            QueuedJob("7004", "after", "Dependency", True, none, none),
            QueuedJob("7005", "cpu", "Priority", False, none, none),
        ]
        summary = tick(self.dispatch, slurm, now=NOW)
        self.assertEqual(summary["backends"][0]["yielding_to"], [])
        self.assertFalse(any("--hold" in command for command in slurm.submitted))

    def test_other_dispatch_campaigns_are_not_yielded_to(self):
        rule = {"partitions": ["gpu"], "features": [], "gres_types": [], "peer_prefixes": ["qd_"]}
        self.configure([{**backend("gpu", "gpu", max_jobs=1), "yield_to": rule}])
        slurm = FakeSlurm()
        slurm.others = [QueuedJob("7006", "qd_other_batch", "Priority", True, frozenset(), frozenset())]
        summary = tick(self.dispatch, slurm, now=NOW)
        self.assertEqual(summary["backends"][0]["yielding_to"], [])
        slurm.others.append(QueuedJob("7007", "eval_x", "Priority", True, frozenset(), frozenset()))
        summary = tick(self.dispatch, slurm, now=NOW + timedelta(minutes=10))
        self.assertEqual(summary["backends"][0]["yielding_to"], ["7007"])

    def test_a_hold_placed_by_hand_is_not_released(self):
        self.yielding_gpu(max_jobs=1)
        slurm = FakeSlurm()
        tick(self.dispatch, slurm, now=NOW)
        (key,) = slurm.jobs
        slurm.jobs[key].reason = "JobHeldUser"
        summary = tick(self.dispatch, slurm, now=NOW + timedelta(minutes=10))
        self.assertEqual(self.holds(summary, "release"), [])
        self.assertEqual(slurm.jobs[key].reason, "JobHeldUser")

    def test_twins_of_claimed_and_done_units_are_cancelled(self):
        self.configure([backend("gpu", "gpu", max_jobs=10)])
        slurm = FakeSlurm()
        tick(self.dispatch, slurm, now=NOW)
        (self.dispatch / "claims" / "0.json").write_text(json.dumps({"job_key": "x"}))
        write_json_atomic(Path(self.tasks[1]["status"]), {"scientifically_converged": True})
        summary = tick(self.dispatch, slurm, now=NOW + timedelta(minutes=5))
        cancelled = next(d for d in summary["decisions"] if d["action"] == "cancel_twins")["jobs"]
        self.assertEqual(sorted(k.split("_")[1] for k in cancelled), ["0", "1"])
        self.assertEqual(summary["done"], 1)
        self.assertEqual(summary["running"], 1)

    def test_withdrawn_units_lose_every_job_and_are_not_resubmitted(self):
        self.configure([backend("gpu", "gpu", max_jobs=10)])
        slurm = FakeSlurm()
        tick(self.dispatch, slurm, now=NOW)
        running = next(k for k in slurm.jobs if k.endswith("_3"))
        slurm.jobs[running].state = "RUNNING"
        (self.dispatch / "claims" / "3.json").write_text(json.dumps({"job_key": running, "backend": "gpu"}))
        self.tasks[3]["withdrawn"] = self.tasks[4]["withdrawn"] = True
        write_json_atomic(self.manifest, {"tasks": self.tasks})
        summary = tick(self.dispatch, slurm, now=NOW + timedelta(minutes=10))
        cancelled = next(d for d in summary["decisions"] if d["action"] == "cancel_twins")["jobs"]
        self.assertEqual(sorted(k.split("_")[1] for k in cancelled), ["3", "4"])
        self.assertEqual(summary["withdrawn"], 2)
        self.assertEqual(summary["running"], 0)
        summary = tick(self.dispatch, slurm, now=NOW + timedelta(minutes=20))
        self.assertNotIn(3, [t for t, _ in self.submitted_backends(summary)])
        self.assertNotIn(4, [t for t, _ in self.submitted_backends(summary)])

        marker = Path(self.tmp.name) / "ran"
        args = argparse.Namespace(dispatch_dir=self.dispatch, task_index=4, backend="gpu",
                                  child=["touch", str(marker)])
        self.assertEqual(worker(args, slurm=slurm), 0)
        self.assertFalse(marker.exists())

    def test_stale_claim_without_running_job_is_released(self):
        self.configure([backend("gpu", "gpu", max_jobs=0)])
        claim = self.dispatch / "claims" / "3.json"
        claim.write_text(json.dumps({"job_key": "gone_3"}))
        old = time.time() - 3600
        os.utime(claim, (old, old))
        summary = tick(self.dispatch, FakeSlurm(), now=NOW)
        self.assertFalse(claim.exists())
        self.assertIn("release_stale_claim", [d["action"] for d in summary["decisions"]])

    def test_backend_below_its_account_floor_stops_and_drops_queued_jobs(self):
        paid = {**backend("gpu", "gpu", max_jobs=3), "sbatch_args": ["--account=paid"], "min_balance_su": 1000}
        self.configure([paid])
        slurm = FakeSlurm()
        slurm.balances["paid"] = 5000.0
        tick(self.dispatch, slurm, now=NOW)
        queued = sorted(slurm.jobs)
        self.assertEqual(len(queued), 3)
        slurm.jobs[queued[0]].state = "RUNNING"
        slurm.balances["paid"] = 900.0
        summary = tick(self.dispatch, slurm, now=NOW + timedelta(minutes=10))
        self.assertEqual(self.submitted_backends(summary), [])
        self.assertEqual(sorted(slurm.cancelled), queued[1:])     # the running job keeps going
        self.assertFalse(summary["backends"][0]["enabled"])
        slurm.balances.pop("paid")                                # an unreadable balance also stops it
        self.assertEqual(self.submitted_backends(tick(self.dispatch, slurm, now=NOW + timedelta(minutes=20))), [])

    def test_allowed_accounts_never_spills_onto_another_account(self):
        paid = {**backend("gpu", "gpu", max_jobs=2), "sbatch_args": ["--account=paid"], "min_balance_su": 1000}
        self.configure([paid, backend("cpu", "cpu", max_jobs=4)])   # cpu charges the default account
        config = json.loads((self.dispatch / "config.json").read_text())
        write_json_atomic(self.dispatch / "config.json", {**config, "allowed_accounts": ["paid"]})
        slurm = FakeSlurm()
        slurm.balances["paid"] = 5000.0
        self.assertEqual({b for _, b in self.submitted_backends(tick(self.dispatch, slurm, now=NOW))}, {"gpu"})
        slurm.balances["paid"] = 10.0                                # out of funds: nothing goes anywhere
        summary = tick(self.dispatch, slurm, now=NOW + timedelta(minutes=10))
        self.assertEqual(self.submitted_backends(summary), [])
        self.assertFalse(any(b["enabled"] for b in summary["backends"]))

    def crash(self, task, job, minutes_ago=5):
        finished = (NOW - timedelta(minutes=minutes_ago)).astimezone(timezone.utc).isoformat()
        write_json_atomic(self.dispatch / "events" / f"{task}__{job}.json",
                          {"task_index": task, "backend": "cpu", "outcome": "ran", "converged": False,
                           "return_code": 1, "progress_frames": None, "failure_kind": "error",
                           "wall_seconds": 40.0, "finished_utc": finished, "job_key": job, "host": "n1"})

    def configure_guard(self, max_jobs=4):
        self.configure([backend("cpu", "cpu", max_jobs=max_jobs, cores=10)])
        config = json.loads((self.dispatch / "config.json").read_text())
        write_json_atomic(self.dispatch / "config.json", {**config, "bad_node_guard": {"min_failures": 3}})

    def test_bad_node_is_excluded_then_retried_after_48_hours(self):
        self.configure_guard()
        slurm = FakeSlurm()
        slurm.jobs["900_9"] = JobInfo("900_9", "PENDING", NOW, None)                 # queued before the crashes
        state = {"units": {"9": {"submissions": [{"backend": "cpu", "job_key": "900_9", "state": "PENDING",
                                                  "submitted_at": NOW.isoformat()}],
                                 "failed": False}}}
        write_json_atomic(self.dispatch / "state.json", state)
        # Three 2-node jobs crash at startup; bad node n1 is in all, each partner in one.
        slurm.nodes = {"1_1": ["n1", "a"], "2_1": ["n1", "b"], "3_1": ["n1", "c"]}
        for job in slurm.nodes:
            self.crash(1, job)
        summary = tick(self.dispatch, slurm, now=NOW)
        self.assertEqual([d["node"] for d in summary["decisions"] if d["action"] == "exclude_node"], ["n1"])
        self.assertEqual(summary["failed"], 0)                              # crashes did not use up attempts
        self.assertTrue(all("--exclude=n1" in cmd for cmd in slurm.submitted))
        self.assertEqual(slurm.exclusions["900_9"], ["n1"])                  # queued job moved off n1 too
        later = tick(self.dispatch, slurm, now=NOW + timedelta(hours=47))
        self.assertEqual(later["excluded_nodes"], {"n1": (NOW + timedelta(hours=48)).isoformat()})
        retried = tick(self.dispatch, slurm, now=NOW + timedelta(hours=48, minutes=1))
        self.assertEqual([d["node"] for d in retried["decisions"] if d["action"] == "retry_node"], ["n1"])
        self.assertEqual(retried["excluded_nodes"], {})
        self.assertEqual(slurm.exclusions["900_9"], [])                      # and allowed back onto n1

    def test_two_startup_crashes_or_old_ones_exclude_nothing(self):
        self.configure_guard()
        slurm = FakeSlurm()
        slurm.nodes = {"1_1": ["n1"], "2_1": ["n1"], "3_1": ["n1"]}
        self.crash(1, "1_1"); self.crash(1, "2_1")
        self.crash(1, "3_1", minutes_ago=120)                                # outside the 1 h window
        summary = tick(self.dispatch, slurm, now=NOW)
        self.assertEqual(summary["excluded_nodes"], {})
        self.assertEqual(summary["failed"], 1)                              # 3 real failed attempts
        self.assertFalse(any(arg.startswith("--exclude") for cmd in slurm.submitted for arg in cmd))

    def test_pair_that_only_crashed_together_is_excluded_whole(self):
        self.configure_guard()
        slurm = FakeSlurm()
        slurm.nodes = {"1_1": ["bad", "a"], "2_1": ["bad", "a"], "3_1": ["bad", "a"]}
        for job in slurm.nodes:
            self.crash(1, job)
        summary = tick(self.dispatch, slurm, now=NOW)
        self.assertEqual(sorted(summary["excluded_nodes"]), ["a", "bad"])     # not a coin toss between them
        self.assertTrue(all("--exclude=a,bad" in cmd for cmd in slurm.submitted))

    def test_nodes_a_peer_campaign_excludes_are_avoided(self):
        peer = Path(self.tmp.name) / "peer_dispatch"
        write_json_atomic(peer / "state.json", {"units": {}, "bad_node_guard": {"excluded": {
            "n7": {"since": NOW.isoformat(), "until": (NOW + timedelta(hours=5)).isoformat()},
            "old": {"since": NOW.isoformat(), "until": (NOW - timedelta(hours=1)).isoformat()}}}})
        self.configure_guard()
        config = json.loads((self.dispatch / "config.json").read_text())
        config["bad_node_guard"]["peers"] = [str(peer)]
        write_json_atomic(self.dispatch / "config.json", config)
        slurm = FakeSlurm()
        slurm.nodes = {"1_1": ["n7", "a"]}
        self.crash(1, "1_1")
        summary = tick(self.dispatch, slurm, now=NOW)
        self.assertEqual(summary["peer_excluded_nodes"], {"n7": (NOW + timedelta(hours=5)).isoformat()})
        self.assertTrue(all("--exclude=n7" in cmd for cmd in slurm.submitted))
        state = json.loads((self.dispatch / "state.json").read_text())
        self.assertIn("1_1", state["bad_node_guard"]["crash_jobs"])          # a crash on n7 costs no attempt

    def test_guard_stops_excluding_once_too_many_nodes_fail(self):
        self.configure_guard()
        config = json.loads((self.dispatch / "config.json").read_text())
        config["bad_node_guard"]["max_excluded"] = 2
        write_json_atomic(self.dispatch / "config.json", config)
        slurm = FakeSlurm()
        slurm.nodes = {f"{j}_1": [f"n{j % 3}"] for j in range(1, 10)}       # n0, n1, n2: three crashes each
        for job in slurm.nodes:
            self.crash(1, job)
        summary = tick(self.dispatch, slurm, now=NOW)
        self.assertEqual(summary["excluded_nodes"], {})
        self.assertEqual([d["action"] for d in summary["decisions"]][:1], ["guard_saturated"])

    def test_failed_node_check_exits_cleanly_and_counts_as_a_crash_on_its_nodes(self):
        self.configure_guard()
        config = json.loads((self.dispatch / "config.json").read_text())
        config["bad_node_guard"]["min_failures"] = 2
        write_json_atomic(self.dispatch / "config.json", config)
        marker = Path(self.tmp.name) / "ran"
        for job_id, nodes in (("71", "bad,a"), ("72", "bad,b")):
            env = {"DISPATCH_NODE_CHECK": "echo 'OFI get address vector map failed' >&2; exit 15",
                   "SLURM_ARRAY_JOB_ID": job_id}
            args = argparse.Namespace(dispatch_dir=self.dispatch, task_index=3, backend="cpu",
                                      child=["touch", str(marker)])
            with mock.patch.dict(os.environ, env), mock.patch.object(qe_dispatch, "NODE_CHECK_RETRY_SECONDS", 0), \
                    mock.patch.object(qe_dispatch, "allocated_nodes", return_value=nodes.split(",")):
                self.assertEqual(worker(args, slurm=FakeSlurm()), 0)        # COMPLETED, not FAILED
        self.assertFalse(marker.exists())                                    # QE never started
        self.assertFalse((self.dispatch / "claims" / "3.json").exists())
        event = json.loads((self.dispatch / "events" / "3__71_3.json").read_text())
        self.assertEqual((event["outcome"], event["nodes"]), ("node_check_failed", ["bad", "a"]))
        self.assertIn("OFI get address vector map failed", event["check_output"])
        for job_id in ("71", "72"):
            path = self.dispatch / "events" / f"3__{job_id}_3.json"
            event = json.loads(path.read_text())
            event["finished_utc"] = NOW.astimezone(timezone.utc).isoformat()
            write_json_atomic(path, event)
        summary = tick(self.dispatch, FakeSlurm(), now=NOW)
        self.assertEqual(list(summary["excluded_nodes"]), ["bad"])
        self.assertEqual(summary["failed"], 0)

    def test_passing_node_check_runs_the_task(self):
        self.configure([backend("cpu", "cpu", max_jobs=0)])
        marker = Path(self.tmp.name) / "ran"
        args = argparse.Namespace(dispatch_dir=self.dispatch, task_index=4, backend="cpu",
                                  child=["touch", str(marker)])
        with mock.patch.dict(os.environ, {"DISPATCH_NODE_CHECK": "true"}):
            worker(args, slurm=FakeSlurm())
        self.assertTrue(marker.exists())

    def test_prefer_started_serves_relaxations_that_already_ran(self):
        self.configure([backend("gpu", "gpu", max_jobs=2)])
        config = json.loads((self.dispatch / "config.json").read_text())
        write_json_atomic(self.dispatch / "config.json", {**config, "prefer_started": True})
        for task in (7, 9):
            write_json_atomic(self.dispatch / "events" / f"{task}__j1_{task}.json",
                              {"task_index": task, "backend": "gpu", "outcome": "terminated",
                               "converged": False, "progress_frames": 3, "return_code": None})
        summary = tick(self.dispatch, FakeSlurm(), now=NOW)
        self.assertEqual(self.submitted_backends(summary), [(7, "gpu"), (9, "gpu")])

    def test_units_fail_after_max_attempts(self):
        self.configure([backend("gpu", "gpu", max_jobs=10)])
        for attempt in range(2):
            write_json_atomic(self.dispatch / "events" / f"4__j{attempt}_4.json",
                              {"task_index": 4, "backend": "gpu", "outcome": "ran", "converged": False,
                               "return_code": 1})
        summary = tick(self.dispatch, FakeSlurm(), now=NOW)
        self.assertEqual(summary["failed"], 1)
        self.assertNotIn(4, [t for t, _ in self.submitted_backends(summary)])

    def test_unconverged_segment_that_exits_cleanly_is_not_a_failure(self):
        self.configure([backend("gpu", "gpu", max_jobs=10)])
        for attempt in range(3):
            write_json_atomic(self.dispatch / "events" / f"6__j{attempt}_6.json",
                              {"task_index": 6, "backend": "gpu", "outcome": "ran", "converged": False,
                               "return_code": 0})
        summary = tick(self.dispatch, FakeSlurm(), now=NOW)
        self.assertEqual(summary["failed"], 0)
        self.assertIn(6, [t for t, _ in self.submitted_backends(summary)])

    def configure_relax(self, backends, **policy):
        self.configure(backends)
        config = json.loads((self.dispatch / "config.json").read_text())
        config.update({"workload": "relax", "min_segment_steps": 3, "zero_progress_backoff_count": 2,
                       "zero_progress_window_seconds": 48 * 3600, **policy})
        write_json_atomic(self.dispatch / "config.json", config)

    def relax_backend(self, name, kind="gpu", *, segment=12 * 3600, step_prior=1800.0, **kw):
        return {**backend(name, kind, **kw), "segment_seconds": segment, "step_prior_seconds": step_prior}

    def event(self, task, job, backend_name, *, progress, steps=(), outcome="ran", code=0, finished=None):
        write_json_atomic(self.dispatch / "events" / f"{task}__{job}_{task}.json", {
            "task_index": task, "backend": backend_name, "outcome": outcome, "return_code": code,
            "converged": False, "progress_frames": progress, "step_seconds": list(steps),
            "finished_utc": (finished or NOW).astimezone().isoformat(), "wall_seconds": 100.0,
        })

    def test_backend_whose_segment_cannot_fit_three_steps_is_not_used(self):
        # 2 h CPU segments against measured 1 h steps: 3 steps need 3 h.
        self.configure_relax([
            self.relax_backend("gpu-1x", max_jobs=2),
            self.relax_backend("cpu", "cpu", max_jobs=4, cores=84, segment=2 * 3600, step_prior=None,
                               runtime=3600, wait=0),
        ])
        self.event(0, "j1", "cpu", progress=2, steps=[3600, 3600, 3600])
        summary = tick(self.dispatch, FakeSlurm(), now=NOW)
        cpu = next(b for b in summary["backends"] if b["name"] == "cpu")
        self.assertFalse(cpu["enabled"])
        self.assertIn("segment 2.0 h < 3 x", cpu["reason"])
        self.assertNotIn("cpu", [b for _, b in self.submitted_backends(summary)])

    def test_unit_is_not_resent_to_a_backend_where_it_made_no_progress(self):
        self.configure_relax([self.relax_backend("gpu-1x", max_jobs=10),
                              self.relax_backend("gpu-2x", max_jobs=10)])
        self.event(3, "j1", "gpu-1x", progress=0, outcome="terminated", code=None)
        summary = tick(self.dispatch, FakeSlurm(), now=NOW)
        plan = self.submitted_backends(summary)
        self.assertNotIn((3, "gpu-1x"), plan)
        self.assertIn((3, "gpu-2x"), plan)

    def test_backend_backs_off_after_repeated_zero_progress(self):
        self.configure_relax([self.relax_backend("gpu-1x", max_jobs=10)])
        self.event(1, "j1", "gpu-1x", progress=0, finished=NOW - timedelta(hours=2))
        self.event(2, "j2", "gpu-1x", progress=0, finished=NOW - timedelta(hours=1))
        summary = tick(self.dispatch, FakeSlurm(), now=NOW)
        gpu = summary["backends"][0]
        self.assertFalse(gpu["enabled"])
        self.assertIn("backed off: 2 zero-progress", gpu["reason"])
        # Outside the 48 h window the backend is usable again.
        later = tick(self.dispatch, FakeSlurm(), now=NOW + timedelta(hours=60))
        self.assertTrue(later["backends"][0]["enabled"])

    def test_partial_segments_are_progress_and_stalls_are_failures(self):
        self.configure_relax([self.relax_backend("gpu-1x", max_jobs=10)], max_attempts=2,
                             zero_progress_backoff_count=99)
        for job in range(4):
            self.event(7, f"p{job}", "gpu-1x", progress=5, outcome="terminated", code=None)
        self.event(8, "s1", "gpu-1x", progress=0)
        self.event(8, "s2", "gpu-2x", progress=0)
        summary = tick(self.dispatch, FakeSlurm(), now=NOW)
        self.assertEqual(summary["failed"], 1)
        self.assertIn(7, [t for t, _ in self.submitted_backends(summary)])
        self.assertNotIn(8, [t for t, _ in self.submitted_backends(summary)])

    def test_worker_records_progress_from_status_frames(self):
        self.configure([backend("gpu", "gpu", max_jobs=0)])
        status = Path(self.tasks[2]["status"])
        write_json_atomic(status, {"trajectory_frames": 10})
        script = (f"import json; p='{status}'; s=json.load(open(p)); s['trajectory_frames']=14; "
                  "s['segments']=[{'step_wall_seconds':[60,30,30,30,30]}]; json.dump(s, open(p,'w'))")
        args = argparse.Namespace(dispatch_dir=self.dispatch, task_index=2, backend="gpu",
                                  child=[sys.executable, "-c", script])
        worker(args, slurm=FakeSlurm())
        event = json.loads(next((self.dispatch / "events").glob("2__*.json")).read_text())
        self.assertEqual(event["progress_frames"], 4)
        self.assertEqual(event["step_seconds"], [60, 30, 30, 30, 30])

    def test_terminal_runner_failure_is_not_retried(self):
        self.configure_relax([self.relax_backend("gpu-1x", max_jobs=10)])
        write_json_atomic(self.dispatch / "events" / "5__j1_5.json", {
            "task_index": 5, "backend": "gpu-1x", "outcome": "ran", "return_code": 1, "converged": False,
            "progress_frames": 12, "failure_kind": "scf_not_converged",
            "finished_utc": NOW.astimezone().isoformat(), "wall_seconds": 100.0,
        })
        summary = tick(self.dispatch, FakeSlurm(), now=NOW)
        self.assertEqual(summary["failed"], 1)
        self.assertNotIn(5, [t for t, _ in self.submitted_backends(summary)])

    def test_worker_collects_steps_from_every_qe_session_and_the_failure_kind(self):
        self.configure([backend("gpu", "gpu", max_jobs=0)])
        status = Path(self.tasks[2]["status"])
        write_json_atomic(status, {"trajectory_frames": 10, "segments": [{"step_wall_seconds": [99]}]})
        script = (f"import json; p='{status}'; s=json.load(open(p)); s['trajectory_frames']=13; "
                  "s['segments']+=[{'step_wall_seconds':[60,30]},{'step_wall_seconds':[90]}]; "
                  "s['execution_status']='failed'; s['failure_kind']='scf_not_converged'; json.dump(s, open(p,'w'))")
        args = argparse.Namespace(dispatch_dir=self.dispatch, task_index=2, backend="gpu",
                                  child=[sys.executable, "-c", script])
        worker(args, slurm=FakeSlurm())
        event = json.loads(next((self.dispatch / "events").glob("2__*.json")).read_text())
        self.assertEqual(event["step_seconds"], [60, 30, 90])
        self.assertEqual(event["failure_kind"], "scf_not_converged")

    def configure_handover(self):
        self.configure_relax([
            self.relax_backend("gpu-1x", max_jobs=10),
            self.relax_backend("cpu", "cpu", max_jobs=4, cores=84, step_prior=None, runtime=3600, wait=0),
        ])

    def test_relaxations_wait_for_a_gpu_on_cpu_when_it_starts_much_sooner(self):
        # GPU: 10 h queue, all slots busy.  CPU: 6 min queue, 80 min steps, 24 h segments.
        # A whole CPU segment ends after the GPU one would, but the GPU takes over on start.
        self.configure_relax([
            self.relax_backend("gpu-1x", max_jobs=0, wait=36000),
            self.relax_backend("gpu-2x", max_jobs=1, wait=36000),
            self.relax_backend("cpu", "cpu", max_jobs=3, cores=84, segment=24 * 3600, step_prior=4800,
                               runtime=24 * 3600, wait=360),
        ], handover_to_gpu=True)
        summary = tick(self.dispatch, FakeSlurm(), now=NOW)
        self.assertEqual(sorted(t for t, b in self.submitted_backends(summary) if b == "cpu"), [7, 8, 9])

    def test_relaxations_stay_queued_for_a_gpu_that_starts_soon(self):
        self.configure_relax([
            self.relax_backend("gpu-1x", max_jobs=1, wait=1800),
            self.relax_backend("cpu", "cpu", max_jobs=3, cores=84, segment=24 * 3600, step_prior=4800,
                               runtime=24 * 3600, wait=360),
        ], handover_to_gpu=True)
        summary = tick(self.dispatch, FakeSlurm(), now=NOW)
        # Task 0 gets the GPU in 0.5 h; the tail waits several 50 min GPU runs, long enough for CPU steps.
        self.assertNotIn((0, "cpu"), self.submitted_backends(summary))
        self.assertEqual(sorted(t for t, b in self.submitted_backends(summary) if b == "cpu"), [7, 8, 9])

    def test_unit_running_on_cpu_keeps_a_gpu_job_queued(self):
        self.configure_handover()
        (self.dispatch / "claims" / "9.json").write_text(json.dumps({"job_key": "c_9", "backend": "cpu"}))
        slurm = FakeSlurm()
        summary = tick(self.dispatch, slurm, now=NOW)
        self.assertEqual(summary["running_on_cpu"], 1)
        self.assertIn((9, "gpu-1x"), self.submitted_backends(summary))
        # A unit held by a GPU job loses its queued twins; the CPU-held unit keeps its GPU job.
        (self.dispatch / "claims" / "0.json").write_text(json.dumps({"job_key": "g_0", "backend": "gpu-1x"}))
        later = tick(self.dispatch, slurm, now=NOW + timedelta(minutes=10))
        cancelled = next(d for d in later["decisions"] if d["action"] == "cancel_twins")["jobs"]
        self.assertIn("0", [key.split("_")[1] for key in cancelled])
        self.assertNotIn("9", [key.split("_")[1] for key in cancelled])

    def test_gpu_job_takes_the_unit_once_the_cpu_job_lets_go(self):
        self.configure_handover()
        claim = self.dispatch / "claims" / "4.json"
        preempt = self.dispatch / "preempt" / "4.json"
        claim.write_text(json.dumps({"job_key": "c_4", "backend": "cpu"}))

        def cpu_worker():
            while not preempt.exists():
                time.sleep(0.05)
            claim.unlink()

        threading.Thread(target=cpu_worker, daemon=True).start()
        event = {"job_key": "g_4", "backend": "gpu-1x"}
        config = json.loads((self.dispatch / "config.json").read_text())
        self.assertTrue(take_over_from_cpu(claim, preempt, event, config, poll_seconds=0.05))
        self.assertEqual(json.loads(claim.read_text())["job_key"], "g_4")
        self.assertFalse(preempt.exists())

    def test_claim_of_a_dead_cpu_job_is_taken_without_waiting(self):
        self.configure_handover()
        claim = self.dispatch / "claims" / "4.json"
        claim.write_text(json.dumps({"job_key": "c_4", "backend": "cpu"}))
        old = time.time() - 3600
        os.utime(claim, (old, old))
        config = json.loads((self.dispatch / "config.json").read_text())
        start = time.time()
        self.assertTrue(take_over_from_cpu(claim, self.dispatch / "preempt" / "4.json",
                                           {"job_key": "g_4", "backend": "gpu-1x"}, config, poll_seconds=0.05))
        self.assertLess(time.time() - start, 5)

    def test_cpu_worker_stops_qe_on_a_hand_over_request(self):
        self.configure_handover()
        preempt = self.dispatch / "preempt" / "2.json"

        def request():
            time.sleep(0.5)
            write_json_atomic(preempt, {"by": "g_2"})

        threading.Thread(target=request, daemon=True).start()
        args = argparse.Namespace(dispatch_dir=self.dispatch, task_index=2, backend="cpu",
                                  child=[sys.executable, "-c", "import time; time.sleep(60)"])
        start = time.time()
        with mock.patch.object(qe_dispatch, "PREEMPT_POLL_SECONDS", 0.1):
            self.assertEqual(worker(args, slurm=FakeSlurm()), 0)
        self.assertLess(time.time() - start, 20)
        event = json.loads(next((self.dispatch / "events").glob("2__*.json")).read_text())
        self.assertEqual(event["outcome"], "preempted")
        self.assertFalse((self.dispatch / "claims" / "2.json").exists())
        # A hand-over is neither a failure nor a stall on the CPU backend.
        event["progress_frames"] = 0
        self.assertFalse(failed_attempt(event))
        self.assertFalse(zero_progress(event))

    def test_request_left_by_a_dead_gpu_job_is_ignored(self):
        self.configure_handover()
        preempt = self.dispatch / "preempt" / "2.json"
        write_json_atomic(preempt, {"by": "g_dead"})
        old = time.time() - 3600
        os.utime(preempt, (old, old))
        args = argparse.Namespace(dispatch_dir=self.dispatch, task_index=2, backend="cpu",
                                  child=[sys.executable, "-c", "import time; time.sleep(1)"])
        with mock.patch.object(qe_dispatch, "PREEMPT_POLL_SECONDS", 0.1):
            worker(args, slurm=FakeSlurm())
        event = json.loads(next((self.dispatch / "events").glob("2__*.json")).read_text())
        self.assertEqual(event["outcome"], "ran")

    def test_worker_claims_runs_and_releases(self):
        self.configure([backend("gpu", "gpu", max_jobs=0)])
        args = argparse.Namespace(dispatch_dir=self.dispatch, task_index=2, backend="gpu", child=["true"])
        self.assertEqual(worker(args, slurm=FakeSlurm()), 0)
        self.assertFalse((self.dispatch / "claims" / "2.json").exists())
        events = [json.loads(p.read_text()) for p in (self.dispatch / "events").glob("2__*.json")]
        self.assertEqual(events[0]["outcome"], "ran")

    def test_stop_file_blocks_the_tick_of_an_exiting_worker(self):
        self.configure([backend("gpu", "gpu", max_jobs=3)])
        args = argparse.Namespace(dispatch_dir=self.dispatch, task_index=2, backend="gpu", child=["true"])
        slurm = FakeSlurm()
        (self.dispatch / "STOP").touch()
        self.assertEqual(worker(args, slurm=slurm), 0)
        self.assertEqual(slurm.submitted, [])
        (self.dispatch / "STOP").unlink()
        self.assertEqual(worker(args, slurm=slurm), 0)
        self.assertGreater(len(slurm.submitted), 0)

    def test_worker_that_loses_the_claim_does_not_run(self):
        self.configure([backend("gpu", "gpu", max_jobs=0)])
        (self.dispatch / "claims" / "5.json").write_text(json.dumps({"job_key": "other"}))
        marker = Path(self.tmp.name) / "ran"
        args = argparse.Namespace(dispatch_dir=self.dispatch, task_index=5, backend="cpu",
                                  child=["touch", str(marker)])
        self.assertEqual(worker(args, slurm=FakeSlurm()), 0)
        self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
