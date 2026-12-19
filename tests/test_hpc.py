"""Tests of the cluster layer: site files, resource specs, campaigns, job scripts, submission."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import yaml

from relaxgen.dispatch import qe_dispatch
from relaxgen.hpc import check, run, site as hpc_site, submit, ticker
from relaxgen.hpc.campaign import init_campaign
from relaxgen.hpc.site import SiteError, load_site, parse_duration, parse_memory_mb
from relaxgen.hpc.spec import CpuRequest, GpuRequest, parse_cpu_spec, parse_gpu_spec
from relaxgen.hpc.workload import load_workload
from tests.test_qe_dispatch import FakeSlurm

NO_USER_CONFIG = {"RELAXGEN_CONFIG_DIR": "/nonexistent/relaxgen-config"}


class Campaign(unittest.TestCase):
    """A temporary manifest and dispatch directory."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.manifest = self.root / "campaign" / "relax_manifest.json"
        self.manifest.parent.mkdir(parents=True)
        tasks = [{"task_index": i, "status": str(self.root / f"status_{i}.json")} for i in range(3)]
        self.manifest.write_text(json.dumps({"tasks": tasks, "task_count": 3}))
        self.dispatch = self.root / "campaign" / "dispatch"
        patcher = mock.patch.dict(os.environ, NO_USER_CONFIG)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def init(self, **kwargs):
        kwargs.setdefault("site", "rivanna")
        return init_campaign(dispatch_dir=self.dispatch, manifest=self.manifest, job_name="qd_test",
                             overwrite=True, **kwargs)


class UnitsTest(unittest.TestCase):
    def test_durations_and_memory(self):
        self.assertEqual(parse_duration("12:00:00"), 12 * 3600)
        self.assertEqual(parse_duration("1-00:00:00"), 86400)
        self.assertEqual(parse_duration("30m"), 1800)
        self.assertEqual(parse_duration("2d"), 172800)
        self.assertEqual(parse_duration(90), 5400)          # Slurm: bare number = minutes
        self.assertEqual(parse_memory_mb("60G"), 61440)
        self.assertEqual(parse_memory_mb("16000M"), 16000)


class SiteTest(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ, NO_USER_CONFIG)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_repository_sites_load_and_every_qe_gpu_has_a_build_path(self):
        for name in hpc_site.available_sites():
            site = load_site(name)
            for gpu in site.gpus.values():
                if gpu.code:
                    self.assertTrue(site.code(gpu.code).executable.endswith("pw.x"), (name, gpu.name))
            for env in site.envs.values():
                for path in env.source:
                    self.assertTrue(path.is_file(), (name, path))
        self.assertIn("example", hpc_site.TEMPLATE_SITES)
        load_site(hpc_site.SITES_DIR / "example" / "site.yaml")   # the template itself is valid

    def test_cluster_name_detects_the_site_and_env_var_wins(self):
        with mock.patch.object(hpc_site, "slurm_cluster_name", return_value="cs"):
            self.assertEqual(hpc_site.detect_site(), "cs")
        with mock.patch.object(hpc_site, "slurm_cluster_name", return_value="shen"):
            self.assertEqual(hpc_site.detect_site(), "rivanna")
        with mock.patch.dict(os.environ, {"RELAXGEN_SITE": "cs"}):
            self.assertEqual(hpc_site.detect_site(), "cs")

    def test_unknown_cluster_stops_instead_of_guessing(self):
        with mock.patch.object(hpc_site, "slurm_cluster_name", return_value="elsewhere"), \
                mock.patch.object(hpc_site.socket, "getfqdn", return_value="login.elsewhere.edu"), \
                mock.patch.object(hpc_site, "expand_path", return_value=Path("/nonexistent")):
            with self.assertRaises(SiteError):
                hpc_site.detect_site()

    def test_user_override_changes_a_variable_without_copying_the_site(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "sites").mkdir()
            (Path(tmp) / "sites" / "rivanna.yaml").write_text(yaml.safe_dump(
                {"vars": {"qe_root": "/data/me/qe"}, "job": {"account": "mylab"}}))
            with mock.patch.dict(os.environ, {"RELAXGEN_CONFIG_DIR": tmp}):
                site = load_site("rivanna")
        self.assertEqual(site.code("qe-a100").executable, "/data/me/qe/qe-7.5-a100/bin/pw.x")
        self.assertEqual(site.job["account"], "mylab")
        self.assertEqual(len(site.files), 2)

    def test_code_with_unknown_env_is_rejected(self):
        raw = {"pythons": {"py": "/usr/bin/python3"}, "codes": {"qe": {"executable": "pw.x", "env": "missing",
                                                                         "mpi": "mpirun -np {ranks}"}}}
        with self.assertRaisesRegex(SiteError, "env 'missing'"):
            hpc_site.build_site(raw, Path("/tmp"), [])


class SpecTest(unittest.TestCase):
    def test_gpu_entries(self):
        self.assertEqual(parse_gpu_spec("a100_80gb=10,b200x2=4|h100:2 a40"), [
            GpuRequest("a100_80gb", 1, 10), GpuRequest("b200", 2, 4), GpuRequest("h100", 2), GpuRequest("a40")])
        self.assertEqual(parse_gpu_spec("none"), [])
        # A name that ends in x<digits> is read as the name when the site knows it.
        self.assertEqual(parse_gpu_spec("gtx1080", ["gtx1080"]), [GpuRequest("gtx1080")])
        self.assertEqual(parse_gpu_spec("gtx1080x2", ["gtx1080"]), [GpuRequest("gtx1080", 2)])
        with self.assertRaises(SiteError):
            parse_gpu_spec("a100,a100")
        with self.assertRaises(SiteError):
            parse_gpu_spec("a100=many")

    def test_cpu_entries(self):
        self.assertEqual(parse_cpu_spec("parallel:42x2=5, afton:40, 84coresx2n, 42x2/14"), [
            CpuRequest("parallel", 42, 2, None, 5), CpuRequest("afton", 40), CpuRequest(None, 84, 2),
            CpuRequest(None, 42, 2, 14)])
        with self.assertRaises(SiteError):
            parse_cpu_spec("parallel")

    def test_npool_choice_keeps_three_ranks_per_pool_within_the_kpoints(self):
        workload = load_workload("relax")
        self.assertEqual(workload.choose_npool(84), 28)
        self.assertEqual(workload.choose_npool(42), 14)
        self.assertEqual(workload.choose_npool(84, 12), 12)
        with self.assertRaises(SiteError):
            workload.choose_npool(84, 5)


class CampaignTest(Campaign):
    def test_rivanna_default_relax_campaign(self):
        config = self.init()
        names = [b["name"] for b in config["backends"]]
        self.assertEqual(names, ["gpu-a100", "gpu-b200", "cpu-parallel-42x2"])
        self.assertEqual((config["site"], config["workload"], config["workload_name"]), ("rivanna", "relax", "relax"))
        a100, b200, cpu = config["backends"]
        self.assertIn("--constraint=a100", a100["sbatch_args"])
        self.assertEqual(a100["wait_partitions"], ["gpu-a100-40", "gpu-a100-80"])
        self.assertEqual(a100["yield_to"]["gres_types"], ["a100"])
        self.assertEqual(b200["yield_to"]["partitions"], ["gpu-b200"])
        self.assertNotIn("yield_to", cpu)
        self.assertEqual((cpu["cores"], cpu["max_jobs"], cpu["npool"]), (84, 5, 28))
        self.assertEqual(a100["segment_seconds"], 12 * 3600)
        self.assertEqual(a100["step_prior_seconds"], 2800)
        for backend in config["backends"]:
            script = Path(backend["script"])
            self.assertTrue(script.is_file() and os.access(script, os.X_OK))
            spec = json.loads(script.with_suffix(".json").read_text())
            self.assertEqual(spec["backend"], backend["name"])
        gpu_script = Path(a100["script"]).read_text()
        self.assertIn("module purge", gpu_script)
        self.assertIn("sites/rivanna/qe_gpu_env.sh", gpu_script)
        self.assertIn("-m relaxgen.hpc.run", gpu_script)
        cpu_script = Path(cpu["script"]).read_text()
        self.assertIn("module load quantumespresso/7.5", cpu_script)

    def test_cs_relaxations_use_hpcx_mpirun_and_one_backend_per_gpu_type(self):
        config = self.init(site="cs")
        self.assertEqual([b["name"] for b in config["backends"]], ["gpu-h100", "gpu-a100_80gb"])
        spec = json.loads(Path(config["backends"][0]["script"]).with_suffix(".json").read_text())
        self.assertEqual(spec["qe"]["mpi"], "mpirun -np {ranks} --bind-to none")
        self.assertIn("--constraint=h100_94gb", config["backends"][0]["sbatch_args"])
        self.assertEqual(config["backends"][0]["segment_seconds"], 24 * 3600)
        self.assertIn("module load nvhpc/26.1-CUDA-13.1.0", Path(config["backends"][0]["script"]).read_text())

    def test_command_line_beats_campaign_file_beats_site_defaults(self):
        campaign = self.root / "campaign.yaml"
        campaign.write_text(yaml.safe_dump({
            "gpus": "a40=3", "cpus": "afton:40", "account": "lab-a", "allowed_accounts": ["lab-a"],
            "min_balance_su": 1000, "bad_node_guard": {"min_failures": 2}, "time": {"cpu": "6h"},
            "workload": {"base": "relax", "cpu": {"mem_per_rank": "8G"}},
        }))
        config = self.init(campaign_file=campaign, gpus="b200=2")
        self.assertEqual([b["name"] for b in config["backends"]], ["gpu-b200", "cpu-afton-40x1"])
        gpu, cpu = config["backends"]
        self.assertEqual(gpu["max_jobs"], 2)
        self.assertIn("--account=lab-a", gpu["sbatch_args"])
        self.assertEqual(gpu["min_balance_su"], 1000.0)
        self.assertIn("--mem-per-cpu=8G", cpu["sbatch_args"])
        self.assertIn("--time=06:00:00", cpu["sbatch_args"])
        self.assertEqual(config["allowed_accounts"], ["lab-a"])
        self.assertEqual(config["bad_node_guard"], {"min_failures": 2})
        self.assertEqual(qe_dispatch.charged_account(gpu), "lab-a")

    def test_misspelled_campaign_key_is_rejected(self):
        campaign = self.root / "campaign.yaml"
        campaign.write_text("alowed_accounts: [x]\n")
        with self.assertRaisesRegex(SiteError, "unknown key"):
            self.init(campaign_file=campaign)

    def test_requests_the_cluster_cannot_serve_fail_at_init(self):
        for gpus, cpus, message in [
            ("a6000", "none", "no QE build"),
            ("h100", "none", "no GPU type 'h100'"),
            ("none", "afton:60", "at most 46 ranks"),
            ("none", "parallel:60", "at least 2 nodes"),
            ("none", "parallel:4x2", "at least 48 ranks"),
            ("a100x9", "none", "at most 8 GPUs"),
        ]:
            with self.subTest(gpus=gpus, cpus=cpus), self.assertRaisesRegex(SiteError, message):
                self.init(gpus=gpus, cpus=cpus)
        with self.assertRaisesRegex(SiteError, "exceeds partition gpu's limit"):
            self.init(gpus="a100", cpus="none", gpu_time="4d")

    def test_scf_cpu_backends_wait_for_a_backend_check(self):
        config = self.init(workload="scf", gpus="a100", cpus="parallel:42x2,afton:42")
        _, parallel, afton = config["backends"]
        self.assertEqual(config["workload"], "scf")
        self.assertFalse(config["handover_to_gpu"])
        self.assertEqual(parallel["check"]["task_index"], 0)
        self.assertEqual(afton["check"]["task_index"], 1)
        self.assertFalse(Path(parallel["check"]["summary"]).exists())   # stays off until the check exists
        self.assertIn("--time=03:00:00", config["backends"][0]["sbatch_args"])

    def test_tick_submits_each_backends_generated_script(self):
        self.init(gpus="b200=1", cpus="none")
        slurm = FakeSlurm()
        qe_dispatch.tick(self.dispatch, slurm, now=datetime(2026, 12, 16, 12))
        (command,) = slurm.submitted
        self.assertEqual(command[-2:], [str(self.dispatch / "jobs" / "gpu-b200.sh"), str(self.manifest)])
        self.assertIn("--constraint=b200", command)
        self.assertIn("--array=0", command)


class RunTest(unittest.TestCase):
    def spec(self, **changes):
        spec = {
            "site": "rivanna", "backend": "gpu-a100", "kind": "gpu", "device": "a100", "gpus": 1,
            "gpu_match": "A100", "ranks": 1, "nodes": 1, "npool": None, "scratch": "/scratch/me",
            "runner": {"style": "relax", "module": "relaxgen.dft.dft_relaxation_campaign"},
            "qe": {"executable": "/bin/true", "mpi": "srun --ntasks={ranks} --cpus-per-task={cpus_per_task}",
                   "node_check": None, "env": "qe-gpu"},
        }
        spec.update(changes)
        return spec

    def build(self, spec, environ, names=("NVIDIA A100-SXM4-80GB",)):
        return run.build_command(spec, Path("/m.json"), 3, environ, gpus=lambda: list(names),
                                 deadline=lambda env: "2026-12-16T20:00:00", which=lambda name: "/bin/true",
                                 python="/py")

    def test_gpu_relaxation_under_the_controller(self):
        environ = {"SLURM_NTASKS": "1", "SLURM_CPUS_PER_TASK": "4", "DISPATCH_DIR": "/d", "DISPATCH_BACKEND": "gpu-a100",
                   "TMPDIR": "/local"}
        command, extra = self.build(self.spec(), environ)
        self.assertEqual(command[:9], ["/py", "-u", "-m", "relaxgen.dispatch.qe_dispatch", "worker", "--dispatch-dir",
                                       "/d", "--task-index", "3"])
        runner = command[command.index("--") + 1:]
        self.assertEqual(runner[3:5], ["relaxgen.dft.dft_relaxation_campaign", "run-task"])
        self.assertEqual(runner[runner.index("--npool") + 1], "1")
        self.assertEqual(runner[runner.index("--mpi-command") + 1], "srun --ntasks=1 --cpus-per-task=4")
        self.assertEqual(runner[runner.index("--deadline") + 1], "2026-12-16T20:00:00")
        self.assertEqual(runner[runner.index("--allocated-device") + 1], "1x NVIDIA A100-SXM4-80GB")
        self.assertEqual(extra, {"QE_TMP_BASE_DIR": "/local"})

    def test_job_that_got_the_wrong_gpu_stops_before_qe(self):
        with self.assertRaises(SystemExit):
            self.build(self.spec(), {"SLURM_NTASKS": "1"}, names=["NVIDIA B200"])
        with self.assertRaises(SystemExit):
            self.build(self.spec(gpus=2, ranks=2), {"SLURM_NTASKS": "2"})

    def test_multi_node_cpu_job_shares_scratch_and_checks_its_nodes(self):
        spec = self.spec(kind="cpu", device="cpu", gpus=0, gpu_match=None, ranks=84, nodes=2, npool=28,
                         qe={"executable": "pw.x", "mpi": "mpirun -np {ranks}",
                             "node_check": "mpirun -np {ranks} IMB-MPI1 Barrier", "env": "qe-cpu"})
        environ = {"SLURM_NTASKS": "84", "SLURM_JOB_NUM_NODES": "2", "SLURM_JOB_ID": "77",
                   "SLURM_JOB_NODELIST": "n[1-2]", "DISPATCH_DIR": "/d", "DISPATCH_BACKEND": "cpu-parallel-42x2"}
        command, extra = self.build(spec, environ)
        self.assertEqual(extra["QE_TMP_BASE_DIR"], "/scratch/me/qe_tmp/77")
        self.assertEqual(extra["DISPATCH_NODE_CHECK"], "mpirun -np 84 IMB-MPI1 Barrier")
        self.assertEqual(command[command.index("--npool") + 1], "28")
        self.assertEqual(command[command.index("--mpi-command") + 1], "mpirun -np 84")

    def test_scf_runner_arguments(self):
        spec = self.spec(runner={"style": "scf", "module": "relaxgen.prerelax.umlip_dft_handoff_threshold"})
        command, _ = self.build(spec, {"SLURM_NTASKS": "1", "OVERWRITE": "1"})
        self.assertIn("--allocated-gpu-name", command)
        self.assertEqual(command[-1], "--overwrite")
        self.assertNotIn("--deadline", command)


class SubmitTest(Campaign):
    def args(self, *argv):
        parser = argparse.ArgumentParser()
        submit.add_arguments(parser)
        return submit.normalize(parser.parse_args(["--site", "rivanna", *argv]))

    def test_placeholders_expand_inside_the_job(self):
        command = submit.shell_command(
            ["{python}", "-m", "x", "--index", "{array}", "--name", "a b", "--out", "run_{array}.txt", "{mpirun}"],
            {"python": "/py", "array": "${SLURM_ARRAY_TASK_ID:-0}", "mpirun": "srun --ntasks=${SLURM_NTASKS}"})
        self.assertEqual(command, "/py -m x --index ${SLURM_ARRAY_TASK_ID:-0} --name 'a b' "
                                  '--out "run_${SLURM_ARRAY_TASK_ID:-0}.txt" srun --ntasks=${SLURM_NTASKS}')

    def test_command_job_on_several_gpu_types_uses_one_constraint(self):
        plan = submit.plan_command(load_site("rivanna"), self.args(
            "--gpus", "a100,b200,a40", "--python", "fairchemv1", "--time", "2h", "--mem", "32G",
            "--array", "0-9%2", "--", "{python}", "-m", "relaxgen.prerelax.x", "--task-index", "{array}"))
        self.assertIn("--constraint=a100|b200|a40", plan["sbatch_args"])
        self.assertIn("--time=02:00:00", plan["sbatch_args"])
        self.assertIn(".conda/envs/fairchemv1/bin/python -m relaxgen.prerelax.x --task-index "
                      "${SLURM_ARRAY_TASK_ID:-0}", plan["script"])
        self.assertIn("--array=0-9%2", submit.sbatch_command(plan))

    def test_uma_python_runs_without_the_repository_on_pythonpath(self):
        plan = submit.plan_command(load_site("rivanna"), self.args("--gpus", "a100", "--python", "fairchemv2",
                                                                    "--", "{python}", "-c", "pass"))
        self.assertIn("unset PYTHONPATH", plan["script"])

    def test_qe_command_job_loads_the_build_of_its_one_gpu_type(self):
        plan = submit.plan_command(load_site("rivanna"), self.args(
            "--gpus", "a40", "--qe", "--", "{mpirun}", "{qe}", "-in", "scf.pwi"))
        self.assertIn("qe-7.5-a40/bin/pw.x -in scf.pwi", plan["script"])
        self.assertIn("srun --ntasks=${SLURM_NTASKS}", plan["script"])
        self.assertIn("qe_gpu_env.sh", plan["script"])
        with self.assertRaisesRegex(SiteError, "exactly one GPU type"):
            submit.plan_command(load_site("rivanna"), self.args("--gpus", "a40,a100", "--qe", "--", "x"))

    def test_cli_submit_reaches_sbatch_with_the_generated_script(self):
        from relaxgen.hpc import __main__ as cli
        with mock.patch.object(submit.subprocess, "run") as run_mock, \
                mock.patch("sys.stdout"):
            run_mock.return_value = mock.Mock(stdout="123\n", returncode=0)
            code = cli.main(["submit", "--site", "rivanna", "--cpus", "rivanna:1", "--time", "5m",
                             "--log-dir", str(self.root / "logs"), "--", "{python}", "-c", "pass"])
        self.assertEqual(code, 0)
        command = run_mock.call_args.args[0]
        self.assertEqual(command[0], "sbatch")
        self.assertTrue(Path(command[-1]).is_file())

    def test_workload_job_without_controller_takes_one_entry_and_every_task(self):
        plan = submit.plan_workload(load_site("rivanna"), self.args(
            "--workload", "relax", "--manifest", str(self.manifest), "--cpus", "afton:40=2"))
        self.assertEqual(plan["array"], "0-2%2")
        self.assertEqual(plan["arguments"], [str(self.manifest)])
        with self.assertRaisesRegex(SiteError, "exactly one"):
            submit.plan_workload(load_site("rivanna"), self.args(
                "--workload", "relax", "--manifest", str(self.manifest), "--gpus", "a100,b200"))


class TickerAndCheckTest(Campaign):
    def test_delta_ticker_charges_its_own_account(self):
        # Delta charges GPU and CPU partitions to separate accounts; the ticker runs on cpu.
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "sites").mkdir()
            (Path(tmp) / "sites" / "delta.yaml").write_text(yaml.safe_dump(
                {"job": {"account": "lab-delta-gpu"}, "ticker": {"account": "lab-delta-cpu"}}))
            with mock.patch.dict(os.environ, {"RELAXGEN_CONFIG_DIR": tmp}):
                config = self.init(site="delta")
                plan = ticker.ticker_command(self.dispatch, mode=None, minutes=10, time_limit=None)
        self.assertEqual([b["name"] for b in config["backends"]], ["gpu-a100_40gb"])
        gpu = config["backends"][0]
        self.assertIn("--partition=gpuA100x4", gpu["sbatch_args"])
        self.assertIn("--account=lab-delta-gpu", gpu["sbatch_args"])
        self.assertFalse(any(a.startswith("--constraint") for a in gpu["sbatch_args"]))
        self.assertEqual(gpu["yield_to"]["partitions"], ["gpuA100x4"])
        self.assertIn("--partition=cpu", plan["sbatch"])
        self.assertIn("--account=lab-delta-cpu", plan["sbatch"])

    def test_ticker_modes(self):
        self.init(gpus="a100", cpus="none")
        lines = ticker.ticker_command(self.dispatch, mode="scrontab", minutes=10, time_limit=None)["lines"]
        self.assertTrue(lines[-1].startswith("*/10 * * * * cd "))
        plan = ticker.ticker_command(self.dispatch, mode="job", minutes=5, time_limit="1d")
        self.assertIn("--partition=standard", plan["sbatch"])
        self.assertIn("--job-name=tick_qd_test", plan["sbatch"])
        self.assertIn("relaxgen.hpc.ticker loop", plan["script"])

    def test_ticker_job_leaves_before_its_time_limit(self):
        ticks = []
        now = datetime(2026, 12, 17, 10, 0).timestamp()
        with mock.patch("relaxgen.hpc.run.job_deadline", return_value="2026-12-17T10:05:00"), \
                mock.patch.object(qe_dispatch, "tick", side_effect=lambda *a: ticks.append(1)), \
                mock.patch.object(qe_dispatch, "status"), \
                mock.patch.object(ticker.time, "time", return_value=now), \
                mock.patch.object(ticker.time, "sleep", side_effect=AssertionError("slept into the limit")), \
                mock.patch.dict(os.environ, {"SLURM_JOB_NAME": ""}), mock.patch("sys.stdout"):
            code = ticker.loop(argparse.Namespace(dispatch_dir=self.dispatch, minutes=10))
        self.assertEqual((code, ticks), (0, [1]))

    def test_campaign_finished_reads_the_last_tick(self):
        (self.dispatch).mkdir(parents=True, exist_ok=True)
        log = self.dispatch / "log.jsonl"
        log.write_text(json.dumps({"units": 3, "done": 2, "failed": 0, "withdrawn": 0, "dry_run": False}) + "\n")
        self.assertFalse(ticker.campaign_finished(self.dispatch))
        log.write_text(json.dumps({"units": 3, "done": 2, "failed": 1, "withdrawn": 0, "dry_run": False}) + "\n")
        self.assertTrue(ticker.campaign_finished(self.dispatch))

    def test_check_flags_a_constraint_sinfo_does_not_know(self):
        inventory = {"partitions": {"gpu", "gpu-mig", "standard", "parallel"}, "features": {"a100"},
                     "gres": {"a100"}}
        rows = check.check_site(load_site("rivanna"), inventory)
        failed = {(item, detail) for state, item, detail in rows if state == "FAIL"}
        self.assertIn(("gpu b200", "feature b200 in sinfo (missing: b200)"), failed)
        self.assertNotIn("gpu a100", {item for item, _ in failed})


if __name__ == "__main__":
    unittest.main()
