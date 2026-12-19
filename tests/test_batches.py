import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from relaxgen.dispatch import batches

PROTOCOL = {"calculation_mode": "precise", "kpts": [6, 6, 6], "fmax_ev_per_angstrom": 0.01, "max_steps": 400,
            "maxstep_angstrom": 0.1, "electron_maxstep": 60, "fixed_cell": True, "optimizer": "ase.optimize.BFGS",
            "recompute_on_resume": False, "pseudo_dir": "/pseudos"}
STATUS = {
    "finished": {"execution_status": "completed", "scientifically_converged": True},
    "stalled": {"execution_status": "failed", "failure_kind": "scf_not_converged"},
    "partway": {"execution_status": "failed", "failure_kind": "error"},  # a job killed by Slurm
}


def make_batch(root: Path, states):
    tasks = []
    for index, state in enumerate(states):
        label = f"{root.name}_{index}"
        task_dir = root / "tasks" / f"{index:04d}_{label}"
        task_dir.mkdir(parents=True)
        (task_dir / "input.extxyz").write_text("x")
        task = {"task_index": index, "task_id": task_dir.name, "label": label, "task_dir": str(task_dir),
                "input_structure": str(task_dir / "input.extxyz"), "status": str(task_dir / "status.json"),
                "trajectory": str(task_dir / "trajectory.traj")}
        if state != "never_started":
            (task_dir / "trajectory.traj").write_text("frames")
            (task_dir / "status.json").write_text(json.dumps({**task, **STATUS[state]}))
        tasks.append(task)
    path = root / "relax_manifest.json"
    path.write_text(json.dumps({"output_dir": str(root), "protocol": PROTOCOL, "tasks": tasks}))
    return path


def run(*argv):
    with contextlib.redirect_stdout(io.StringIO()):
        return batches.main([str(a) for a in argv])


class BatchesTest(unittest.TestCase):
    def test_relaxations_move_once_with_their_state_and_the_index_sees_each_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = make_batch(root / "a", ["finished", "never_started", "partway", "stalled", "never_started"])
            b = make_batch(root / "b", ["never_started", "finished"])
            delta = root / "delta_eqv3_handoff"
            labels = root / "delta_labels.txt"
            labels.write_text("a_4\nb_0\n")

            move_delta = ("move", "--to", delta, "--cluster", "delta", "--from", a, "--from", b,
                          "--labels", labels, "--state", "never_started")
            self.assertEqual(run(*move_delta, "--dry-run"), 0)
            self.assertFalse(delta.exists())
            self.assertEqual(run(*move_delta), 0)

            moved = json.loads((delta / "relax_manifest.json").read_text())
            self.assertEqual([t["label"] for t in moved["tasks"]], ["a_4", "b_0"])
            self.assertEqual([t["task_id"] for t in moved["tasks"]], ["0000_a_4", "0001_b_0"])
            self.assertEqual(moved["tasks"][0]["origin"]["task_id"], "0004_a_4")
            self.assertTrue((delta / "tasks" / "0000_a_4" / "input.extxyz").is_file())
            self.assertFalse((root / "a" / "tasks" / "0004_a_4").exists())
            source = {t["label"]: t for t in json.loads(a.read_text())["tasks"]}
            self.assertEqual(source["a_4"]["moved_to"], "delta_eqv3_handoff/tasks/0000_a_4")

            # Everything else that can still run goes to another cluster; the partway one keeps its files.
            other = root / "perlmutter_eqv3_handoff"
            self.assertEqual(run("move", "--to", other, "--cluster", "perlmutter", "--from", a, "--from", b,
                                 "--state", "partway", "--state", "never_started"), 0)
            moved = json.loads((other / "relax_manifest.json").read_text())
            self.assertEqual([t["label"] for t in moved["tasks"]], ["a_1", "a_2"])  # a_4 and b_0 moved already
            status = json.loads((other / "tasks" / "0001_a_2" / "status.json").read_text())
            self.assertEqual(status["task_dir"], str(other / "tasks" / "0001_a_2"))
            self.assertEqual(status["status"], str(other / "tasks" / "0001_a_2" / "status.json"))
            self.assertEqual(status["failure_kind"], "error")
            self.assertEqual((other / "tasks" / "0001_a_2" / "trajectory.traj").read_text(), "frames")

            # The rest stays where it ran; a second move appends, and the wrong cluster is refused.
            done = root / "rivanna_eqv3_handoff"
            self.assertEqual(run("move", "--to", done, "--cluster", "rivanna", "--from", a,
                                 "--state", "finished", "--state", "stalled"), 0)
            self.assertEqual(run("move", "--to", done, "--cluster", "rivanna", "--from", b, "--state", "finished"), 0)
            self.assertEqual([t["task_index"] for t in json.loads((done / "relax_manifest.json").read_text())["tasks"]],
                             [0, 1, 2])
            with self.assertRaises(SystemExit):
                run("move", "--to", done, "--cluster", "delta", "--from", b)

            # a and b are now pure history; the index sees each relaxation once.
            (root / "a").rename(root / "archived_a")
            (root / "b").rename(root / "archived_b")
            for old in ("archived_a", "archived_b"):
                (root / old / "relax_manifest.json").rename(root / old / "relax_manifest.archived.json")
            self.assertEqual(run("index", "--root", root), 0)
            index = json.loads((root / "index.json").read_text())
            self.assertEqual(index["relaxations"], 7)
            self.assertEqual(index["labels"]["a_2"], {"batch": "perlmutter_eqv3_handoff", "cluster": "perlmutter",
                                                      "task_id": "0001_a_2", "state": "partway"})
            self.assertEqual(index["batches"]["rivanna_eqv3_handoff"], {"finished": 2, "stalled": 1})

    def test_a_listed_relaxation_in_the_wrong_state_or_with_another_protocol_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = make_batch(root / "a", ["finished", "never_started"])
            labels = root / "labels.txt"
            labels.write_text("a_0\n")
            with self.assertRaises(SystemExit):
                run("move", "--to", root / "d", "--cluster", "delta", "--from", a, "--labels", labels,
                    "--state", "never_started")
            c = make_batch(root / "c", ["never_started"])
            data = json.loads(c.read_text())
            data["protocol"] = {**PROTOCOL, "kpts": [4, 4, 4]}
            c.write_text(json.dumps(data))
            with self.assertRaises(SystemExit):
                run("move", "--to", root / "d", "--cluster", "delta", "--from", a, "--from", c)


if __name__ == "__main__":
    unittest.main()
