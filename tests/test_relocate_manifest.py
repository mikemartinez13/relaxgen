import json
import tempfile
import unittest
from pathlib import Path

from relaxgen.dft import relocate_manifest


class RelocateManifestTest(unittest.TestCase):
    def test_task_paths_follow_the_manifest_and_provenance_stays(self):
        old = "/sfs/weka/scratch/someone/trajectories/batch"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "batch"
            (root / "tasks" / "0000_a").mkdir(parents=True)
            (root / "tasks" / "0000_a" / "input.extxyz").write_text("x")
            tasks = []
            for index, name in enumerate(["0000_a", "0001_b"]):
                task_dir = f"{old}/tasks/{name}"
                tasks.append({"task_index": index, "task_dir": task_dir, "input_structure": f"{task_dir}/input.extxyz",
                              "status": f"{task_dir}/status.json", "trajectory": f"{task_dir}/trajectory.traj",
                              "source_structure": "/sfs/weka/scratch/someone/eqv3/run/trajectory.extxyz@3"})
            manifest = {"output_dir": old, "protocol": {"pseudo_dir": "/home/someone/pseudos"}, "tasks": tasks}
            path = root / "relax_manifest.json"
            path.write_text(json.dumps(manifest))

            self.assertEqual(relocate_manifest.main(["--manifest", str(path), "--dry-run"]), 0)
            self.assertEqual(json.loads(path.read_text())["output_dir"], old)
            self.assertEqual(relocate_manifest.main(["--manifest", str(path)]), 0)

            moved = json.loads(path.read_text())
            new = str(root.resolve())
            self.assertEqual(moved["output_dir"], new)
            self.assertEqual(moved["tasks"][0]["status"], f"{new}/tasks/0000_a/status.json")
            self.assertEqual(moved["tasks"][1]["input_structure"], f"{new}/tasks/0001_b/input.extxyz")
            self.assertEqual(moved["tasks"][0]["source_structure"], tasks[0]["source_structure"])
            self.assertEqual(moved["protocol"]["pseudo_dir"], str(relocate_manifest.DEFAULT_PSEUDO_DIR))
            self.assertEqual(moved["relocations"][0]["from"], old)
            self.assertEqual(len(list(root.glob("relax_manifest.json.pre_relocate_*"))), 1)

            report = relocate_manifest.relocate(json.loads(path.read_text()), root.resolve(),
                                                relocate_manifest.DEFAULT_PSEUDO_DIR)
            self.assertEqual(report["missing_task_dir"], [1])
            self.assertEqual(report["paths_moved"], 0)


if __name__ == "__main__":
    unittest.main()
