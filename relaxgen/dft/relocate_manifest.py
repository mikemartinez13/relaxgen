"""Point a relaxation manifest at the folder it now lives in, after copying it to another cluster.

A manifest written by ``dft_relaxation_campaign prepare`` records absolute paths:
``output_dir``, each task's folder and files, and the QE ``pseudo_dir``.  After
the campaign folder is copied to another cluster these still name the old one
(``/sfs/weka/scratch/...``), so the runner cannot find its inputs or write its
status.  This rewrites them:

* every task path under the old ``output_dir`` moves to the manifest's own folder
  (or ``--to``);
* ``protocol.pseudo_dir`` becomes ``--pseudo-dir`` (default: the repository's
  ``pseudos/``), which must hold the same pseudopotential files;
* ``source_structure`` and other provenance outside ``output_dir`` are kept as
  they are: they record where a start came from and are not read when running.

The old manifest is kept beside the new one (``.pre_relocate_<time>``), and the
move is recorded under ``relocations``.  Status files need no change: the runner
writes each task's paths from the manifest the next time it runs it.

    python -m relaxgen.dft.relocate_manifest --manifest D/relax_manifest.json --dry-run
    python -m relaxgen.dft.relocate_manifest --manifest D/relax_manifest.json
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

# The repository's pseudopotentials (baseline_eval_utils.DEFAULT_PSEUDO_DIR; not imported
# from there because that module loads torch).
DEFAULT_PSEUDO_DIR = Path(__file__).resolve().parents[2] / "pseudos"

TASK_PATH_KEYS = ("task_dir", "input_structure", "trajectory", "optimizer_state", "optimizer_log",
                  "relaxed_structure", "status")


def _move(value: str, old: str, new: str) -> str:
    if value == old:
        return new
    if value.startswith(old + "/"):
        return new + value[len(old):]
    return value


def relocate(manifest: dict[str, Any], new_root: Path, pseudo_dir: Path) -> dict[str, Any]:
    """Rewrite ``manifest`` in place; return a report of what changed and what is missing."""

    old = str(manifest["output_dir"]).rstrip("/")
    new = str(new_root).rstrip("/")
    missing_pseudos = [p.name for p in DEFAULT_PSEUDO_DIR.glob("*.UPF") if not (pseudo_dir / p.name).is_file()]
    if missing_pseudos:
        raise SystemExit(f"[ERROR] {pseudo_dir} lacks {', '.join(missing_pseudos)}.")
    report: dict[str, Any] = {"from": old, "to": new, "tasks": len(manifest["tasks"]), "paths_moved": 0,
                              "left_outside": 0, "missing_task_dir": [], "missing_input": [],
                              "pseudo_dir_from": manifest["protocol"].get("pseudo_dir"),
                              "pseudo_dir_to": str(pseudo_dir)}
    for task in manifest["tasks"]:
        for key in TASK_PATH_KEYS:
            if key not in task:
                continue
            moved = _move(str(task[key]), old, new)
            if moved != task[key]:
                report["paths_moved"] += 1
            elif not str(task[key]).startswith(new):
                report["left_outside"] += 1
            task[key] = moved
        if not Path(task["task_dir"]).is_dir():
            report["missing_task_dir"].append(task["task_index"])
        elif not Path(task["input_structure"]).is_file():
            report["missing_input"].append(task["task_index"])
    manifest["output_dir"] = new
    manifest["protocol"]["pseudo_dir"] = str(pseudo_dir)
    if old != new or report["pseudo_dir_from"] != str(pseudo_dir):
        manifest.setdefault("relocations", []).append({
            "utc": datetime.now(timezone.utc).isoformat(), "from": old, "to": new,
            "pseudo_dir_from": report["pseudo_dir_from"], "pseudo_dir_to": str(pseudo_dir)})
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--to", type=Path, help="New output_dir (default: the manifest's folder).")
    parser.add_argument("--pseudo-dir", type=Path, default=DEFAULT_PSEUDO_DIR)
    parser.add_argument("--dry-run", action="store_true", help="Report without writing.")
    args = parser.parse_args(argv)

    path = args.manifest.expanduser().resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    new_root = (args.to or path.parent).expanduser().resolve()
    report = relocate(manifest, new_root, args.pseudo_dir.expanduser().resolve())
    print(f"{path}\n  output_dir  {report['from']}\n          ->  {report['to']}")
    print(f"  pseudo_dir  {report['pseudo_dir_from']}\n          ->  {report['pseudo_dir_to']}")
    print(f"  {report['tasks']} tasks, {report['paths_moved']} paths moved, "
          f"{report['left_outside']} task paths outside the old output_dir left as they were")
    for key, what in (("missing_task_dir", "task folders missing"), ("missing_input", "input structures missing")):
        if report[key]:
            shown = ", ".join(str(i) for i in report[key][:12]) + (" ..." if len(report[key]) > 12 else "")
            print(f"  {len(report[key])} {what} (task_index {shown})")
    if args.dry_run:
        print("  dry run: nothing written")
        return 0
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = path.with_name(f"{path.name}.pre_relocate_{stamp}")
    shutil.copy2(path, backup)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    print(f"  written; previous manifest kept as {backup.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
