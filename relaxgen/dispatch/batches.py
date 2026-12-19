#!/usr/bin/env python3
"""Keep relaxations in one batch folder per cluster, each with its own manifest.

A batch folder (``trajectories/<cluster>_eqv3_handoff``) holds the relaxations that
one cluster ran or is running: ``relax_manifest.json`` plus ``tasks/<task id>/``.
Every relaxation lives in exactly one batch folder, so two clusters never run the
same one, and nothing is copied.

``move`` takes relaxations out of existing manifests and puts them in a batch
folder (created if needed, otherwise added to):

* chosen by state (``--state``) and/or by label (``--labels``, a JSON file with
  ``tasks[].label`` or a text file with one label per line);
* each task folder is moved (a rename, on one file system), so a partway
  relaxation keeps its trajectory and optimizer state;
* the batch manifest numbers its tasks from 0 and records each one's ``origin``
  (old batch, task id and index); the paths inside the moved ``status.json`` are
  updated to match;
* the old manifest keeps the entry, marked ``"moved_to": "<batch>/tasks/<task id>"``
  with ``"moved_utc"``.  Entries already moved are never moved again.

States, from each relaxation's ``status.json``:

    finished       converged (scientifically_converged)
    stalled        stopped for good: SCF not converged, or the step limit reached
    partway        started, not finished, can resume (includes jobs killed by Slurm)
    never_started  no status file

``index`` writes ``index.json`` in the trajectories folder: every label with the
batch folder that holds it and its state, from the active manifests
(``*/relax_manifest.json``).  It fails if a label is in two batches.

    python -m relaxgen.dispatch.batches move --to T/delta_eqv3_handoff --cluster delta \\
        --from T/old_batch/relax_manifest.json --labels delta_assignment.json --state never_started --dry-run
    python -m relaxgen.dispatch.batches index --root T
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

STATES = ("finished", "stalled", "partway", "never_started")
TERMINAL_FAILURES = {"scf_not_converged", "max_steps"}
PATH_KEYS = ("task_dir", "input_structure", "trajectory", "optimizer_state", "optimizer_log",
             "relaxed_structure", "status")
# Protocol keys that must agree for relaxations to share one manifest.
PHYSICS_KEYS = ("calculation_mode", "kpts", "fmax_ev_per_angstrom", "max_steps", "maxstep_angstrom",
                "electron_maxstep", "fixed_cell", "optimizer", "recompute_on_resume", "pseudo_dir")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if default is not None:
            return default
        raise


def write_json(path: Path, data: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def state_of(task: Dict[str, Any]) -> str:
    status = read_json(Path(task["status"]), {})
    if not status:
        return "never_started"
    if status.get("scientifically_converged") is True:
        return "finished"
    if status.get("failure_kind") in TERMINAL_FAILURES:
        return "stalled"
    return "partway"


def read_labels(path: Path) -> List[str]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        data = json.loads(text)
        return [item["label"] for item in (data["tasks"] if isinstance(data, dict) else data)]
    return [line.strip() for line in text.splitlines() if line.strip()]


def check_protocols(protocols: List[Dict[str, Any]], names: List[str]) -> None:
    first = protocols[0]
    for protocol, name in zip(protocols[1:], names[1:]):
        differ = [key for key in PHYSICS_KEYS if protocol.get(key) != first.get(key)]
        if differ:
            raise SystemExit(f"[ERROR] {name} uses a different protocol ({', '.join(differ)}) from {names[0]}; "
                             f"relaxations with different settings cannot share a manifest.")


def move(args: argparse.Namespace) -> int:
    dest = args.to.expanduser().resolve()
    dest_manifest_path = dest / "relax_manifest.json"
    wanted_labels: Optional[Set[str]] = set(read_labels(args.labels)) if args.labels else None
    wanted_states = set(args.state or STATES)
    sources = [(path.expanduser().resolve(), read_json(path.expanduser().resolve())) for path in args.source]

    if dest_manifest_path.exists():
        dest_manifest = read_json(dest_manifest_path)
        if dest_manifest.get("cluster") != args.cluster:
            raise SystemExit(f"[ERROR] {dest} belongs to cluster {dest_manifest.get('cluster')!r}, not {args.cluster!r}.")
    else:
        dest_manifest = {"artifact_type": "dft_bfgs_relaxation_campaign", "cluster": args.cluster,
                         "created_utc": utc_now(), "output_dir": str(dest), "task_count": 0,
                         "protocol": dict(sources[0][1]["protocol"]), "moved_in": [], "tasks": []}
        dest_manifest["protocol"]["calculator"] = (
            "relaxgen.common.baseline_eval_utils.build_qe_calculator over the QE i-PI socket")
    check_protocols([dest_manifest["protocol"]] + [m["protocol"] for _, m in sources],
                    [str(dest_manifest_path)] + [str(p) for p, _ in sources])

    plan = []  # (source path, source manifest, task, state)
    found: Set[str] = set()
    for path, manifest in sources:
        for task in manifest["tasks"]:
            if task.get("moved_to"):
                continue
            if wanted_labels is not None and task["label"] not in wanted_labels:
                continue
            state = state_of(task)
            if wanted_labels is not None:
                found.add(task["label"])
            if state in wanted_states:
                plan.append((path, manifest, task, state))
    if wanted_labels is not None:
        missing = sorted(wanted_labels - found)
        if missing:
            raise SystemExit(f"[ERROR] {len(missing)} labels are not in the sources (or already moved), "
                             f"e.g. {missing[:3]}.")
        unmatched = sorted(found - {t["label"] for _, _, t, _ in plan})
        if unmatched:
            raise SystemExit(f"[ERROR] {len(unmatched)} listed relaxations are not in the requested states "
                             f"{sorted(wanted_states)}, e.g. {unmatched[:3]}.")
    if args.count is not None:
        plan = plan[:args.count]
    existing = {t["label"] for t in dest_manifest["tasks"]}
    clash = [t["label"] for _, _, t, _ in plan if t["label"] in existing]
    if clash:
        raise SystemExit(f"[ERROR] {dest} already holds {len(clash)} of these labels, e.g. {clash[:3]}.")
    for _, _, task, _ in plan:
        if not Path(task["task_dir"]).is_dir():
            raise SystemExit(f"[ERROR] {task['label']}: task folder missing: {task['task_dir']}")

    by_source = Counter((str(path), state) for path, _, _, state in plan)
    for (source, state), count in sorted(by_source.items()):
        print(f"{count:5d} {state:13s} from {source}")
    print(f"{len(plan)} relaxations -> {dest} (cluster {args.cluster}; it holds {len(existing)} already)")
    if args.dry_run:
        print("dry run: nothing moved")
        return 0

    (dest / "tasks").mkdir(parents=True, exist_ok=True)
    now = utc_now()
    index = len(dest_manifest["tasks"])
    for path, manifest, task, state in plan:
        task_id = f"{index:04d}_{task['label']}"
        new_dir = dest / "tasks" / task_id
        old_dir = Path(task["task_dir"])
        new_task = dict(task)
        for key in PATH_KEYS:
            if key in task:
                new_task[key] = str(new_dir / Path(task[key]).relative_to(old_dir)) if key != "task_dir" else str(new_dir)
        new_task.update({"task_index": index, "task_id": task_id,
                         "origin": {"batch": path.parent.name, "task_id": task["task_id"],
                                    "task_index": task["task_index"], "moved_utc": now}})
        os.rename(old_dir, new_dir)
        status_path = Path(new_task["status"])
        if status_path.exists():
            status = read_json(status_path)
            status.update({key: new_task[key] for key in (*PATH_KEYS, "task_index", "task_id") if key in new_task})
            status["origin"] = new_task["origin"]
            write_json(status_path, status)
        dest_manifest["tasks"].append(new_task)
        task["moved_to"] = f"{dest.name}/tasks/{task_id}"
        task["moved_utc"] = now
        index += 1
    dest_manifest["task_count"] = len(dest_manifest["tasks"])
    dest_manifest["moved_in"].append({"utc": now, "count": len(plan),
                                      "from": sorted({str(path) for path, _, _, _ in plan})})
    write_json(dest_manifest_path, dest_manifest)
    for path, manifest in sources:
        write_json(path, manifest)
    print(f"moved; {dest_manifest_path} now lists {dest_manifest['task_count']} relaxations")
    return 0


def index(args: argparse.Namespace) -> int:
    root = args.root.expanduser().resolve()
    entries: Dict[str, Dict[str, Any]] = {}
    duplicates = []
    totals: Dict[str, Counter] = {}
    for manifest_path in sorted(root.glob("*/relax_manifest.json")):
        manifest = read_json(manifest_path)
        batch = manifest_path.parent.name
        totals[batch] = Counter()
        for task in manifest["tasks"]:
            if task.get("moved_to"):
                continue
            state = state_of(task)
            totals[batch][state] += 1
            if task["label"] in entries:
                duplicates.append((task["label"], entries[task["label"]]["batch"], batch))
            entries[task["label"]] = {"batch": batch, "cluster": manifest.get("cluster"),
                                      "task_id": task["task_id"], "state": state}
    record = {"written_utc": utc_now(), "relaxations": len(entries),
              "batches": {b: dict(c) for b, c in totals.items()}, "labels": dict(sorted(entries.items()))}
    if not args.dry_run:
        write_json(root / "index.json", record)
    for batch, counts in totals.items():
        print(f"{batch:36s} {sum(counts.values()):5d}  " + ", ".join(f"{s} {counts[s]}" for s in STATES if counts[s]))
    print(f"{len(entries)} relaxations" + ("" if args.dry_run else f" -> {root / 'index.json'}"))
    for label, first, second in duplicates[:20]:
        print(f"  DUPLICATE {label}: in {first} and {second}")
    return 1 if duplicates else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("move", help="Move relaxations into a cluster's batch folder.")
    p.add_argument("--to", type=Path, required=True, help="The batch folder (created if needed).")
    p.add_argument("--cluster", required=True, help="The cluster that runs this batch.")
    p.add_argument("--from", dest="source", type=Path, action="append", required=True,
                   help="A manifest to take relaxations from (repeatable).")
    p.add_argument("--state", action="append", choices=STATES, help="Only relaxations in this state (repeatable).")
    p.add_argument("--labels", type=Path, help="Only these labels (JSON with tasks[].label, or one per line).")
    p.add_argument("--count", type=int, help="At most this many, in source order.")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("index", help="Write index.json: every relaxation's batch folder and state.")
    p.add_argument("--root", type=Path, required=True, help="The trajectories folder.")
    p.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    return {"move": move, "index": index}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
