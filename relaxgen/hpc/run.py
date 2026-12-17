"""Start one manifest task inside a Slurm job, on whatever hardware the job spec names.

A generated job script sets up the site's environment and then runs::

    python -m relaxgen.hpc.run JOB_SPEC.json MANIFEST

for array element ``$SLURM_ARRAY_TASK_ID``.  This module does what every old
launcher repeated by hand:

* checks that the job got the GPUs it asked for (count and ``nvidia-smi`` name),
  so a job never runs QE built for another GPU;
* finds the QE executable (a path, or a name on ``PATH`` after module loads);
* fills the site's MPI launch template with the job's ranks;
* picks k-point pools (one per GPU, or the job spec's CPU choice);
* reads the job's end time, so a relaxation stops before Slurm kills it;
* for multi-node jobs, exports the site's node check for the dispatch worker and
  puts QE's scratch on a shared file system;
* runs the workload's runner, under ``qe_dispatch worker`` when the controller
  submitted the job (``DISPATCH_DIR`` set).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Mapping, Sequence

from relaxgen.hpc.site import expand_path


class JobSetupError(SystemExit):
    def __init__(self, message: str) -> None:
        print(f"[ERROR] {message}", file=sys.stderr)
        super().__init__(2)


def gpu_names() -> list[str]:
    try:
        output = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                capture_output=True, text=True, check=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise JobSetupError(f"nvidia-smi failed: {error}") from error
    return [line.strip() for line in output.splitlines() if line.strip()]


def job_deadline(environ: Mapping[str, str]) -> str | None:
    """The job's end time from squeue (the array element, not the whole array)."""

    array_job, task = environ.get("SLURM_ARRAY_JOB_ID"), environ.get("SLURM_ARRAY_TASK_ID")
    job = f"{array_job}_{task}" if array_job and task else environ.get("SLURM_JOB_ID")
    if not job:
        return None
    try:
        output = subprocess.run(["squeue", "-h", "-j", job, "-o", "%e"], capture_output=True, text=True,
                                check=True, timeout=60).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return None
    return output[0] if output and output[0] not in ("N/A", "Unknown") else None


def build_command(
    spec: dict,
    manifest: Path,
    task_index: int,
    environ: Mapping[str, str],
    *,
    gpus: Callable[[], list[str]] = gpu_names,
    deadline: Callable[[Mapping[str, str]], str | None] = job_deadline,
    which: Callable[[str], str | None] = shutil.which,
    python: str = sys.executable,
) -> tuple[list[str], dict[str, str]]:
    """The command to execute and the environment variables to add."""

    qe = spec.get("qe")
    if not qe:
        raise JobSetupError(f"Job spec {spec.get('backend')} has no QE code; it cannot run a QE workload.")
    executable = qe["executable"]
    if not Path(executable).is_absolute():
        executable = which(executable) or ""
        if not executable:
            raise JobSetupError(f"{qe['executable']} is not on PATH after the {qe.get('env')} setup.")
    if not os.access(executable, os.X_OK):
        raise JobSetupError(f"QE executable is not executable: {executable}")

    ranks = int(environ.get("SLURM_NTASKS") or spec["ranks"])
    nodes = int(environ.get("SLURM_JOB_NUM_NODES") or spec["nodes"])
    if spec["kind"] == "gpu":
        names = gpus()
        if len(names) != spec["gpus"]:
            raise JobSetupError(f"Expected {spec['gpus']} GPU(s) for {spec['backend']}, nvidia-smi shows "
                                f"{len(names)}: {names}.")
        wrong = [name for name in names if not re.search(spec["gpu_match"], name, re.IGNORECASE)]
        if wrong:
            raise JobSetupError(f"{spec['backend']} runs the {spec['device']} QE build, but the job got "
                                f"{wrong[0]} (does not match {spec['gpu_match']!r}).")
        if ranks != spec["gpus"]:
            raise JobSetupError(f"One MPI rank per GPU is required: {ranks} tasks, {spec['gpus']} GPUs.")
        npool = ranks
        device = f"{len(names)}x {names[0]}"
    else:
        npool = int(spec.get("npool") or 1)
        if ranks % npool:
            raise JobSetupError(f"{npool} k-point pools do not divide {ranks} ranks.")
        device = f"cpu:{environ.get('SLURM_JOB_NODELIST', 'local')}:{ranks}ranks:{npool}pools"
    mpi = qe["mpi"].format(ranks=ranks, nodes=nodes, cpus_per_task=environ.get("SLURM_CPUS_PER_TASK") or 1)

    extra_env: dict[str, str] = {}
    if "QE_TMP_BASE_DIR" not in environ:
        if nodes > 1:
            # Every rank opens QE's outdir; a node-local TMPDIR exists only on the first node.
            scratch = expand_path(spec.get("scratch") or "~")
            extra_env["QE_TMP_BASE_DIR"] = str(scratch / "qe_tmp" / environ.get("SLURM_JOB_ID", "local"))
        else:
            extra_env["QE_TMP_BASE_DIR"] = environ.get("TMPDIR") or "/tmp"
    if nodes > 1 and qe.get("node_check") and environ.get("DISPATCH_DIR"):
        extra_env["DISPATCH_NODE_CHECK"] = qe["node_check"].format(ranks=ranks, nodes=nodes)

    runner = spec["runner"]
    command = [python, "-u", "-m", runner["module"], "run-task", "--manifest", str(manifest),
               "--task-index", str(task_index), "--backend", spec["device"]]
    if runner["style"] == "relax":
        command += ["--allocated-device", device, "--qe-executable", executable, "--npool", str(npool),
                    "--mpi-command", mpi]
        end = deadline(environ)
        if end:
            command += ["--deadline", end]
    else:
        command += ["--allocated-gpu-name", device, "--qe-executable", executable, "--npool", str(npool),
                    "--ndiag", "1", "--mpi-command", mpi]
        if environ.get("OVERWRITE") == "1":
            command.append("--overwrite")

    if environ.get("DISPATCH_DIR"):
        backend = environ.get("DISPATCH_BACKEND")
        if not backend:
            raise JobSetupError("DISPATCH_BACKEND must accompany DISPATCH_DIR.")
        command = [python, "-u", "-m", "relaxgen.dispatch.qe_dispatch", "worker",
                   "--dispatch-dir", environ["DISPATCH_DIR"], "--task-index", str(task_index),
                   "--backend", backend, "--", *command]
    return command, extra_env


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job_spec", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--task-index", type=int, help="Default: $SLURM_ARRAY_TASK_ID.")
    parser.add_argument("--dry-run", action="store_true", help="Print the command instead of running it.")
    args = parser.parse_args(argv)

    task = args.task_index if args.task_index is not None else os.environ.get("SLURM_ARRAY_TASK_ID")
    if task is None:
        raise JobSetupError("No task index: submit as a Slurm array or pass --task-index.")
    spec = json.loads(args.job_spec.read_text(encoding="utf-8"))
    manifest = args.manifest.expanduser().resolve()
    if not manifest.is_file():
        raise JobSetupError(f"Manifest is not readable: {manifest}")
    command, extra_env = build_command(spec, manifest, int(task), os.environ)
    for key, value in extra_env.items():
        os.environ[key] = value
        print(f"[INFO] {key}={value}")
    print(f"[INFO] Task {task} on {spec['backend']} ({spec['site']}).")
    print("[INFO] Command: " + " ".join(subprocess.list2cmdline([part]) for part in command))
    if args.dry_run:
        return 0
    sys.stdout.flush()
    os.execv(command[0], command)
    return 0  # not reached


if __name__ == "__main__":
    raise SystemExit(main())
