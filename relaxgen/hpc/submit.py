"""Submit jobs straight to Slurm, without the dispatch controller.

Two forms, both rendered from the site file instead of a hand-written launcher:

**A workload manifest on one kind of hardware** (array element = task index)::

    python -m relaxgen.hpc submit --workload scf --manifest M.json --gpus a40 --array 8-11
    python -m relaxgen.hpc submit --workload relax --manifest M.json --cpus afton:40

**Any command** (uMLIP pre-relaxations, analysis, a one-off QE run)::

    python -m relaxgen.hpc submit --gpus "a100,b200,a40" --python fairchemv1 --time 4h --mem 60G \\
        --array 0-187%8 -- {python} -m relaxgen.prerelax.relax_reconstruction_candidates_eqv3 relax \\
        --input-dir IN --output-dir OUT --task-index {array}

In a command, ``{python}`` is the chosen Python, ``{array}`` the array index,
``{ranks}`` the job's MPI ranks and ``{root}`` the repository.  With ``--qe``
the job also loads the QE build of its (single) GPU type or CPU node type, and
``{qe}`` and ``{mpirun}`` give its executable and MPI launch command.  A GPU
list in a command job becomes one constraint (``a100|b200|a40``): any of them
may run it.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from relaxgen.hpc import backends as hpc_backends
from relaxgen.hpc.jobscript import render_script, write_script
from relaxgen.hpc.site import REPO_ROOT, Site, SiteError, load_site, parse_duration, parse_memory_mb
from relaxgen.hpc.spec import parse_cpu_spec, parse_gpu_spec
from relaxgen.hpc.workload import load_workload

PLACEHOLDERS = ("python", "array", "ranks", "root", "qe", "mpirun")


def shell_command(tokens: Sequence[str], values: dict[str, str]) -> str:
    """Join a command for bash, expanding ``{name}`` placeholders.

    A token that is exactly one placeholder is inserted as is, so ``{mpirun}``
    splits into words; other tokens are quoted, with placeholders expanded
    inside double quotes.
    """

    words = []
    for token in tokens:
        bare = token[1:-1] if token.startswith("{") and token.endswith("}") else None
        if bare in values:
            words.append(values[bare])
        elif any("{" + name + "}" in token for name in values):
            escaped = token.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("`", "\\`")
            for name, value in values.items():
                escaped = escaped.replace("{" + name + "}", value)
            words.append(f'"{escaped}"')
        else:
            words.append(shlex.quote(token))
    return " ".join(words)


def _task_count(manifest: Path) -> int:
    data = json.loads(manifest.read_text(encoding="utf-8"))
    return int(data.get("task_count", len(data.get("tasks", []))))


def _record(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", encoding="utf-8") as handle:
        if new:
            handle.write("\t".join(row) + "\n")
        handle.write("\t".join(str(v) for v in row.values()) + "\n")


def _options(args: argparse.Namespace) -> hpc_backends.JobOptions:
    seconds = parse_duration(args.time) if args.time else None
    return hpc_backends.JobOptions(gpu_time=seconds, cpu_time=seconds, account=args.account,
                                   mail_user=args.mail_user, sbatch_extra=list(args.sbatch or []))


def plan_workload(site: Site, args: argparse.Namespace) -> dict[str, Any]:
    workload = load_workload(args.workload)
    gpus = parse_gpu_spec(args.gpus, list(site.gpus))
    cpus = parse_cpu_spec(args.cpus)
    if len(gpus) + len(cpus) != 1:
        raise SiteError("Without the controller nothing stops two jobs running the same task: give exactly one "
                        "--gpus or --cpus entry. Use qe_dispatch to spread a manifest over several.")
    options = _options(args)
    if gpus:
        plan = hpc_backends.gpu_backend(site, workload, gpus[0], options, yield_to_my_gpu_jobs=False)
        cap = gpus[0].max_jobs
    else:
        plan = hpc_backends.cpu_backend(site, workload, cpus[0], options)
        cap = cpus[0].max_jobs
    manifest = args.manifest.expanduser().resolve()
    backend, spec = plan["backend"], plan["spec"]
    spec.update({"site": site.name, "backend": backend["name"], "scratch": site.raw.get("scratch"),
                 "runner": {"style": workload.runner_style, "module": workload.runner_module}})
    jobs_dir = manifest.parent / "jobs"
    spec_path = jobs_dir / f"{backend['name']}.json"
    python = site.python(args.python)
    script = render_script(
        site, title=f"{workload.name} task on {backend['name']} ({site.name}); argument: MANIFEST.",
        env_names=[spec["qe"]["env"]] if spec.get("qe") and spec["qe"].get("env") else [],
        python=python, body=[f'exec {python.path} -u -m relaxgen.hpc.run {spec_path} "$@"'],
    )
    array = args.array or f"0-{_task_count(manifest) - 1}" + (f"%{cap}" if cap else "")
    log_dir = Path(args.log_dir).expanduser().resolve() if args.log_dir else manifest.parent / "slurm"
    return {
        "script_path": jobs_dir / f"{backend['name']}.sh", "script": script, "spec_path": spec_path, "spec": spec,
        "sbatch_args": backend["sbatch_args"], "array": array, "log_dir": log_dir,
        "job_name": args.job_name or f"{workload.name}_{backend['name']}", "arguments": [str(manifest)],
        "record": manifest.parent / "submission" / "submitted_jobs.tsv",
        "export": ["OVERWRITE=1"] if args.overwrite else [],
    }


def plan_command(site: Site, args: argparse.Namespace) -> dict[str, Any]:
    if not args.command:
        raise SiteError("Give --workload with --manifest, or a command after --.")
    gpus = parse_gpu_spec(args.gpus, list(site.gpus))
    cpus = parse_cpu_spec(args.cpus)
    if bool(gpus) == bool(cpus):
        raise SiteError("Give either --gpus or --cpus.")
    options = _options(args)
    python = site.python(args.python)
    env_names = list(args.env or [])
    values = {"python": shlex.quote(str(python.path)), "array": "${SLURM_ARRAY_TASK_ID:-0}",
              "ranks": "${SLURM_NTASKS:-1}", "root": shlex.quote(str(REPO_ROOT))}
    code_name = None
    if gpus:
        types = [site.gpu(request.type) for request in gpus]
        counts = {request.gpus for request in gpus}
        if len(counts) != 1 or len({gpu.partition for gpu in types}) != 1:
            raise SiteError("A command job's GPU types must share a partition and a GPU count.")
        if len(types) > 1 and not all(gpu.constraint for gpu in types):
            raise SiteError("Only GPU types selected by constraint can be combined in one job.")
        constraint = "|".join(gpu.constraint for gpu in types if gpu.constraint) or None
        seconds = options.gpu_time or site.default_time("gpu")
        mem = parse_memory_mb(args.mem) if args.mem else 32 * 1024
        count = counts.pop()
        sbatch_args = hpc_backends.gpu_request_args(
            site, types[0], count, cpus_per_gpu=args.cpus_per_task or 4, mem_per_gpu_mb=-(-mem // count),
            seconds=seconds, options=options, constraint=constraint)
        if args.qe:
            if len(types) != 1:
                raise SiteError("--qe needs exactly one GPU type: each type has its own QE build.")
            code_name = types[0].code
            owner = f"GPU type {types[0].name}"
    else:
        if len(cpus) != 1:
            raise SiteError("A command job takes one --cpus entry.")
        cpu = site.cpu(cpus[0].node_type)
        seconds = options.cpu_time or site.default_time("cpu")
        sbatch_args = hpc_backends.cpu_request_args(
            site, cpu, cpus[0], mem_per_rank_mb=parse_memory_mb(args.mem_per_rank or "4G"), seconds=seconds,
            options=options)
        if args.cpus_per_task:
            sbatch_args = [a for a in sbatch_args if not a.startswith("--cpus-per-task=")]
            sbatch_args.append(f"--cpus-per-task={args.cpus_per_task}")
        if args.qe:
            code_name = cpu.code
            owner = f"CPU node type {cpu.name}"
    if args.qe:
        qe = hpc_backends.qe_spec(site, code_name, owner)
        if qe["env"]:
            env_names.insert(0, qe["env"])
        values["qe"] = shlex.quote(qe["executable"]) if qe["executable"].startswith("/") else qe["executable"]
        values["mpirun"] = qe["mpi"].format(ranks="${SLURM_NTASKS}", nodes="${SLURM_JOB_NUM_NODES}",
                                            cpus_per_task="${SLURM_CPUS_PER_TASK:-1}")
    for name in env_names:
        if name not in site.envs:
            raise SiteError(f"Site {site.name} has no env {name!r}; it has {', '.join(site.envs)}.")
    body = [shell_command(args.command, values)]
    job_name = args.job_name or "relaxgen"
    log_dir = Path(args.log_dir).expanduser().resolve() if args.log_dir else Path.cwd() / "slurm"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    script = render_script(site, title=f"Command job {job_name} ({site.name}).", env_names=env_names,
                           python=python, body=body)
    return {
        "script_path": log_dir / "scripts" / f"{job_name}-{stamp}.sh", "script": script, "spec_path": None,
        "spec": None, "sbatch_args": sbatch_args, "array": args.array, "log_dir": log_dir, "job_name": job_name,
        "arguments": [], "record": log_dir / "submitted_jobs.tsv", "export": [],
    }


def sbatch_command(plan: dict[str, Any]) -> list[str]:
    pattern = "%x-%A_%a" if plan["array"] else "%x-%j"
    command = ["sbatch", "--parsable", f"--job-name={plan['job_name']}",
               f"--output={plan['log_dir']}/{pattern}.out", f"--error={plan['log_dir']}/{pattern}.err",
               "--export=" + ",".join(["ALL", *plan["export"]]), *plan["sbatch_args"]]
    if plan["array"]:
        command.append(f"--array={plan['array']}")
    return command + [str(plan["script_path"]), *plan["arguments"]]


def submit(args: argparse.Namespace) -> str | None:
    site = load_site(args.site)
    plan = plan_workload(site, args) if args.workload else plan_command(site, args)
    command = sbatch_command(plan)
    if args.dry_run:
        print(plan["script"])
        print("# " + shlex.join(command))
        return None
    if plan["spec_path"] is not None:
        plan["spec_path"].parent.mkdir(parents=True, exist_ok=True)
        plan["spec_path"].write_text(json.dumps(plan["spec"], indent=2) + "\n", encoding="utf-8")
    write_script(plan["script_path"], plan["script"])
    plan["log_dir"].mkdir(parents=True, exist_ok=True)
    output = subprocess.run(command, capture_output=True, text=True)
    if output.returncode != 0:
        raise SiteError(f"sbatch failed: {output.stderr.strip()}")
    job_id = output.stdout.strip().split(";")[0]
    _record(plan["record"], {
        "submitted_at": datetime.now().astimezone().isoformat(timespec="seconds"), "job_id": job_id,
        "job_name": plan["job_name"], "site": site.name, "array": plan["array"] or "",
        "script": plan["script_path"], "sbatch": shlex.join(command),
    })
    print(f"job_id={job_id}")
    print(f"script={plan['script_path']}")
    print(f"logs={plan['log_dir']}")
    return job_id


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--site", help="Site name or site.yaml path (default: detected).")
    parser.add_argument("--workload", help="Workload name or file; runs MANIFEST tasks.")
    parser.add_argument("--manifest", type=Path, help="Manifest for --workload.")
    parser.add_argument("--gpus", help="GPU entries, e.g. a100 or 'a100,b200' (command jobs).")
    parser.add_argument("--cpus", help="One CPU entry, e.g. afton:40 or parallel:42x2.")
    parser.add_argument("--array", help="Slurm array spec; workload default: every task.")
    parser.add_argument("--time", help="Time limit, e.g. 30m, 4h, 1-00:00:00 (default: site default).")
    parser.add_argument("--mem", help="Command jobs on GPUs: memory per job (default 32G).")
    parser.add_argument("--mem-per-rank", help="Command jobs on CPUs: memory per rank (default 4G).")
    parser.add_argument("--cpus-per-task", type=int, help="Command jobs: CPUs per task.")
    parser.add_argument("--python", help="Python environment from the site's pythons: (default: site default).")
    parser.add_argument("--env", action="append", help="Extra site env to set up (repeatable).")
    parser.add_argument("--qe", action="store_true", help="Command jobs: load the QE build; enables {qe}, {mpirun}.")
    parser.add_argument("--job-name")
    parser.add_argument("--account")
    parser.add_argument("--mail-user")
    parser.add_argument("--log-dir", help="Where Slurm logs (and command-job scripts) go.")
    parser.add_argument("--sbatch", action="append", metavar="ARG",
                        help="Extra sbatch argument, e.g. --sbatch=--dependency=afterok:123 (repeatable).")
    parser.add_argument("--overwrite", action="store_true", help="Workload jobs: let the runner overwrite results.")
    parser.add_argument("--dry-run", action="store_true", help="Print the script and sbatch command only.")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- COMMAND for command jobs.")


def normalize(args: argparse.Namespace) -> argparse.Namespace:
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    if args.workload and not args.manifest:
        raise SiteError("--workload needs --manifest.")
    if args.workload and args.command:
        raise SiteError("Give --workload/--manifest or a command, not both.")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    submit(normalize(parser.parse_args(argv)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
