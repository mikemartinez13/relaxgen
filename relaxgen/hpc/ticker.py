"""Run a campaign's controller ticks on a schedule, on any Slurm cluster.

Two modes, chosen by the site (``ticker.mode``) or ``--mode``:

``job``
    A one-core job ticks every few minutes.  When it starts it queues its
    successor (same name, ``--dependency=singleton``), so ticks continue past the
    time limit.  It stops, and cancels the successor, once every unit is done,
    failed or withdrawn, or when ``DISPATCH_DIR/STOP_TICKER`` exists.  This works
    on any Slurm cluster, including ones without ``scrontab``.

``scrontab``
    Prints a ``scrontab`` entry to add with ``scrontab -e``; nothing is changed
    automatically.

Every worker that exits also runs a tick, so ticks also happen without either.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from relaxgen.hpc.backends import common_args, JobOptions
from relaxgen.hpc.jobscript import render_script, write_script
from relaxgen.hpc.site import REPO_ROOT, SiteError, format_duration, load_site, parse_duration


def campaign_finished(dispatch_dir: Path) -> bool:
    log = dispatch_dir / "log.jsonl"
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    last = json.loads(lines[-1]) if lines else None
    return bool(last and "units" in last and not last.get("dry_run")
                and last["done"] + last["failed"] + last.get("withdrawn", 0) == last["units"])


def ticker_command(dispatch_dir: Path, *, mode: str | None, minutes: int, time_limit: str | None) -> dict[str, Any]:
    config = json.loads((dispatch_dir / "config.json").read_text(encoding="utf-8"))
    site = load_site(config.get("site"))
    settings = dict(site.ticker)
    mode = mode or settings.get("mode", "job")
    python = site.python(settings.get("python"))
    tick = f"cd {shlex.quote(str(REPO_ROOT))} && {python.path} -m relaxgen.dispatch.qe_dispatch tick " \
           f"--dispatch-dir {shlex.quote(str(dispatch_dir))} > /dev/null"
    name = f"tick_{config['job_name']}"
    if mode == "scrontab":
        partition = settings.get("partition", "")
        return {"mode": mode, "lines": [
            f"# qe_dispatch ticks for {config['job_name']} ({dispatch_dir})",
            f"#SCRON -p {partition} -t 00:10:00 -c 1 --mem=2G -J {name}",
            f"#SCRON -o {dispatch_dir}/slurm/scron-%j.out",
            f"*/{minutes} * * * * {tick}",
        ]}
    if mode != "job":
        raise SiteError(f"Unknown ticker mode {mode!r}; use job or scrontab.")
    seconds = parse_duration(time_limit or settings.get("time", "1-00:00:00"))
    script_path = dispatch_dir / "jobs" / "ticker.sh"
    sbatch = [
        "sbatch", "--parsable", f"--job-name={name}", f"--partition={settings['partition']}", "--nodes=1",
        "--ntasks=1", "--cpus-per-task=1", f"--mem={settings.get('mem', '2G')}",
        f"--time={format_duration(seconds)}", f"--output={dispatch_dir}/slurm/%x-%j.out",
        *common_args(site, JobOptions(account=config.get("ticker_account") or settings.get("account")
                                      or _account(config))),
        str(script_path),
    ]
    script = render_script(
        site, title=f"Controller ticks for {config['job_name']} every {minutes} min ({site.name}).",
        env_names=[], python=python,
        body=[f"exec {python.path} -u -m relaxgen.hpc.ticker loop --dispatch-dir {shlex.quote(str(dispatch_dir))} "
              f"--minutes {minutes}"],
    )
    return {"mode": mode, "script_path": script_path, "script": script, "sbatch": sbatch, "name": name}


def _account(config: dict[str, Any]) -> str | None:
    for backend in config.get("backends", []):
        for arg in backend.get("sbatch_args", []):
            if arg.startswith("--account="):
                return arg.split("=", 1)[1]
    return None


def start(args: argparse.Namespace) -> int:
    dispatch_dir = args.dispatch_dir.expanduser().resolve()
    plan = ticker_command(dispatch_dir, mode=args.mode, minutes=args.minutes, time_limit=args.time)
    if plan["mode"] == "scrontab":
        print("Add these lines with `scrontab -e`:\n")
        print("\n".join(plan["lines"]))
        return 0
    if args.dry_run:
        print(plan["script"])
        print("# " + shlex.join(plan["sbatch"]))
        return 0
    write_script(plan["script_path"], plan["script"])
    (plan["script_path"].with_suffix(".json")).write_text(json.dumps({"sbatch": plan["sbatch"]}, indent=2) + "\n")
    job = subprocess.run(plan["sbatch"], capture_output=True, text=True, check=True).stdout.strip()
    print(f"ticker job {job} ({plan['name']}); stop it with: touch {dispatch_dir}/STOP_TICKER")
    return 0


def loop(args: argparse.Namespace) -> int:
    """Inside the ticker job: queue a successor, then tick until the campaign is done."""

    from datetime import datetime

    from relaxgen.dispatch.qe_dispatch import SlurmCLI, status, tick
    from relaxgen.hpc.run import job_deadline

    end = job_deadline(os.environ)
    end_time = datetime.fromisoformat(end).timestamp() if end else None
    dispatch_dir = args.dispatch_dir.expanduser().resolve()
    name = os.environ.get("SLURM_JOB_NAME", "")
    user = os.environ.get("USER", "")
    saved = dispatch_dir / "jobs" / "ticker.json"
    if name and saved.exists():
        pending = subprocess.run(["squeue", "-h", "-u", user, "-n", name, "-t", "PENDING", "-o", "%i"],
                                 capture_output=True, text=True).stdout.strip()
        if not pending:
            command = json.loads(saved.read_text())["sbatch"]
            command = [*command[:-1], "--dependency=singleton", command[-1]]
            subprocess.run(command, check=False)
    while True:
        if (dispatch_dir / "STOP_TICKER").exists() or campaign_finished(dispatch_dir):
            print(f"[INFO] {time.strftime('%Y-%m-%dT%H:%M:%S')} Stopping: campaign finished or STOP_TICKER present.")
            if name:
                subprocess.run(["scancel", "-u", user, "-n", name, "-t", "PENDING"], check=False)
            return 0
        try:
            tick(dispatch_dir, SlurmCLI())
            status(dispatch_dir)
        except Exception as error:  # keep ticking; the next tick retries
            print(f"[WARN] {time.strftime('%Y-%m-%dT%H:%M:%S')} tick failed: {type(error).__name__}: {error}")
        sys.stdout.flush()
        if end_time is not None and time.time() + args.minutes * 60 + 120 > end_time:
            # Leave before Slurm's time limit can stop a tick halfway; the successor takes over.
            print(f"[INFO] {time.strftime('%Y-%m-%dT%H:%M:%S')} Time limit near; the next ticker job continues.")
            return 0
        time.sleep(args.minutes * 60)


def add_start_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dispatch-dir", type=Path, required=True)
    parser.add_argument("--minutes", type=int, default=10)
    parser.add_argument("--mode", choices=("job", "scrontab"), help="Default: the site's ticker.mode.")
    parser.add_argument("--time", help="Ticker job time limit (default: the site's ticker.time).")
    parser.add_argument("--dry-run", action="store_true")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    add_start_arguments(sub.add_parser("start", help="Start the ticker job or print scrontab lines."))
    loop_parser = sub.add_parser("loop", help="Tick loop run inside the ticker job.")
    loop_parser.add_argument("--dispatch-dir", type=Path, required=True)
    loop_parser.add_argument("--minutes", type=int, default=10)
    args = parser.parse_args(argv)
    return start(args) if args.command == "start" else loop(args)


if __name__ == "__main__":
    raise SystemExit(main())
