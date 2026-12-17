"""relaxgen's cluster layer: site files, job submission and controller ticks.

    python -m relaxgen.hpc sites                 list site files and which one matches here
    python -m relaxgen.hpc show [--site S]       the resolved site: GPU and CPU types, codes, defaults
    python -m relaxgen.hpc check [--site S]      check a site file against this cluster (sinfo, paths)
    python -m relaxgen.hpc submit ...            submit a manifest or any command without the controller
    python -m relaxgen.hpc ticker --dispatch-dir D   start a campaign's ticker job (or print scrontab lines)

Campaigns are set up with ``python -m relaxgen.dispatch.qe_dispatch init``,
which reads the same site files.  See sites/README.md.
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from relaxgen.hpc import check, submit, ticker
from relaxgen.hpc.site import (
    SITES_DIR, SiteError, available_sites, detect_site, format_duration, load_site, slurm_cluster_name,
)


def show(site_name: str | None) -> int:
    site = load_site(site_name)
    print(f"site {site.name}: {site.description}")
    print(f"files: {', '.join(str(p) for p in site.files)}")
    print(f"pythons: {', '.join(f'{p.name}={p.path}' for p in site.pythons.values())} "
          f"(default {site.default_python})")
    print("GPU types (for --gpus):")
    for gpu in site.gpus.values():
        limit = site.max_time_seconds(gpu.partition)
        print(f"  {gpu.name:14s} partition={gpu.partition} constraint={gpu.constraint} gres={gpu.gres} "
              f"code={gpu.code} max/job={gpu.max_per_job}"
              + (f" time<={format_duration(limit)}" if limit else ""))
    print("CPU node types (for --cpus TYPE:RANKSxNODES):")
    for cpu in site.cpus.values():
        default = " (default)" if cpu.name == site.default_cpu else ""
        print(f"  {cpu.name:14s} partition={cpu.partition} constraint={cpu.constraint} cores={cpu.cores} "
              f"memory={cpu.memory_mb // 1024}G nodes<={cpu.max_nodes} code={cpu.code}{default}")
    for workload, values in site.defaults.get("campaigns", {}).items():
        print(f"default {workload} campaign: gpus={values.get('gpus')} cpus={values.get('cpus')}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m relaxgen.hpc", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="subcommand", required=True)
    sub.add_parser("sites", help="List site files and the one detected here.")
    show_parser = sub.add_parser("show", help="Print the resolved site.")
    show_parser.add_argument("--site")
    check_parser = sub.add_parser("check", help="Check a site file against this cluster.")
    check_parser.add_argument("--site")
    check_parser.add_argument("--no-sinfo", action="store_true", help="Skip the sinfo comparison.")
    submit.add_arguments(sub.add_parser("submit", help="Submit a manifest or a command without the controller."))
    ticker.add_start_arguments(sub.add_parser("ticker", help="Start a campaign's ticker."))
    args = parser.parse_args(argv)

    try:
        if args.subcommand == "sites":
            try:
                detected = detect_site()
            except SiteError:
                detected = None
            print(f"Slurm ClusterName here: {slurm_cluster_name() or 'unknown'}")
            for name in available_sites():
                print(f"  {name}{'   <- detected' if name == detected else ''}   ({SITES_DIR / name / 'site.yaml'})")
            if detected is None:
                print("No site matches this cluster; see sites/README.md to add one.")
            return 0
        if args.subcommand == "show":
            return show(args.site)
        if args.subcommand == "check":
            site = load_site(args.site)
            return check.print_rows(check.check_site(site, None if args.no_sinfo else check.sinfo_inventory()))
        if args.subcommand == "submit":
            submit.submit(submit.normalize(args))
            return 0
        return ticker.start(args)
    except SiteError as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
