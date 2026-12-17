"""Check a site file against the cluster it describes.

``python -m relaxgen.hpc check`` is the first thing to run on a new cluster.  It
loads the site (detected, or ``--site``) and reports, one line per item:

* Python environments and QE executables that do not exist;
* environment files (``source:``) that do not exist;
* partitions, constraints (Slurm features) and gres types that ``sinfo`` does
  not know, so a typo in the site file shows up before a job sits in the queue
  forever;
* GPU types without a QE build (fine for uMLIP jobs, not for QE workloads).

Executables found only after module loads (``pw.x``) cannot be checked here;
the short test campaign in ``sites/README.md`` checks them in a real job.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from relaxgen.hpc.site import Site


def sinfo_inventory() -> dict[str, set[str]] | None:
    try:
        output = subprocess.run(["sinfo", "-h", "-o", "%R|%f|%G"], capture_output=True, text=True,
                                check=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    partitions, features, gres = set(), set(), set()
    for line in output.splitlines():
        partition, feature_text, gres_text = (line.split("|") + ["", ""])[:3]
        partitions.add(partition.strip())
        features.update(f for f in feature_text.split(",") if f and f != "(null)")
        for item in gres_text.split(","):
            parts = item.split("(")[0].split(":")
            if len(parts) >= 3 and parts[0] == "gpu":
                gres.add(parts[1])
    return {"partitions": partitions, "features": features, "gres": gres}


def check_site(site: Site, inventory: dict[str, set[str]] | None = None) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []

    def add(ok: bool | None, item: str, detail: str) -> None:
        rows.append(("ok" if ok else "warn" if ok is None else "FAIL", item, detail))

    for name in site.files:
        add(True, "site file", str(name))
    for python in site.pythons.values():
        add(python.path.is_file(), f"python {python.name}", str(python.path))
    for env in site.envs.values():
        for path in env.source:
            add(path.is_file(), f"env {env.name}", f"source {path}")
    for code in site.codes.values():
        if code.executable.startswith("/"):
            add(Path(code.executable).is_file(), f"code {code.name}", code.executable)
        else:
            add(None, f"code {code.name}", f"{code.executable} is found on PATH inside the job (after env "
                                           f"{code.env}); test it with a short job")
    for gpu in site.gpus.values():
        detail = f"partition {gpu.partition}, constraint {gpu.constraint}, gres {gpu.gres}"
        if gpu.code is None:
            add(None, f"gpu {gpu.name}", detail + "; no QE build (uMLIP and other command jobs only)")
        else:
            add(True, f"gpu {gpu.name}", detail + f"; QE code {gpu.code}")
    for cpu in site.cpus.values():
        add(True, f"cpu {cpu.name}", f"partition {cpu.partition}, constraint {cpu.constraint}, "
                                     f"{cpu.cores} cores, {cpu.memory_mb // 1024} GB, up to {cpu.max_nodes} node(s)")

    if inventory is None:
        add(None, "sinfo", "not available here; partitions, features and gres were not checked")
        return rows
    for gpu in site.gpus.values():
        add(gpu.partition in inventory["partitions"], f"gpu {gpu.name}", f"partition {gpu.partition} in sinfo")
        if gpu.constraint:
            missing = [f for f in gpu.constraint.replace("&", "|").split("|") if f not in inventory["features"]]
            add(not missing, f"gpu {gpu.name}", f"feature {gpu.constraint} in sinfo"
                + (f" (missing: {', '.join(missing)})" if missing else ""))
        if gpu.gres:
            add(gpu.gres in inventory["gres"], f"gpu {gpu.name}", f"gres type {gpu.gres} in sinfo")
    for cpu in site.cpus.values():
        add(cpu.partition in inventory["partitions"], f"cpu {cpu.name}", f"partition {cpu.partition} in sinfo")
        if cpu.constraint:
            add(cpu.constraint in inventory["features"], f"cpu {cpu.name}", f"feature {cpu.constraint} in sinfo")
    ticker_partition = site.ticker.get("partition")
    if ticker_partition:
        add(ticker_partition in inventory["partitions"], "ticker", f"partition {ticker_partition} in sinfo")
    return rows


def print_rows(rows: list[tuple[str, str, str]]) -> int:
    width = max(len(item) for _, item, _ in rows)
    for state, item, detail in rows:
        print(f"{state:4s}  {item:{width}s}  {detail}")
    failures = sum(1 for state, _, _ in rows if state == "FAIL")
    print(f"\n{failures} problem(s)." if failures else "\nNo problems found.")
    return 1 if failures else 0
