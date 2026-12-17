"""Set up a dispatch campaign: ``config.json`` plus one job script per backend.

``qe_dispatch init`` calls :func:`init_campaign`.  The hardware comes from three
places, later ones winning:

1. the site's defaults for the workload (``defaults.campaigns.<workload>``);
2. a campaign file (``--campaign FILE``, YAML), which can also set the
   controller policy that used to be edited into ``config.json`` by hand
   (``allowed_accounts``, ``bad_node_guard``, ``log_dir``, ...);
3. command-line options (``--gpus``, ``--cpus``, ``--account``, ...).

Everything the campaign's jobs need is written under ``DISPATCH_DIR``:
``config.json`` for the controller, and ``jobs/<backend>.sh`` with
``jobs/<backend>.json`` for each backend.  A running campaign therefore never
depends on the site file again; regenerate with ``init --overwrite``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from relaxgen.hpc import backends as hpc_backends
from relaxgen.hpc.jobscript import render_script, write_script
from relaxgen.hpc.site import REPO_ROOT, Site, SiteError, load_site, parse_duration
from relaxgen.hpc.spec import parse_cpu_spec, parse_gpu_spec
from relaxgen.hpc.workload import Workload, load_workload

# Controller policy a campaign file may set; they go into config.json unchanged.
POLICY_KEYS = {
    "max_attempts", "min_segment_steps", "zero_progress_backoff_count", "zero_progress_window_seconds",
    "claim_stale_seconds", "cpu_core_budget", "cpu_preference_margin", "check_tolerances", "handover_to_gpu",
    "prefer_started", "allowed_accounts", "bad_node_guard", "log_dir",
}
# Campaign-file keys that shape the backends.
CAMPAIGN_KEYS = {
    "site", "workload", "gpus", "cpus", "account", "time", "max_jobs", "mail_user", "sbatch_extra",
    "min_balance_su", "yield_to_my_gpu_jobs", "python", "cpu_check",
}


def read_campaign_file(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    data = yaml.safe_load(Path(path).expanduser().read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise SiteError(f"{path} must contain a mapping.")
    unknown = sorted(set(data) - POLICY_KEYS - CAMPAIGN_KEYS)
    if unknown:
        raise SiteError(f"{path}: unknown key(s) {', '.join(unknown)}. Campaign keys: "
                        f"{', '.join(sorted(CAMPAIGN_KEYS))}; policy keys: {', '.join(sorted(POLICY_KEYS))}.")
    return data


def _first(*values: Any) -> Any:
    return next((value for value in values if value is not None), None)


def _check_summary(manifest: Path, workload: Workload, campaign: dict[str, Any]) -> str | None:
    """The CPU backend-check summary: as the campaign names it, else the nearest above the manifest."""

    setting = campaign.get("cpu_check", "auto")
    if setting in (None, False, "none"):
        return None
    if setting != "auto":
        return str(Path(setting).expanduser().resolve())
    folder = workload.dispatch.get("check_dir")
    if not folder:
        return None
    for directory in (manifest.parent, *manifest.parent.parents):
        summary = directory / folder / "backend_check_summary.json"
        if summary.parent.is_dir():
            return str(summary)
    if workload.dispatch.get("cpu_requires_check"):
        # No check yet: CPU backends stay off until this summary exists and passes.
        return str(manifest.parent / folder / "backend_check_summary.json")
    return None


def build_backends(site: Site, workload: Workload, gpus: str | None, cpus: str | None,
                   options: hpc_backends.JobOptions, *, yield_to_my_gpu_jobs: bool) -> list[dict[str, Any]]:
    planned = []
    for request in parse_gpu_spec(gpus, list(site.gpus)):
        planned.append(hpc_backends.gpu_backend(site, workload, request, options,
                                                yield_to_my_gpu_jobs=yield_to_my_gpu_jobs))
    for request in parse_cpu_spec(cpus):
        planned.append(hpc_backends.cpu_backend(site, workload, request, options))
    names = [plan["backend"]["name"] for plan in planned]
    if len(set(names)) != len(names):
        raise SiteError(f"Two entries give the same backend: {names}.")
    if not planned:
        raise SiteError("No GPU or CPU entries: pass --gpus and/or --cpus (or set them in the site or campaign).")
    return planned


def write_jobs(dispatch_dir: Path, site: Site, workload: Workload, planned: list[dict[str, Any]],
               python_name: str | None) -> None:
    python = site.python(python_name)
    for plan in planned:
        backend, spec = plan["backend"], plan["spec"]
        spec.update({
            "site": site.name, "backend": backend["name"], "scratch": site.raw.get("scratch"),
            "runner": {"style": workload.runner_style, "module": workload.runner_module},
        })
        spec_path = dispatch_dir / "jobs" / f"{backend['name']}.json"
        spec_path.parent.mkdir(parents=True, exist_ok=True)
        spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        env_names = [spec["qe"]["env"]] if spec.get("qe") and spec["qe"].get("env") else []
        script = render_script(
            site,
            title=f"{workload.name} task on backend {backend['name']} ({site.name}); "
                  f"argument: MANIFEST, array index: task.",
            env_names=env_names,
            python=python,
            notes=["Submitted by qe_dispatch tick with:",
                   "  sbatch " + " ".join(backend["sbatch_args"]) + " <this script> MANIFEST"],
            body=[f'exec {python.path} -u -m relaxgen.hpc.run {spec_path} "$@"'],
        )
        backend["script"] = str(write_script(dispatch_dir / "jobs" / f"{backend['name']}.sh", script))


def init_campaign(
    *,
    dispatch_dir: Path,
    manifest: Path,
    job_name: str,
    workload: str | None = None,
    site: str | None = None,
    gpus: str | None = None,
    cpus: str | None = None,
    campaign_file: Path | None = None,
    account: str | None = None,
    gpu_time: str | None = None,
    cpu_time: str | None = None,
    cpu_core_budget: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    dispatch_dir = dispatch_dir.expanduser().resolve()
    config_path = dispatch_dir / "config.json"
    if config_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {config_path}; pass --overwrite.")
    manifest = manifest.expanduser().resolve()
    campaign = read_campaign_file(campaign_file)

    site_obj = load_site(_first(site, campaign.get("site")))
    workload_obj = load_workload(_first(workload, campaign.get("workload"), "relax"))
    defaults = site_obj.campaign_defaults(workload_obj.name)
    gpu_text = _first(gpus, campaign.get("gpus"), defaults.get("gpus"))
    cpu_text = _first(cpus, campaign.get("cpus"), defaults.get("cpus"))
    times = {**(defaults.get("time") or {}), **(campaign.get("time") or {})}
    max_jobs = campaign.get("max_jobs") or {}
    options = hpc_backends.JobOptions(
        gpu_time=parse_duration(_first(gpu_time, times.get("gpu"))) if _first(gpu_time, times.get("gpu")) else None,
        cpu_time=parse_duration(_first(cpu_time, times.get("cpu"))) if _first(cpu_time, times.get("cpu")) else None,
        account=_first(account, campaign.get("account")),
        mail_user=campaign.get("mail_user"),
        sbatch_extra=[str(a) for a in campaign.get("sbatch_extra") or []],
        gpu_max_jobs=int(max_jobs.get("gpu", defaults.get("gpu_max_jobs", 10))),
        cpu_max_jobs=int(max_jobs.get("cpu", defaults.get("cpu_max_jobs", 5))),
    )
    dispatch = workload_obj.dispatch
    yield_to = bool(_first(campaign.get("yield_to_my_gpu_jobs"), dispatch.get("yield_to_my_gpu_jobs"), False))
    planned = build_backends(site_obj, workload_obj, gpu_text, cpu_text, options, yield_to_my_gpu_jobs=yield_to)

    check = _check_summary(manifest, workload_obj, campaign)
    cpu_index = 0
    for plan in planned:
        backend = plan["backend"]
        if campaign.get("min_balance_su") is not None:
            backend["min_balance_su"] = float(campaign["min_balance_su"])
        if backend["kind"] == "cpu" and check:
            backend["check"] = {"summary": check, "task_index": cpu_index}
            cpu_index += 1

    config = {
        "cluster": site_obj.name,
        "site": site_obj.name,
        "site_files": [str(p) for p in site_obj.files],
        # The controller keys its relaxation logic on this: "relax" or "scf".
        "workload": workload_obj.runner_style,
        "workload_name": workload_obj.name,
        "runner": {"style": workload_obj.runner_style, "module": workload_obj.runner_module},
        "resources": {"gpus": gpu_text, "cpus": cpu_text},
        "project_root": str(REPO_ROOT),
        "manifest": manifest.as_posix(),
        "job_name": job_name,
        "max_attempts": 3,
        # Relaxations: a backend whose segment cannot fit this many slow-case steps
        # is not used, and a backend with this many zero-progress segments inside
        # the window is backed off for the rest of the window.
        "min_segment_steps": int(dispatch.get("min_segment_steps", 3)),
        "zero_progress_backoff_count": 2,
        "zero_progress_window_seconds": 48 * 3600,
        "claim_stale_seconds": 900,
        "cpu_core_budget": cpu_core_budget if cpu_core_budget is not None else 1000,
        # A CPU backend is used only when GPU completion is this many times later.
        "cpu_preference_margin": 1.0,
        "check_tolerances": {"energy_mev": 0.1, "max_force_ev_per_angstrom": 1.0e-3},
        # Relaxations running on CPU move to a GPU as soon as one of their GPU jobs starts.
        "handover_to_gpu": bool(dispatch.get("handover_to_gpu", workload_obj.runner_style == "relax")),
        "backends": [plan["backend"] for plan in planned],
    }
    for key in POLICY_KEYS & set(campaign):
        if key == "cpu_core_budget" and cpu_core_budget is not None:
            continue
        config[key] = campaign[key]

    write_jobs(dispatch_dir, site_obj, workload_obj, planned, campaign.get("python"))
    from relaxgen.dispatch.qe_dispatch import write_json_atomic

    write_json_atomic(config_path, config)
    for sub in ("claims", "events", "slurm", "preempt"):
        (dispatch_dir / sub).mkdir(parents=True, exist_ok=True)
    return config
