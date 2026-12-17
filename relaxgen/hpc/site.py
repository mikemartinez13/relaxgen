"""Cluster site files: one YAML file per cluster describes everything cluster-specific.

A site file (``sites/<name>/site.yaml``) says which GPU and CPU node types a
cluster has, how to request them from Slurm, which QE build runs on each, and
how to set up its modules and MPI.  Nothing else in the repository names a
partition, a constraint or a module.  The layout follows nf-core's
institutional profiles: one folder per cluster, kept in the repository, with
any shell setup the cluster needs beside its ``site.yaml``.

A user can override any value without editing the shared file: a file
``~/.config/relaxgen/sites/<name>.yaml`` (or under ``$RELAXGEN_CONFIG_DIR``) is
merged over the site file, so personal paths, accounts or e-mail stay out of the
repository.

``sites/README.md`` documents every key; ``sites/example/site.yaml`` is a
commented template for a new cluster.
"""

from __future__ import annotations

import copy
import os
import re
import socket
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SITES_DIR = REPO_ROOT / "sites"
TEMPLATE_SITES = {"example"}


class SiteError(ValueError):
    """A site file, resource request or workload that cannot work on this cluster."""


# --------------------------------------------------------------------------
# Units
# --------------------------------------------------------------------------

_MEMORY_UNITS = {"K": 1 / 1024, "M": 1, "G": 1024, "T": 1024 * 1024}


def parse_memory_mb(value: Any) -> int:
    """``60G``, ``750G``, ``16000M``, ``1T`` or a plain number of MB -> MB."""

    if isinstance(value, (int, float)):
        return int(value)
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMGT])?B?\s*", str(value), re.IGNORECASE)
    if not match:
        raise SiteError(f"Cannot read memory {value!r}; use e.g. 60G or 16000M.")
    return int(float(match.group(1)) * _MEMORY_UNITS[(match.group(2) or "M").upper()])


def format_memory(mb: int) -> str:
    return f"{mb // 1024}G" if mb % 1024 == 0 else f"{mb}M"


def parse_duration(value: Any) -> int:
    """Seconds from ``30m``, ``12h``, ``2d``, ``HH:MM:SS``, ``D-HH:MM:SS`` or minutes."""

    if isinstance(value, (int, float)):
        return int(value) * 60  # Slurm: a bare number is minutes
    text = str(value).strip()
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([smhd])", text, re.IGNORECASE)
    if match:
        return int(float(match.group(1)) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[match.group(2).lower()])
    days = 0
    if "-" in text:
        day_text, text = text.split("-", 1)
        days = int(day_text)
        parts = [int(p) for p in text.split(":")] + [0, 0]
        hours, minutes, seconds = parts[:3]
    else:
        parts = [int(p) for p in text.split(":")]
        if len(parts) == 3:
            hours, minutes, seconds = parts
        elif len(parts) == 2:
            hours, minutes, seconds = 0, parts[0], parts[1]
        elif len(parts) == 1:
            hours, minutes, seconds = 0, parts[0], 0
        else:
            raise SiteError(f"Cannot read duration {value!r}.")
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def format_duration(seconds: int) -> str:
    days, rest = divmod(int(seconds), 86400)
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    clock = f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{days}-{clock}" if days else clock


def expand_path(value: str | os.PathLike[str], base: Path | None = None) -> Path:
    """Expand ``~`` and environment variables; resolve relative paths against ``base``."""

    path = Path(os.path.expandvars(os.path.expanduser(str(value))))
    if base is not None and not path.is_absolute():
        path = base / path
    return path


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _list(value: Any) -> list[Any]:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


# --------------------------------------------------------------------------
# Site model
# --------------------------------------------------------------------------


@dataclass
class Env:
    """Shell setup for a job: modules, sourced files, exports and extra commands."""

    name: str
    purge: bool = False
    modules: list[str] = field(default_factory=list)
    source: list[Path] = field(default_factory=list)
    export: dict[str, str] = field(default_factory=dict)
    pre_run: str = ""


@dataclass
class Code:
    """One executable (a QE build) and how to start it."""

    name: str
    executable: str          # absolute path, or a name found on PATH after ``env`` is set up
    env: str | None
    mpi: str                 # launch template with {ranks} and {cpus_per_task}
    node_check: str | None = None   # multi-node jobs: command that must pass before claiming work


@dataclass
class PythonEnv:
    name: str
    path: Path
    pythonpath: bool = True  # put the repository on PYTHONPATH (fairchem v2 runs without it)


@dataclass
class GpuType:
    name: str
    partition: str
    constraint: str | None
    gres: str | None          # Slurm gres type, as squeue/sinfo report it
    typed_gres: bool          # request --gres=gpu:<gres>:N instead of --gres=gpu:N
    match: str                # regex the allocated GPU's nvidia-smi name must match
    code: str | None
    queue_partitions: list[str]
    features: list[str]
    max_per_job: int
    wait_prior_seconds: float | None


@dataclass
class CpuType:
    name: str
    partition: str
    constraint: str | None
    cores: int                # usable cores per node
    memory_mb: int            # usable memory per node
    max_nodes: int
    min_nodes: int
    min_ranks: int            # QOS minimum CPUs per job
    code: str | None
    queue_partitions: list[str]
    wait_prior_seconds: float | None


@dataclass
class Site:
    name: str
    description: str
    folder: Path
    files: list[Path]
    pythons: dict[str, PythonEnv]
    default_python: str
    job: dict[str, Any]
    envs: dict[str, Env]
    codes: dict[str, Code]
    mpi: dict[str, str]
    partitions: dict[str, dict[str, Any]]
    gpus: dict[str, GpuType]
    cpus: dict[str, CpuType]
    default_cpu: str | None
    defaults: dict[str, Any]
    ticker: dict[str, Any]
    raw: dict[str, Any]

    def gpu(self, name: str) -> GpuType:
        for key, gpu in self.gpus.items():
            if key.lower() == name.lower():
                return gpu
        raise SiteError(f"Site {self.name} has no GPU type {name!r}; it has {', '.join(self.gpus) or 'none'}.")

    def cpu(self, name: str | None) -> CpuType:
        name = name or self.default_cpu
        if name is None:
            raise SiteError(f"Site {self.name} has no default CPU node type; name one, e.g. "
                            f"{next(iter(self.cpus), 'NODETYPE')}:42x2.")
        for key, cpu in self.cpus.items():
            if key.lower() == name.lower():
                return cpu
        raise SiteError(f"Site {self.name} has no CPU node type {name!r}; it has {', '.join(self.cpus) or 'none'}.")

    def code(self, name: str) -> Code:
        if name not in self.codes:
            raise SiteError(f"Site {self.name} has no code {name!r}.")
        return self.codes[name]

    def python(self, name: str | None = None) -> PythonEnv:
        name = name or self.default_python
        if name in self.pythons:
            return self.pythons[name]
        candidate = expand_path(name)
        if candidate.is_absolute():
            return PythonEnv(name, candidate)
        raise SiteError(f"Site {self.name} has no Python environment {name!r}; it has {', '.join(self.pythons)}.")

    def max_time_seconds(self, partition: str) -> int | None:
        limit = self.partitions.get(partition, {}).get("max_time")
        return parse_duration(limit) if limit else None

    def default_time(self, kind: str) -> int:
        times = self.defaults.get("time", {})
        if kind not in times:
            raise SiteError(f"Site {self.name} sets no default {kind} job time (defaults.time.{kind}).")
        return parse_duration(times[kind])

    def default_wait(self, kind: str) -> float | None:
        hours = self.defaults.get("wait_prior_hours", {}).get(kind)
        return None if hours is None else float(hours) * 3600

    def campaign_defaults(self, workload: str) -> dict[str, Any]:
        return dict(self.defaults.get("campaigns", {}).get(workload, {}))


def _wait_prior(entry: dict[str, Any]) -> float | None:
    hours = entry.get("wait_prior_hours")
    return None if hours is None else float(hours) * 3600


def fill_vars(text: str, variables: dict[str, str]) -> str:
    """Replace ``{name}`` for each site variable; other braces are left alone."""

    for key, value in variables.items():
        text = text.replace("{" + key + "}", value)
    return text


def build_site(raw: dict[str, Any], folder: Path, files: list[Path]) -> Site:
    """Validate a merged site mapping and turn it into a :class:`Site`."""

    name = raw.get("name") or folder.name
    variables = {str(k): os.path.expandvars(os.path.expanduser(str(v))) for k, v in (raw.get("vars") or {}).items()}

    def path_of(value: Any, base: Path | None = None) -> Path:
        return expand_path(fill_vars(str(value), variables), base)
    if raw.get("scheduler", "slurm") != "slurm":
        raise SiteError(f"Site {name}: only Slurm is supported (scheduler: slurm).")

    pythons: dict[str, PythonEnv] = {}
    for key, value in (raw.get("pythons") or {}).items():
        if isinstance(value, dict):
            pythons[key] = PythonEnv(key, path_of(value["path"]), bool(value.get("pythonpath", True)))
        else:
            pythons[key] = PythonEnv(key, path_of(value))
    if not pythons:
        raise SiteError(f"Site {name} lists no Python environments (pythons:).")
    default_python = raw.get("default_python") or next(iter(pythons))

    envs = {
        key: Env(
            key,
            purge=bool(value.get("purge", False)),
            modules=[str(m) for m in _list(value.get("modules"))],
            source=[path_of(s, folder) for s in _list(value.get("source"))],
            export={str(k): str(v) for k, v in (value.get("export") or {}).items()},
            pre_run=str(value.get("pre_run") or ""),
        )
        for key, value in (raw.get("envs") or {}).items()
    }
    mpi = {str(k): str(v) for k, v in (raw.get("mpi") or {}).items()}
    codes = {}
    for key, value in (raw.get("codes") or {}).items():
        env = value.get("env")
        if env is not None and env not in envs:
            raise SiteError(f"Site {name}: code {key} uses env {env!r}, which is not under envs:.")
        launch = str(value.get("mpi", ""))
        codes[key] = Code(
            key,
            executable=os.path.expandvars(os.path.expanduser(fill_vars(str(value["executable"]), variables))),
            env=env,
            mpi=mpi.get(launch, launch),
            node_check=value.get("node_check"),
        )
        if not codes[key].mpi:
            raise SiteError(f"Site {name}: code {key} needs an mpi launch command (a key of mpi: or a template).")

    def check_code(owner: str, code: str | None) -> None:
        if code is not None and code not in codes:
            raise SiteError(f"Site {name}: {owner} uses code {code!r}, which is not under codes:.")

    gpus = {}
    for key, value in (raw.get("gpus") or {}).items():
        constraint = value.get("constraint", key)
        gpus[key] = GpuType(
            key,
            partition=str(value["partition"]),
            constraint=None if constraint in (None, "") else str(constraint),
            gres=value.get("gres"),
            typed_gres=bool(value.get("typed_gres", False)),
            match=str(value.get("match", re.escape(key))),
            code=value.get("code"),
            queue_partitions=[str(p) for p in _list(value.get("queue_partitions") or value["partition"])],
            features=[str(f) for f in _list(value.get("features") or constraint)],
            max_per_job=int(value.get("max_per_job", 8)),
            wait_prior_seconds=_wait_prior(value),
        )
        check_code(f"GPU type {key}", gpus[key].code)
    cpus = {}
    for key, value in (raw.get("cpus") or {}).items():
        cpus[key] = CpuType(
            key,
            partition=str(value["partition"]),
            constraint=value.get("constraint"),
            cores=int(value["cores"]),
            memory_mb=parse_memory_mb(value["memory"]),
            max_nodes=int(value.get("max_nodes", 1)),
            min_nodes=int(value.get("min_nodes", 1)),
            min_ranks=int(value.get("min_ranks", 1)),
            code=value.get("code"),
            queue_partitions=[str(p) for p in _list(value.get("queue_partitions") or value["partition"])],
            wait_prior_seconds=_wait_prior(value),
        )
        check_code(f"CPU node type {key}", cpus[key].code)
    default_cpu = raw.get("default_cpu") or (next(iter(cpus)) if len(cpus) == 1 else None)
    if default_cpu is not None and default_cpu not in cpus:
        raise SiteError(f"Site {name}: default_cpu {default_cpu!r} is not under cpus:.")

    if raw.get("scratch"):
        raw = {**raw, "scratch": str(path_of(raw["scratch"]))}
    job = dict(raw.get("job") or {})
    job["export"] = {str(k): str(v) for k, v in (job.get("export") or {}).items()}
    job["sbatch_extra"] = [str(a) for a in _list(job.get("sbatch_extra"))]
    return Site(
        name=name,
        description=str(raw.get("description", "")),
        folder=folder,
        files=files,
        pythons=pythons,
        default_python=default_python,
        job=job,
        envs=envs,
        codes=codes,
        mpi=mpi,
        partitions={str(k): dict(v or {}) for k, v in (raw.get("partitions") or {}).items()},
        gpus=gpus,
        cpus=cpus,
        default_cpu=default_cpu,
        defaults=dict(raw.get("defaults") or {}),
        ticker=dict(raw.get("ticker") or {"mode": "job"}),
        raw=raw,
    )


# --------------------------------------------------------------------------
# Loading and detection
# --------------------------------------------------------------------------


def user_config_dir() -> Path:
    return expand_path(os.environ.get("RELAXGEN_CONFIG_DIR", "~/.config/relaxgen"))


def available_sites() -> list[str]:
    return sorted(
        path.parent.name for path in SITES_DIR.glob("*/site.yaml") if path.parent.name not in TEMPLATE_SITES
    )


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as error:
        raise SiteError(f"{path} is not valid YAML: {error}") from error
    if not isinstance(data, dict):
        raise SiteError(f"{path} must contain a mapping.")
    return data


def load_site(name_or_path: str | os.PathLike[str] | None = None, *, user_overrides: bool = True) -> Site:
    """Load a site by name (``sites/<name>/site.yaml``) or path; detect it when omitted."""

    if name_or_path is None:
        name_or_path = detect_site()
    candidate = expand_path(name_or_path)
    if candidate.is_dir():
        candidate = candidate / "site.yaml"
    if not candidate.is_file():
        candidate = SITES_DIR / str(name_or_path) / "site.yaml"
    if not candidate.is_file():
        raise SiteError(f"No site {str(name_or_path)!r}; known sites: {', '.join(available_sites())}.")
    raw = _read_yaml(candidate)
    files = [candidate]
    name = raw.get("name") or candidate.parent.name
    override = user_config_dir() / "sites" / f"{name}.yaml"
    if user_overrides and override.is_file():
        raw = deep_merge(raw, _read_yaml(override))
        files.append(override)
    return build_site(raw, candidate.parent, files)


def slurm_cluster_name() -> str:
    try:
        output = subprocess.run(["scontrol", "show", "config"], capture_output=True, text=True,
                                check=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    return next((line.split("=", 1)[1].strip() for line in output.splitlines()
                 if line.split("=", 1)[0].strip() == "ClusterName"), "")


def site_matches(raw: dict[str, Any], cluster_name: str, hostname: str) -> bool:
    detect = raw.get("detect") or {}
    if cluster_name and cluster_name in [str(n) for n in _list(detect.get("slurm_cluster_names"))]:
        return True
    if any(re.search(str(p), hostname) for p in _list(detect.get("hostname_patterns"))):
        return True
    return any(expand_path(p).exists() for p in _list(detect.get("paths")))


def detect_site() -> str:
    """The site named by ``$RELAXGEN_SITE``, else the first whose ``detect`` rules match."""

    if os.environ.get("RELAXGEN_SITE"):
        return os.environ["RELAXGEN_SITE"]
    cluster_name, hostname = slurm_cluster_name(), socket.getfqdn()
    names = available_sites()
    # Slurm ClusterName is the most specific signal, so it wins over host names and paths.
    for name in names:
        detect = _read_yaml(SITES_DIR / name / "site.yaml").get("detect") or {}
        if cluster_name and cluster_name in [str(n) for n in _list(detect.get("slurm_cluster_names"))]:
            return name
    for name in names:
        if site_matches(_read_yaml(SITES_DIR / name / "site.yaml"), "", hostname):
            return name
    raise SiteError(
        f"No site matches this cluster (Slurm ClusterName {cluster_name!r}, host {hostname}). "
        f"Pass --site NAME, set RELAXGEN_SITE, or add sites/<name>/site.yaml (see sites/README.md)."
    )
