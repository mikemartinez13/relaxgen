"""Workload files: what a kind of task needs, independent of any cluster.

A workload (``workloads/<name>.yaml``) names the runner that executes one task
and records the facts that depend on the material and the calculation rather
than on the cluster: host memory per GPU and per MPI rank, the irreducible
k-point count that bounds k-point pools, and step or run-time priors the
controller uses until it has measured this campaign's own steps.

This keeps nf-core's split: the workload says what a task needs, the site file
says how a cluster provides it.  A campaign file can override any workload
value (``workload: {base: relax, cpu: {mem_per_rank: 8G}}``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from relaxgen.hpc.site import REPO_ROOT, SiteError, deep_merge, expand_path, parse_memory_mb

WORKLOADS_DIR = REPO_ROOT / "workloads"
RUNNER_STYLES = ("relax", "scf")


@dataclass
class Workload:
    name: str
    raw: dict[str, Any]

    @property
    def runner_style(self) -> str:
        return self.raw["runner"]["style"]

    @property
    def runner_module(self) -> str:
        return self.raw["runner"]["module"]

    @property
    def dispatch(self) -> dict[str, Any]:
        return dict(self.raw.get("dispatch") or {})

    @property
    def needs_qe(self) -> bool:
        return bool(self.raw.get("needs_qe", True))

    def _gpu(self, key: str, default: Any = None) -> Any:
        return (self.raw.get("gpu") or {}).get(key, default)

    def _cpu(self, key: str, default: Any = None) -> Any:
        return (self.raw.get("cpu") or {}).get(key, default)

    # Resources ------------------------------------------------------------

    @property
    def cpus_per_gpu(self) -> int:
        return int(self._gpu("cpus_per_gpu", 4))

    @property
    def mem_per_gpu_mb(self) -> int:
        return parse_memory_mb(self._gpu("mem_per_gpu", "60G"))

    @property
    def mem_per_rank_mb(self) -> int:
        return parse_memory_mb(self._cpu("mem_per_rank", "4G"))

    def choose_npool(self, ranks: int, requested: int | None = None) -> int:
        """k-point pools for a CPU job: as requested, else the most pools that keep
        ``min_ranks_per_pool`` ranks each, divide the rank count and do not exceed
        the irreducible k-points."""

        kpoints = self._cpu("irreducible_kpoints")
        if requested is not None:
            if ranks % requested:
                raise SiteError(f"{requested} k-point pools do not divide {ranks} ranks.")
            if kpoints and requested > int(kpoints):
                raise SiteError(f"{requested} k-point pools exceed the {kpoints} irreducible k-points.")
            return requested
        min_per_pool = int(self._cpu("min_ranks_per_pool", 1))
        limit = min(ranks // max(min_per_pool, 1), int(kpoints) if kpoints else ranks)
        return max((d for d in range(1, max(limit, 1) + 1) if ranks % d == 0), default=1)

    # Priors ---------------------------------------------------------------

    @staticmethod
    def _by_type(value: Any, gpu_type: str) -> float | None:
        if isinstance(value, dict):
            chosen = value.get(gpu_type, value.get("default"))
            return None if chosen is None else float(chosen)
        return None if value is None else float(value)

    def gpu_step_prior(self, gpu_type: str, gpus: int) -> float | None:
        one = self._by_type(self._gpu("step_prior_seconds"), gpu_type)
        if one is None:
            return None
        return one / gpus ** float(self._gpu("multi_gpu_exponent", 0.8))

    def cpu_step_prior(self, ranks: int) -> float | None:
        prior = self._cpu("step_prior_seconds")
        if prior is None:
            return None
        measured_at = self._cpu("step_prior_ranks")
        return float(prior) * (float(measured_at) / ranks if measured_at else 1.0)

    def runtime_prior(self, kind: str, gpu_type: str | None, segment_seconds: int) -> float | None:
        value = self._gpu("runtime_prior_seconds", "segment") if kind == "gpu" else self._cpu(
            "runtime_prior_seconds", "segment")
        if value == "segment":
            return float(segment_seconds)
        return self._by_type(value, gpu_type or "")


def load_workload(name_or_spec: str | os.PathLike[str] | dict[str, Any]) -> Workload:
    """Load ``workloads/<name>.yaml``, a path, or a mapping ``{base: NAME, ...overrides}``."""

    overrides: dict[str, Any] = {}
    if isinstance(name_or_spec, dict):
        overrides = {k: v for k, v in name_or_spec.items() if k != "base"}
        if "base" not in name_or_spec:
            raise SiteError("A workload override needs base: <workload name or file>.")
        name_or_spec = name_or_spec["base"]
    path = expand_path(name_or_spec)
    if not path.is_file():
        path = WORKLOADS_DIR / f"{name_or_spec}.yaml"
    if not path.is_file():
        known = ", ".join(sorted(p.stem for p in WORKLOADS_DIR.glob("*.yaml")))
        raise SiteError(f"No workload {str(name_or_spec)!r}; known workloads: {known}.")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw = deep_merge(raw, overrides)
    raw.setdefault("name", Path(path).stem)
    runner = raw.get("runner") or {}
    if runner.get("style") not in RUNNER_STYLES or not runner.get("module"):
        raise SiteError(f"Workload {raw['name']}: runner needs style ({'/'.join(RUNNER_STYLES)}) and module.")
    return Workload(raw["name"], raw)
