"""Short resource strings for the hardware a campaign or job may use.

GPUs, one entry per GPU type::

    a100_80gb            one A100 80GB per job
    b200x2               two B200s per job (also b200:2)
    a100=10              at most 10 queued or running jobs of this kind
    "h100,a100_80gb=8"   several entries, separated by commas, '|' or spaces

CPUs, one entry per node shape::

    parallel:42x2        42 MPI ranks per node on 2 nodes of node type "parallel"
    42x2                 the same on the site's default CPU node type
    afton:40             40 ranks on one node
    parallel:42x2/14     ... with 14 k-point pools (default: chosen by the workload)
    parallel:42x2=5      at most 5 jobs of this shape

``42cx2n`` and ``42coresx2nodes`` are read like ``42x2``.  ``none`` or an empty
string means no entries.  Names are checked against the site file later
(:mod:`relaxgen.hpc.campaign`), so this module only reads the syntax.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from relaxgen.hpc.site import SiteError

_SEPARATORS = re.compile(r"[,\s|;]+")
_CPU_ENTRY = re.compile(
    r"(?:(?P<type>[A-Za-z][\w.-]*):)?"
    r"(?P<ranks>\d+)(?:c|cores?)?"
    r"(?:x(?P<nodes>\d+)(?:n|nodes?)?)?"
    r"(?:/(?P<npool>\d+))?"
    r"(?:=(?P<max>\d+))?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GpuRequest:
    type: str
    gpus: int = 1
    max_jobs: int | None = None

    @property
    def backend_name(self) -> str:
        return f"gpu-{self.type}" + (f"-x{self.gpus}" if self.gpus > 1 else "")


@dataclass(frozen=True)
class CpuRequest:
    node_type: str | None
    ranks_per_node: int
    nodes: int = 1
    npool: int | None = None
    max_jobs: int | None = None

    @property
    def ranks(self) -> int:
        return self.ranks_per_node * self.nodes

    def backend_name(self, node_type: str) -> str:
        return f"cpu-{node_type}-{self.ranks_per_node}x{self.nodes}"


def _entries(text: str | None) -> list[str]:
    if text is None:
        return []
    text = text.strip()
    if text.lower() in ("", "none", "off", "0"):
        return []
    return [entry for entry in _SEPARATORS.split(text) if entry]


def parse_gpu_spec(text: str | None, known_types: list[str] | None = None) -> list[GpuRequest]:
    """Parse ``--gpus``; ``known_types`` lets names that end in x<digits> parse as names."""

    known = {name.lower(): name for name in known_types or []}
    requests = []
    for entry in _entries(text):
        base, _, max_text = entry.partition("=")
        if max_text and not max_text.isdigit():
            raise SiteError(f"GPU entry {entry!r}: the job cap after '=' must be a whole number.")
        if base.lower() in known:
            name, count = known[base.lower()], 1
        else:
            match = re.fullmatch(r"(.+?)(?:[x:*](\d+))?", base)
            name, count = match.group(1), int(match.group(2) or 1)
            name = known.get(name.lower(), name)
        if not re.fullmatch(r"[A-Za-z][\w.-]*", name):
            raise SiteError(f"GPU entry {entry!r}: {name!r} is not a GPU type name.")
        if count < 1:
            raise SiteError(f"GPU entry {entry!r}: GPUs per job must be at least 1.")
        requests.append(GpuRequest(name, count, int(max_text) if max_text else None))
    names = [r.backend_name for r in requests]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise SiteError(f"GPU entries repeat {', '.join(duplicates)}.")
    return requests


def parse_cpu_spec(text: str | None) -> list[CpuRequest]:
    requests = []
    for entry in _entries(text):
        match = _CPU_ENTRY.fullmatch(entry)
        if not match:
            raise SiteError(
                f"CPU entry {entry!r} is not [NODETYPE:]RANKSxNODES[/NPOOL][=MAXJOBS], e.g. parallel:42x2=5."
            )
        request = CpuRequest(
            node_type=match.group("type"),
            ranks_per_node=int(match.group("ranks")),
            nodes=int(match.group("nodes") or 1),
            npool=int(match.group("npool")) if match.group("npool") else None,
            max_jobs=int(match.group("max")) if match.group("max") else None,
        )
        if request.ranks_per_node < 1 or request.nodes < 1:
            raise SiteError(f"CPU entry {entry!r}: ranks and nodes must be at least 1.")
        requests.append(request)
    return requests
