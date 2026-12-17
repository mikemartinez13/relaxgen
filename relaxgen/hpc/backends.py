"""Turn resource requests into controller backends and the job specs their jobs run.

One :class:`~relaxgen.hpc.spec.GpuRequest` or :class:`~relaxgen.hpc.spec.CpuRequest`
becomes one backend: the ``sbatch`` arguments that request it, the queue
partitions whose waits estimate it, its priors, and a *job spec* that
:mod:`relaxgen.hpc.run` reads inside the job to start the right QE build the
right way.  Every request is checked against the site here, so a GPU without a
QE build, more ranks than a node has, or a time above the partition limit fails
before anything is submitted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from relaxgen.hpc.site import (
    CpuType, GpuType, Site, SiteError, format_duration, format_memory,
)
from relaxgen.hpc.spec import CpuRequest, GpuRequest
from relaxgen.hpc.workload import Workload

# Job names of dispatch campaigns.  A campaign does not yield to these: campaigns
# share GPUs through their max_jobs caps, and two campaigns yielding to each other
# would take turns holding their jobs.
DISPATCH_JOB_PREFIXES = ["qd_"]


@dataclass
class JobOptions:
    """Choices that apply to every backend of a campaign or submission."""

    gpu_time: int | None = None
    cpu_time: int | None = None
    account: str | None = None
    mail_user: str | None = None
    sbatch_extra: list[str] = field(default_factory=list)
    gpu_max_jobs: int = 10
    cpu_max_jobs: int = 5


def _time_args(site: Site, partition: str, seconds: int, what: str) -> list[str]:
    limit = site.max_time_seconds(partition)
    if limit is not None and seconds > limit:
        raise SiteError(f"{what}: {format_duration(seconds)} exceeds partition {partition}'s limit "
                        f"of {format_duration(limit)} on {site.name}.")
    return [f"--time={format_duration(seconds)}"]


def common_args(site: Site, options: JobOptions) -> list[str]:
    args = []
    account = options.account or site.job.get("account")
    if account:
        args.append(f"--account={account}")
    mail_user = options.mail_user or site.job.get("mail_user")
    if mail_user:
        args += [f"--mail-user={mail_user}", f"--mail-type={site.job.get('mail_type', 'FAIL')}"]
    return args + list(site.job.get("sbatch_extra", [])) + list(options.sbatch_extra)


def gpu_request_args(site: Site, gpu: GpuType, gpus: int, *, cpus_per_gpu: int, mem_per_gpu_mb: int,
                     seconds: int, options: JobOptions, constraint: str | None = None) -> list[str]:
    if gpus > gpu.max_per_job:
        raise SiteError(f"{gpu.name}x{gpus}: nodes of this type have at most {gpu.max_per_job} GPUs.")
    gres = f"gpu:{gpu.gres}:{gpus}" if gpu.typed_gres and gpu.gres else f"gpu:{gpus}"
    constraint = constraint if constraint is not None else gpu.constraint
    return [
        f"--partition={gpu.partition}", "--nodes=1", f"--ntasks={gpus}", f"--cpus-per-task={cpus_per_gpu}",
        f"--gres={gres}", *([f"--constraint={constraint}"] if constraint else []),
        f"--mem={format_memory(mem_per_gpu_mb * gpus)}",
        *_time_args(site, gpu.partition, seconds, f"GPU type {gpu.name}"),
        *common_args(site, options),
    ]


def cpu_request_args(site: Site, cpu: CpuType, request: CpuRequest, *, mem_per_rank_mb: int,
                     seconds: int, options: JobOptions) -> list[str]:
    if request.ranks_per_node > cpu.cores:
        raise SiteError(f"{cpu.name}:{request.ranks_per_node}x{request.nodes}: nodes of type {cpu.name} "
                        f"have {cpu.cores} cores.")
    if request.nodes > cpu.max_nodes:
        raise SiteError(f"{cpu.name}:{request.ranks_per_node}x{request.nodes}: node type {cpu.name} allows "
                        f"at most {cpu.max_nodes} node(s) per job.")
    if request.ranks < cpu.min_ranks:
        raise SiteError(f"{cpu.name}:{request.ranks_per_node}x{request.nodes}: node type {cpu.name} needs "
                        f"at least {cpu.min_ranks} ranks per job (Slurm QOS).")
    if request.nodes < cpu.min_nodes:
        raise SiteError(f"{cpu.name}:{request.ranks_per_node}x{request.nodes}: node type {cpu.name} needs "
                        f"at least {cpu.min_nodes} nodes per job.")
    if request.ranks_per_node * mem_per_rank_mb > cpu.memory_mb:
        raise SiteError(
            f"{cpu.name}:{request.ranks_per_node}x{request.nodes}: {request.ranks_per_node} ranks x "
            f"{format_memory(mem_per_rank_mb)} exceeds the {format_memory(cpu.memory_mb)} of one {cpu.name} node; "
            f"use at most {cpu.memory_mb // mem_per_rank_mb} ranks per node."
        )
    return [
        f"--partition={cpu.partition}", f"--nodes={request.nodes}", f"--ntasks={request.ranks}",
        f"--ntasks-per-node={request.ranks_per_node}", "--cpus-per-task=1",
        f"--mem-per-cpu={format_memory(mem_per_rank_mb)}",
        *([f"--constraint={cpu.constraint}"] if cpu.constraint else []),
        *_time_args(site, cpu.partition, seconds, f"CPU node type {cpu.name}"),
        *common_args(site, options),
    ]


def qe_spec(site: Site, code_name: str | None, owner: str) -> dict[str, Any]:
    if code_name is None:
        raise SiteError(f"{owner} has no QE build on site {site.name}: give it a code: under codes:.")
    code = site.code(code_name)
    return {"code": code.name, "executable": code.executable, "mpi": code.mpi, "node_check": code.node_check,
            "env": code.env}


def yield_rule(gpu: GpuType) -> dict[str, Any]:
    """Hold this backend's queued jobs while one of the user's other jobs waits for these GPUs."""

    return {
        "partitions": list(gpu.queue_partitions),
        "features": list(gpu.features),
        "gres_types": [gpu.gres] if gpu.gres else [],
        "peer_prefixes": list(DISPATCH_JOB_PREFIXES),
    }


def gpu_backend(site: Site, workload: Workload, request: GpuRequest, options: JobOptions,
                *, yield_to_my_gpu_jobs: bool) -> dict[str, Any]:
    gpu = site.gpu(request.type)
    seconds = options.gpu_time or site.default_time("gpu")
    args = gpu_request_args(site, gpu, request.gpus, cpus_per_gpu=workload.cpus_per_gpu,
                            mem_per_gpu_mb=workload.mem_per_gpu_mb, seconds=seconds, options=options)
    spec = {
        "kind": "gpu", "device": gpu.name, "gpus": request.gpus, "gpu_match": gpu.match,
        "ranks": request.gpus, "nodes": 1, "npool": None,
        "qe": qe_spec(site, gpu.code, f"GPU type {gpu.name}") if workload.needs_qe else None,
    }
    backend = {
        "name": request.backend_name, "kind": "gpu", "device": gpu.name, "gpus": request.gpus,
        "sbatch_args": args, "env": {}, "max_jobs": request.max_jobs if request.max_jobs is not None
        else options.gpu_max_jobs, "cores": 0, "wait_partitions": list(gpu.queue_partitions),
        "runtime_prior_seconds": workload.runtime_prior("gpu", gpu.name, seconds),
        "segment_seconds": seconds, "step_prior_seconds": workload.gpu_step_prior(gpu.name, request.gpus),
        "wait_prior_seconds": gpu.wait_prior_seconds or site.default_wait("gpu"), "check": None,
    }
    if yield_to_my_gpu_jobs:
        backend["yield_to"] = yield_rule(gpu)
    return {"backend": backend, "spec": spec}


def cpu_backend(site: Site, workload: Workload, request: CpuRequest, options: JobOptions) -> dict[str, Any]:
    cpu = site.cpu(request.node_type)
    seconds = options.cpu_time or site.default_time("cpu")
    args = cpu_request_args(site, cpu, request, mem_per_rank_mb=workload.mem_per_rank_mb,
                            seconds=seconds, options=options)
    npool = workload.choose_npool(request.ranks, request.npool)
    spec = {
        "kind": "cpu", "device": "cpu", "gpus": 0, "gpu_match": None,
        "ranks": request.ranks, "nodes": request.nodes, "npool": npool,
        "qe": qe_spec(site, cpu.code, f"CPU node type {cpu.name}") if workload.needs_qe else None,
    }
    backend = {
        "name": request.backend_name(cpu.name), "kind": "cpu", "device": "cpu", "npool": npool,
        "sbatch_args": args, "env": {}, "max_jobs": request.max_jobs if request.max_jobs is not None
        else options.cpu_max_jobs, "cores": request.ranks, "wait_partitions": list(cpu.queue_partitions),
        "runtime_prior_seconds": workload.runtime_prior("cpu", None, seconds),
        "segment_seconds": seconds, "step_prior_seconds": workload.cpu_step_prior(request.ranks),
        "wait_prior_seconds": cpu.wait_prior_seconds or site.default_wait("cpu"), "check": None,
    }
    return {"backend": backend, "spec": spec}
