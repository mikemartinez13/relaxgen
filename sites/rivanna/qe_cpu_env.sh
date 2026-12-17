# MPI setup for the cluster's CPU QE 7.5 build (Intel MPI) on Rivanna/Afton.
# Sourced after the intel-compilers, impi and quantumespresso modules are
# loaded (site.yaml, env qe-cpu).
#
# Intel MPI's Slurm bootstrap launches its per-node proxies with srun, which
# aborts when the batch environment carries more than one of
# SLURM_MEM_PER_{CPU,GPU,NODE}.  Single-node jobs fork their ranks directly;
# multi-node jobs (e.g. 2 x 42 ranks on the parallel partition) keep the Slurm
# bootstrap with only the per-CPU memory specification exported.
if (( ${SLURM_JOB_NUM_NODES:-1} > 1 )); then
  export I_MPI_HYDRA_BOOTSTRAP=slurm
  if [[ -n "${SLURM_MEM_PER_CPU:-}" ]]; then
    unset SLURM_MEM_PER_NODE SLURM_MEM_PER_GPU
  fi
else
  export I_MPI_HYDRA_BOOTSTRAP=fork
fi
