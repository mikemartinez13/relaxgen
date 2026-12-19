# Runtime environment for the qe-7.5 A100 build on NCSA Delta.  Sourced by
# every job that runs it (site.yaml, env qe-gpu).
#
# The build was compiled through the Cray compiler wrappers with PrgEnv-nvidia
# (NVHPC 26.5), cray-mpich 9.1 with its CUDA GTL, cray-fftw and
# craype-accel-nvidia80.  `module purge` would also drop the Cray base modules,
# so this resets to the login defaults and swaps in the same stack.

type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh 2>/dev/null || source /etc/profile.d/modules.sh
module reset >/dev/null 2>&1
module load PrgEnv-nvidia cray-fftw cudatoolkit/26.5_13.2 craype-accel-nvidia80 || {
  echo "[ERROR] Could not load the Cray NVHPC stack the QE A100 build needs." >&2
  exit 2
}
# pw.x links libmpi_gtl_cuda; cray-mpich needs this to accept device buffers.
export MPICH_GPU_SUPPORT_ENABLED=1
# srun refuses to start when more than one of SLURM_MEM_PER_{CPU,GPU,NODE} is
# set (inherited from the submitting shell).  GPU jobs ask for memory per node.
if [[ -n "${SLURM_MEM_PER_NODE:-}" ]]; then
  unset SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU
fi
