# Runtime environment for the qe-7.5-{h100,a100} GPU builds on the UVA CS
# cluster.  Sourced after `module load nvhpc/26.1-CUDA-13.1.0` (site.yaml, env
# qe-gpu).
#
# The builds use NVHPC 26.1 and the HPC-X MPI it ships.  HPC-X has no Slurm
# PMI-2 support, so srun cannot start it here: the code's mpi template uses
# HPC-X's own mpirun.
HPCX_INIT=${EBROOTNVHPC}/Linux_x86_64/26.1/comm_libs/13.1/hpcx/hpcx-2.25.1/hpcx-init.sh
if [[ ! -r "${HPCX_INIT}" ]]; then
  echo "[ERROR] HPC-X is missing: ${HPCX_INIT}" >&2
  exit 2
fi
source "${HPCX_INIT}"
hpcx_load
export UCX_WARN_UNUSED_ENV_VARS=n
