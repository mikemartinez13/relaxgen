#!/bin/bash
# Resume-discontinuity test for relaxgen/dft/dft_relaxation_campaign.py.
# Run from anywhere: bash experiments/resume_test/submit_resume_test.sh
#
# Four VBi_001 starts, production electronic settings at the Gamma point. The
# manifests predate the recompute_on_resume option, so every resume recomputes
# the stored geometry: that recomputation is the discontinuity measurement.
#
#   continuous_a / continuous_b  one uninterrupted A100 job each (A vs B = run-to-run noise
#                                on identical hardware)
#   gpu_resumes                  12 chained 20-min A100 segments (resume on the same hardware)
#   mixed_resumes                12 chained segments cycling A100 -> B200 -> CPU -> A100 -> CPU -> B200,
#                                twice: every directed hand-off between the three backends
# Array element i of each segment waits for element i of the previous one
# (aftercorr), so every structure advances independently.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
T=${T:-/sfs/weka/scratch/gqs7zr/ai4mat/results/bi2te3_2vte_pilot/13_dft_relax_resume_test}
PYTHON=${PYTHON:-python}
SEGMENTS=12
ROTATION=(a100 b200 cpu a100 cpu b200)
RECORD=${T}/submitted_jobs.tsv
[[ -s "${RECORD}" ]] || printf 'submitted_at\tarm\tsegment\tbackend\tjob_id\n' >"${RECORD}"

submit() {  # arm segment backend dependency
  local arm=$1 segment=$2 backend=$3 dependency=$4
  local args=(--workload relax --manifest "${T}/${arm}/relax_manifest.json" --array=0-3
              --job-name="resume_${arm}" --log-dir="${T}/${arm}/slurm")
  [[ -n "${dependency}" ]] && args+=(--sbatch="--dependency=aftercorr:${dependency}")
  case "${backend}" in
    a100|b200) args+=(--gpus "${backend}" --time=00:20:00) ;;
    a100-long) args+=(--gpus a100 --time=06:00:00) ;;
    cpu) args+=(--cpus afton:42/1 --time=00:30:00) ;;   # 42 ranks, one k-point pool
  esac
  local job
  job=$("${PYTHON}" -m relaxgen.hpc submit "${args[@]}" | sed -n 's/^job_id=//p')
  printf '%s\t%s\t%s\t%s\t%s\n' "$(date --iso-8601=seconds)" "${arm}" "${segment}" "${backend}" "${job}" >>"${RECORD}"
  echo "${job}"
}

for arm in continuous_a continuous_b; do
  submit "${arm}" 1 a100-long "" >/dev/null
done

previous=""
for segment in $(seq 1 "${SEGMENTS}"); do
  previous=$(submit gpu_resumes "${segment}" a100 "${previous}")
done

previous=""
for segment in $(seq 1 "${SEGMENTS}"); do
  backend=${ROTATION[$(( (segment - 1) % ${#ROTATION[@]} ))]}
  previous=$(submit mixed_resumes "${segment}" "${backend}" "${previous}")
done
column -t -s $'\t' "${RECORD}"
