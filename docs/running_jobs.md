# Running jobs: old launchers and their replacements

Until December 2026 each job type had its own Slurm launcher in `slurm/`, with
the cluster's partitions, modules and QE build paths written into it, and
`relaxgen/dispatch/clusters.py` listed each cluster's backends. These have
been replaced by site files (`sites/<cluster>/site.yaml`), workload files
(`workloads/*.yaml`), and two commands: `qe_dispatch init` for campaigns and
`python -m relaxgen.hpc submit` for single jobs. `sites/README.md` describes
them. This page maps each old launcher to its replacement, for reading
`docs/BI2TE3_2VTE_PILOT.md` and older notes.

The old launchers are still in git history: `git show 802c482:slurm/<name>`.

| Old | New |
|---|---|
| `clusters.py` backend lists, `--cluster rivanna\|cs` | `defaults.campaigns` in the site file; `--site`, `--gpus`, `--cpus` |
| `slurm/run_dft_relax_slurm_uva.sh` (A100/B200) | controller backend `gpu-a100`, `gpu-b200`; or `submit --workload relax --manifest M --gpus a100` |
| `slurm/run_dft_relax_cpu_slurm_uva.sh` | backend `cpu-parallel-42x2`; or `submit --workload relax --manifest M --cpus afton:42` |
| `slurm/run_dft_relax_slurm_cs.sh` | the same commands on the CS cluster (site `cs`, GPU types `h100`, `a100_80gb`) |
| `slurm/run_dispatch_ticker_cs.sh` | `python -m relaxgen.hpc ticker --dispatch-dir D` (the CS site uses ticker jobs) |
| `slurm/run_umlip_dft_handoff_scf_slurm_uva.sh`, `run_qe_scf_cpu_slurm_uva.sh` | `qe_dispatch init --workload scf`; or `submit --workload scf --manifest M --gpus b200` |
| `slurm/submit_umlip_dft_handoff_threshold.sh` | `umlip_dft_handoff_threshold prepare`, then `qe_dispatch init --workload scf` |
| `slurm/run_qe_umlip_campaign_slurm_uva.sh`, `submit_qe_umlip_campaign.sh` | `submit --workload qe_umlip_campaign --manifest M --gpus a100` |
| `slurm/run_qe_matched_diagnostic_slurm_uva.sh`, `submit_qe_matched_diagnostic.sh` | `submit --workload qe_matched_diagnostic --manifest M --gpus b200 --array 0-3`, once per GPU type the tasks were planned for |
| `slurm/qe_gpu_runtime_uva.sh` | `sites/rivanna/qe_gpu_env.sh`, sourced by the `qe-gpu` environment |
| uMLIP launchers (below) | `submit --gpus ... --python ... -- COMMAND` |
| `slurm/run_pristine_qe_relax_slurm_uva.sh` | prepare the input, then `submit --gpus a100 --qe -- ...` (below) |

## uMLIP jobs

The uMLIP launchers only chose a GPU, an environment and a command, so they
are now command jobs. EqV3 and MACE use `fairchemv1`. UMA uses `fairchemv2`,
which the site runs without the repository on `PYTHONPATH`.

```bash
H="python -m relaxgen.hpc submit"

# reconstruction candidates, EqV3 (was run_reconstruction_umlip_relax_slurm_uva.sh)
$H --gpus a100,a40,a6000 --python fairchemv1 --time 8h --array 0-99%20 --job-name eqv3_relax -- \
  {python} -u -m relaxgen.prerelax.relax_reconstruction_candidates_eqv3 relax \
  --input-dir IN --output-dir OUT --task-index {array} --checkpoint CKPT --config-yml CFG \
  --device cuda --fmax 0.001 --max-steps 600 --maxstep 0.10 --warning-min-distance 1.8 --hard-min-distance 1.2

# ensemble Stage A on MIG slices (was run_umlip_ensemble_relax_slurm_uva.sh)
$H --gpus mig --python fairchemv1 --time 12h --mem 30G --cpus-per-task 2 --array 0-79%16 -- \
  {python} -u -m relaxgen.prerelax.<module> ... --task-index {array}
```

`--gpus a100,a40,a6000` lets one job run on whichever of those types is free
first. `python -m relaxgen.hpc show` lists the GPU types.

## A single QE run

`--qe` adds `{qe}` (the QE build for the job's GPU type or CPU node type) and
`{mpirun}` (its MPI launch), and loads the build's modules:

```bash
# pristine relaxation (was run_pristine_qe_relax_slurm_uva.sh)
W=WORK_DIR
python relaxgen/structures/bi2te3_defect_generation.py prepare-qe --inferred PRISTINE.extxyz \
  --output-dir $W --pseudo-dir pseudos --qe-outdir $W/state
python -m relaxgen.hpc submit --gpus a100 --qe --time 12h --log-dir $W/slurm -- \
  bash -c "cd $W && {mpirun} {qe} -nk 1 -nd 1 -in pristine_relax.pwi > pristine_relax.pwo && grep -q 'JOB DONE' pristine_relax.pwo"
python relaxgen/structures/bi2te3_defect_generation.py validate-qe --inferred PRISTINE.extxyz \
  --qe-output $W/pristine_relax.pwo --output-dir $W/validated
```

## Monitoring and stopping

These have not changed:

```bash
python -m relaxgen.dispatch.qe_dispatch status --dispatch-dir D
touch D/STOP; scancel -u "$USER" -n qd_<campaign>     # stop; rm D/STOP and tick to resume
touch D/STOP_TICKER                                   # stop a ticker job
```
