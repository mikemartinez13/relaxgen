# relaxgen

Generates DFT relaxation trajectories for Bi2Te3 point defects. The pipeline:

1. enumerate defects and build ShakeNBreak reconstruction candidates,
2. pre-relax each start with a uMLIP (EquiformerV3, MACE-ft or UMA),
3. hand off to Quantum ESPRESSO and relax to a DFT force target.

The trajectories are training data for the flow-matching relaxer in
`ConstrDiff_Material`. This code was split out of `ConstrDiff_Material/datagen/`
at commit `68e4e5e`.

## Layout

| Path | Contents |
|---|---|
| `relaxgen/structures/` | defect enumeration, ShakeNBreak candidates |
| `relaxgen/prerelax/` | EqV3 / MACE-ft / UMA relaxers, uMLIP-to-DFT handoff thresholds |
| `relaxgen/dft/` | resumable QE relaxation runner, QE diagnostics |
| `relaxgen/dispatch/` | `qe_dispatch` controller (GPU/CPU backends, ticks), queue-wait survey, batch preparation, `batches` (one batch folder per cluster) |
| `relaxgen/hpc/` | cluster layer: reads site and workload files, writes job scripts, `submit`, ticker, in-job runner |
| `relaxgen/analysis/` | endpoint diversity (symmetry-aware RMSD), figures, SCFs per relaxation, cost analysis |
| `eqv3_fairchem/` | fairchem v1 fork with the EquiformerV3 model, needed to load the EqV3 checkpoint |
| `relaxgen/common/` | QE/MACE calculator helpers copied from ConstrDiff_Material |
| `experiments/` | one-off studies: VBi_001 diversity and its basins, Stage A metrics, Stage B and its symmetry check, resume test, SCF-stall check, BFGS step proxy |
| `sites/` | one folder per cluster: partitions, GPU and CPU types, modules, QE builds (see `sites/README.md`) |
| `workloads/` | what each job type runs and needs: runner, memory, k-points, step-time priors |
| `pseudos/` | QE pseudopotentials (Bi, Te pbesol rrkjus) |
| `docs/BI2TE3_2VTE_PILOT.md` | campaign notes and results |
| `docs/running_jobs.md` | the old `slurm/` launchers and the commands that replaced them |
| `docs/cost_analysis/` | estimated SCF times, queue waits, SU and days on Rivanna and the CS cluster |
| `benchmarks/qe_timing/` | QE timing test for other clusters, with Rivanna reference results |

## Running

Run modules from the repository root with `-m`. Cluster settings come from
`sites/<cluster>/site.yaml`, which is picked by the Slurm `ClusterName`
(`--site` overrides it). `sites/README.md` explains the site files and how to
add a cluster.

```bash
python -m relaxgen.hpc show                     # this cluster's GPU types, CPU node types, defaults
python -m relaxgen.dispatch.qe_dispatch init --dispatch-dir D --manifest RELAX_MANIFEST.json \
  --job-name qd_<campaign> [--gpus "a100=10,b200=10"] [--cpus "parallel:42x2=5"]
python -m relaxgen.hpc ticker --dispatch-dir D  # scrontab lines (Rivanna) or a ticker job (CS)
python -m relaxgen.hpc submit --workload relax --manifest RELAX_MANIFEST.json --cpus afton:42 --array 0
```

`--gpus` lists GPU types with an optional GPU count per job (`b200x2`) and a
cap on queued jobs (`=10`). `--cpus` lists `node type:ranks per node x nodes`
entries, such as `parallel:42x2` (two 42-rank nodes) or `afton:40` (one node).
Each entry is one backend, and the controller sends each relaxation to the
backend where it should finish first. Without `--gpus` or `--cpus`, the
site's defaults are used.

Relaxations are kept in one batch folder per cluster, each with its own
manifest: `trajectories/<cluster>_eqv3_handoff/` (`rivanna`, `cs`, `delta`,
`perlmutter`). Every relaxation is in exactly one batch folder, so a cluster only
runs its own folder and two clusters never run the same relaxation.
`python -m relaxgen.dispatch.batches move` moves relaxations between batch
folders (the task folder moves with its trajectory and optimizer state; the old
manifest entry is marked `moved_to`), and `batches index` writes
`trajectories/index.json`, which lists every relaxation's batch folder and state.
Manifests a batch has replaced are kept as `history/*/relax_manifest.archived.json`.
After copying a batch folder to another cluster, run
`python -m relaxgen.dft.relocate_manifest --manifest <folder>/relax_manifest.json`
so its paths point at the new location.

To stop a campaign, create `STOP` first and then cancel its jobs. Every worker
that exits also runs a tick, so jobs cancelled without `STOP` can be resubmitted.
`STOP` blocks new submissions but does not cancel anything:

```bash
touch DISPATCH_DIR/STOP
scancel -u "$USER" -n qd_<campaign>
rm DISPATCH_DIR/STOP                                 # to resume, then run one tick
touch DISPATCH_DIR/STOP_TICKER                       # stops a ticker job
```

Rivanna runs ticks from `scrontab`. The CS cluster has no `scrontab`, so
`ticker` starts a job there that ticks every 10 minutes and queues its own
successor until the campaign is done. The CS cluster has relaxation backends
only, on H100 and A100 80GB GPUs.
NCSA Delta has no `scrontab` either and also runs its ticker as a job. It charges
GPU and CPU partitions to separate accounts (`<project>-delta-gpu`,
`<project>-delta-cpu`), so set `job.account` and `ticker.account` in
`~/.config/relaxgen/sites/delta.yaml`. Its relaxation backends are A100 40GB
(`gpuA100x4`; `gpuA100x8` has the same card at 1.5x the cost). Delta has no A100 80GB.

Relaxations give way to your other GPU jobs. While one of them waits for a
GPU type the campaign uses (or names no GPU type), each tick holds the
campaign's queued relaxations on that type, and releases them once none is
waiting. Running relaxations keep their GPUs, and the relaxations' priority
against other users is unchanged. Campaigns do not yield to another dispatch
campaign (job names starting with `qd_`); they share GPUs through their
`max_jobs` caps.

Conda environments (files in `conda_envs/`):

- `snb`: the controller, QE runners (QE itself comes from the cluster), ShakeNBreak, analysis.
- `fairchemv1`: EqV3 and MACE-ft.
- `fairchemv2`: UMA, run without `PYTHONPATH`.

```bash
conda env create -f conda_envs/snb.yml
conda env create -f conda_envs/fairchemv2.yml
conda env create -f conda_envs/fairchemv1.yml
conda activate fairchemv1
pip install --no-deps mace-torch==0.3.15 -e eqv3_fairchem
```

The pinned versions are what each env loaded on UVA, including packages it
picked up from `~/.local`. mace-torch is installed separately because it pins
`e3nn==0.4.4` while EqV3 needs e3nn 0.6.0. On UVA the `fairchemv1` env loads
EqV3 from the ConstrDiff_Material submodule, which is identical to `eqv3_fairchem/`.

Tests (run with the `snb` env):

```bash
python -m unittest discover -s tests -t .
```

## External dependencies

These still live outside this repository:

- MACE checkpoints: `ConstrDiff_Material/model_checkpoints/mace`. Override with `CONSTR_DIFF_ROOT`.
- EqV3 and MACE-ft fine-tuned checkpoints: `ft_ckpts/` (git-ignored; copy it with rsync). Override with `RELAXGEN_CKPT_DIR`.
- Campaign data: `/scratch/gqs7zr/relaxgen` and `/sfs/weka/scratch/gqs7zr/ai4mat/results/bi2te3_2vte_pilot`.

Campaigns started before the split still run from `ConstrDiff_Material/datagen/`. Their dispatch configs name `datagen/...` launchers.
