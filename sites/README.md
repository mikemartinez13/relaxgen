# Sites: running relaxgen on a cluster

Everything relaxgen needs to know about a cluster lives in one folder,
`sites/<name>/`: a `site.yaml` file, plus any small shell files it sources for
module or MPI quirks. The Python code has no cluster names, partitions, module
names or build paths in it. A campaign picks its hardware with two strings:

```bash
--gpus "a100_80gb=10,b200x2=4,a40"      # GPU types, optional xN GPUs per job, =N max jobs
--cpus "parallel:42x2=5,afton:40"       # [node type:]ranks per node[xnodes][/npool][=max jobs]
```

Every entry becomes one backend of the `qe_dispatch` controller. The
controller compares queue waits and step times across backends and submits
each relaxation where it should finish first.

| Folder | Cluster |
|---|---|
| `rivanna/` | UVA Rivanna/Afton (Slurm `ClusterName` `shen`) |
| `cs/` | UVA CS cluster (`ClusterName` `cs`): H100 and A100 80GB, no scrontab |
| `delta/` | NCSA Delta (`ClusterName` `delta`): A100 40GB (`gpuA100x4`, and 8-GPU nodes `gpuA100x8` at 1.5x), no scrontab |
| `example/` | commented template for a new cluster (never detected) |

`python -m relaxgen.hpc sites` lists them and shows which one matches the
machine you are on.

## Which site is used

`init`, `submit` and `check` take `--site NAME` (or a path to a `site.yaml`).
Without it, the site is detected from, in this order:

1. `$RELAXGEN_SITE`,
2. the Slurm `ClusterName` (`detect.slurm_cluster_names`),
3. the host name (`detect.hostname_patterns`) or a path that exists only there (`detect.paths`).

If nothing matches, the command stops and asks for `--site`. It never guesses.

## Personal settings

Your own account, e-mail or QE build folder go in
`~/.config/relaxgen/sites/<name>.yaml` (or `$RELAXGEN_CONFIG_DIR/sites/`),
not in the repository. The file uses the same keys as `site.yaml` and is
merged on top of it:

```yaml
# ~/.config/relaxgen/sites/rivanna.yaml
vars: {qe_root: /scratch/me/qe}
job:
  account: mylab
  mail_user: me@example.edu
```

## Day-to-day commands

```bash
python -m relaxgen.hpc show                       # GPU types, CPU node types, defaults of this site
python -m relaxgen.hpc check                      # site file vs. sinfo and the file system

# A controller campaign: backends from the site defaults, or name them.
python -m relaxgen.dispatch.qe_dispatch init --dispatch-dir D --manifest M --job-name qd_NAME \
  [--workload relax|scf] [--gpus ...] [--cpus ...] [--campaign campaign.yaml] [--account A]
python -m relaxgen.hpc ticker --dispatch-dir D    # scrontab lines, or a self-renewing ticker job

# Without the controller: a manifest on one backend, or any command.
python -m relaxgen.hpc submit --workload relax --manifest M --cpus afton:40 [--array 0-9%4]
python -m relaxgen.hpc submit --gpus a100,b200 --python fairchemv1 --time 4h --array 0-79%16 \
  -- {python} -m relaxgen.prerelax.relax_reconstruction_candidates_eqv3 relax ... --task-index {array}
python -m relaxgen.hpc submit --gpus a40 --qe --time 1h -- bash -c "{mpirun} {qe} -nk 1 -in scf.pwi > scf.pwo"
```

Add `--dry-run` to `submit` to print the job script and the `sbatch` command
without submitting. `--sbatch=--dependency=afterok:123` passes any extra
`sbatch` option.

`init` writes one job script per backend to `D/jobs/<backend>.sh`, with its
settings in `D/jobs/<backend>.json`. A script sets up the environment and runs
`python -m relaxgen.hpc.run`. That program checks that the job got the GPU or
nodes it asked for, then starts the runner under `qe_dispatch worker`. Read
these scripts to see exactly what a job will do.

In command jobs, these placeholders are filled in:

| Placeholder | Becomes |
|---|---|
| `{python}` | the `--python` environment's interpreter (default: the site's `default_python`) |
| `{array}` | the Slurm array index (`0` outside an array) |
| `{ranks}` | `$SLURM_NTASKS` |
| `{root}` | the repository root |
| `{qe}`, `{mpirun}` | with `--qe`: the QE build for the job's single GPU type or CPU node type, and its MPI launch |

## Campaign files

Settings for one campaign can go in a YAML file passed with `--campaign`.
Command-line options win over it, and it wins over the site defaults:

```yaml
gpus: a100=10,b200=10
cpus: parallel:42x2=5
account: mylab
allowed_accounts: [mylab]           # refuse to submit under any other account
time: {gpu: 12h, cpu: 1d}
min_balance_su: 5000                # stop a backend before the account runs dry
mail_user: me@example.edu
bad_node_guard: {min_failures: 2}
workload:                           # change the workload's numbers for this campaign only
  base: relax
  gpu: {step_prior_seconds: {default: 3000}}
```

Unknown keys are an error, so a misspelling does not silently do nothing.
The controller's policy keys (`max_attempts`, `min_segment_steps`,
`cpu_core_budget`, `prefer_started`, `handover_to_gpu`, ...) are accepted
here as well.

## Workloads

`workloads/*.yaml` describe what a job runs, separately from where it runs:
the runner module and how the controller treats it, memory per GPU and per
rank, the k-point count that limits `-nk`, and step-time priors per GPU type.
Step-time priors are used until the campaign has measured its own steps.

| Workload | Runner |
|---|---|
| `relax` | `relaxgen.dft.dft_relaxation_campaign`: resumable BFGS relaxations, handed over to GPU when one is faster |
| `scf` | `relaxgen.prerelax.umlip_dft_handoff_threshold`: single QE SCFs; CPU backends wait for a backend check |
| `qe_umlip_campaign`, `qe_matched_diagnostic` | pilot runners, for `submit --workload` |

## Porting to a new cluster

1. `cp -r sites/example sites/<name>` and fill in `site.yaml` (every key is
   commented). You need, from `sinfo -o "%R %f %G %c %m %l"` and
   `scontrol show partition`:
   - the partitions, their time limits and any QOS minimums
     (`sacctmgr show qos format=name,mintres`);
   - for each GPU type, the feature (`--constraint`) or typed gres that
     selects it, and the name `nvidia-smi` reports;
   - for each CPU node type, its cores, memory and node limits;
   - the modules and MPI launch for each QE build (`mpi:` and `codes:`).
     If `srun` cannot start your MPI, use `mpirun`.
2. Build QE for each GPU architecture you will use, and point `codes:` at the
   builds. GPU types without a build can still run uMLIP jobs; `init` refuses
   to give them QE work.
3. `python -m relaxgen.hpc check --site <name>` until it reports no problems.
4. Run a short test: a few rattled 5-atom cells with ultrafast QE settings.

   ```bash
   python -m relaxgen.dft.dft_relaxation_campaign prepare --output-dir T \
     --structures a.extxyz b.extxyz --calculation-mode ultrafast --kpts 2 2 2 --fmax 0.05 --max-steps 30
   python -m relaxgen.hpc submit --workload relax --manifest T/relax_manifest.json --gpus <type> --time 20m
   ```

   Then try a short controller campaign. Use a campaign file with small
   `step_prior_seconds`, otherwise a 30-minute segment is too short for the
   controller to start anything.
5. Set `defaults.campaigns` so that a plain `qe_dispatch init` does the
   usual thing.

## site.yaml reference

| Key | Meaning |
|---|---|
| `detect` | `slurm_cluster_names`, `hostname_patterns` (regex), `paths` |
| `vars` | values for `{name}` anywhere below (`$USER` and `~` are expanded too) |
| `scratch` | shared scratch; QE scratch of multi-node jobs goes to `scratch/qe_tmp/JOBID` |
| `pythons` | named interpreters; `{path, pythonpath: false}` runs without the repository on `PYTHONPATH` |
| `job` | `account`, `mail_user`, `mail_type`, `sbatch_extra`, and `export`/`pre_run` for every job |
| `envs` | named environments: `purge`, `modules`, `source` (files in the site folder), `export`, `pre_run` |
| `mpi` | named launch templates with `{ranks}`, `{nodes}`, `{cpus_per_task}` |
| `codes` | QE builds: `executable`, `env`, `mpi`, and an optional multi-node `node_check` |
| `partitions` | `max_time` per partition; `init` refuses longer jobs |
| `gpus` | per type: `partition`, `constraint`, `gres`, `typed_gres`, `match`, `code`, `queue_partitions`, `features`, `max_per_job`, `wait_prior_hours` |
| `cpus` | per node type: `partition`, `constraint`, `cores`, `memory`, `min_nodes`, `max_nodes`, `min_ranks`, `code`, `queue_partitions`, `wait_prior_hours` |
| `default_cpu` | the node type for CPU entries without one (`84x2`) |
| `defaults` | `time` and `wait_prior_hours` per kind; `campaigns.<workload>` gives `gpus`, `cpus`, `time`, `gpu_max_jobs`, `cpu_max_jobs` |
| `ticker` | `mode` (`scrontab` or `job`), and the `partition`, `time` and `account` of ticker jobs (default account: the backends') |
