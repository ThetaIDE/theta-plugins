# 3.2.1

- A scratch job's supervisor works from the remote workspace. It pointed at a snapshot folder that
  scratch jobs do not have.
- "Open your settings for this site" opens your copy of the site's `_user.yaml` instead of copying
  the whole cluster profile. Needs SDK 3.14, which added that file.
- Shortcut scripts go to `.thetaide/shortcuts/SITE` when a site names no folder.

# 3.2.0

- Concurrent seed workers and trials in one allocation. On CPU (`trainer.accelerator: cpu`), a fresh
  scratch batch job may set `variability.parallel_runs` up to its enabled method and seed pairs and
  run concurrent tuner trials. Set `site.threads_per_worker` explicitly; `threads_per_worker ×
  parallel_runs` must fit in `resources.cores`. The allocation sizes a private admission pool to
  `cores ÷ threads_per_worker`, as local parallel trials share a workstation. CUDA allows two seed
  workers on one GPU with `site.allow_cuda_seed_workers: true`; `site.cuda_mps: true` shares the GPU
  through a job-private MPS daemon.
- `site.max_running_jobs: N`: at most N Theta experiment jobs run or wait for a node at once. A job
  submitted past the limit is held and released, oldest first, as earlier experiment jobs finish.
  Only jobs Theta submits count.
- Launching without a terminal (from a script or agent) requires `auto_submit: true`, connects
  without a remote pseudo-terminal and drops `--pty`. An `sbatch` submission shell runs the launch
  script as a short batch job, so no login-node process owns an allocation; it requires
  `auto_submit: true`. The submission shell runs detached, with its output in
  `.thetaide/site-launch/submit-*.log`, which the client follows.

# 3.1.0

- The scheduler declares the experiment-level settings it reads: `resources` (the allocation an
  experiment asks for, over its site profile's) and `consolidate`. Theta's core no longer defines
  them, so the config verifier accepts them in experiments that run on a Slurm site. Requires a
  Theta host with SDK 3.9 or later.
- A top-level `partition` is no longer read. Set `resources.partition` instead.
- On the command line these settings need `++`, as in `++consolidate=true`.

# 3.0.1

Partition names are passed verbatim. Set CPU, memory, and GPU requests in each site
profile; use separate profiles for partitions with different defaults. Profiles
that used an implicit `compute_resources` override should move those settings into
the CPU profile's `resources` mapping.

The scheduler declares its incremental submission artifacts and owns interactive
allocation validation and log filenames. A site check verifies the commands
needed for submission, status, accounting, and cancellation.

Concurrent launches into one remote project no longer replace each other's bundle. A
submission-shell launch stages its upload without activating it and writes
`.thetaide/site-launch/<experiment digest>.sh` on the cluster. The copied run command,
`bash .thetaide/site-launch/….sh`, activates that upload and submits it while holding
`.thetaide/site-launch.lock` with `flock`. Interactive allocations take the same lock.
A second launch of the same experiment replaces that experiment's script, so the newest
upload is submitted.

A site profile can set `auto_submit: true` to stop waiting for the pasted command. Run
appends the launch script to `submission_shell`, so the shell runs it and ends when the
submission finishes. On a cluster where `salloc` runs its command on the login node, end
`submission_shell` with an `srun` step to run the submission on the compute node.

# 3.0.0

Ships no site profiles. The ARC template is gone; author each cluster as a site package in
the workspace (`run_pipeline.py site configure SITE --scheduler slurm …`). Source moved to
theta-plugins `schedulers/slurm`.

# 2.0.0

Implements scheduler contract v2: remote jobs run from explicit experiment bundles.
Declares its `packaging` dependency. Builds the job script's environment block and
Python command itself (`shell.py`); the IDE no longer provides those helpers
(Theta SDK 3.1).
