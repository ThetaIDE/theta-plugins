# Weights & Biases

The Theta package `wandb`, with two capabilities: a telemetry sink that turns every Theta run into a
W&B run, and a panel that shows your W&B sign-in and the open experiment's W&B runs.

Needs Theta SDK 3.8 and the `wandb` library (`dependencies.pip`).

## Develop

From the theta-plugins checkout, with Theta-IDE beside it (or `THETA_IDE_ROOT` naming it):

```bash
../Theta-IDE/venv/bin/python -m src.app.components check plugins/theta_wandb
cd /path/to/workspace && theta component link /path/to/theta-plugins/plugins/theta_wandb
../Theta-IDE/venv/bin/python -m pytest plugins/theta_wandb/tests
```

A linked package is read live: edits reach the next launch, and the desktop loads the panel when it
starts.

## Release

```bash
theta component export wandb --out dist/wandb-0.1.0.zip
theta component export wandb --out dist/wandb-0.2.0.zip --version 0.2.0   # also bumps the manifest
```

Install an archive with `theta component install wandb-0.1.0.zip` or **File → Install Package from
Archive…**.

## Use it

Add **Log to Weights & Biases** under **Add Overrides → Destinations**, or in YAML:

```yaml
telemetry:
  sinks:
    wandb:
      project: my-project     # default: the run's group
      mode: offline           # online (default), offline or disabled
```

Every runner (SB3, d3rlpy, Lightning) sends its records to the sink: the resolved config, metrics at
their step, system samples under `system/` (`log_system: false` turns them off), config updates, the
summary and the exit status. `log_checkpoints: true` uploads checkpoints as W&B model artifacts. Other
settings: `entity`, `group` (default: the experiment ID), `name` (default: method-version, with the
trial in a sweep), `tags`, `job_type` (default `trial` in a sweep). Each run's version folder gets a
`wandb.json` with the W&B run's ID, URL and mode.

The **Weights & Biases** panel:

- **Sign in…** checks an API key with W&B, which saves it in its own netrc entry. Theta stores no key.
- **Runs** lists the open experiment group's W&B runs. **Open in W&B** opens a run's page. **Sync**
  uploads an offline run with `wandb sync`, only when you click it, and records its URL. Use
  `mode: offline` on compute nodes without internet, then sync from the desktop.
