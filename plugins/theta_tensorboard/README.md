# TensorBoard

The Theta package `tensorboard`, with two capabilities: a telemetry sink, **Log to TensorBoard**
(`telemetry.sinks.tensorboard` in YAML), that writes every run's metrics as event files under
`results/tensorboard`, and a panel that serves TensorBoard's own dashboard for them on 127.0.0.1. The panel
starts hidden; show it in Settings → Appearance, or press Action + 6 (`tensorboard.open`).

Needs Theta SDK 3.8 and the `tensorboard` library, in the training environment too, for the sink. Until
Theta 3.10 it shipped inside the IDE.

Known issue: **Stop server** sometimes leaves the panel showing the server as running.
`kill_process_tree` (Theta core) waits on the server with psutil, which can reap Theta's own child before
Qt does, so `QProcess` never reports that it finished. `tests/test_tensorboard.py`'s slow test fails
when that happens.

## Develop

From the theta-plugins checkout, with Theta-IDE beside it (or `THETA_IDE_ROOT` naming it):

```bash
../Theta-IDE/venv/bin/python -m src.app.components check plugins/theta_tensorboard
cd /path/to/workspace && theta component link /path/to/theta-plugins/plugins/theta_tensorboard
../Theta-IDE/venv/bin/python -m pytest plugins/theta_tensorboard/tests
```

A linked package is read live: edits reach the next launch. Unlink it (`theta component unlink tensorboard`)
before installing the Hub release into the same workspace, since a package ID has one owner.

## Release

```bash
theta component export tensorboard --out dist/tensorboard-X.Y.Z.zip --version X.Y.Z   # also bumps the manifest
```
