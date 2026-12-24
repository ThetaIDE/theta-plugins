# 3.1.1

Declares the papers the package is tied to (`references`). Requires a Theta host with SDK 3.11 or later.

# 3.1.0

- Declares `parallel_eval` as an experiment-level setting of its algorithms. Theta's core no longer
  defines it, so the config verifier accepts it only in experiments that select an SB3 algorithm.
  Requires a Theta host with SDK 3.7 or later.

# 3.0.1

- Declares the SB3 options experiments already pass: PPO `vf_coef`, `max_grad_norm`, `target_kl`, `normalize_advantage`,
  `clip_range_vf` and `profile_updates`; A2C `max_grad_norm` and `normalize_advantage`; DQN `gradient_steps`,
  `exploration_initial_eps`, `exploration_final_eps`, `tau` and `max_grad_norm`; SAC `gradient_steps` and `train_freq`.
  Theta's config verifier rejects settings a component does not declare.
- `learning_rate` is declared as a number or a linear schedule mapping, as the runner reads it (it was declared as text).

# 3.0.0

Evaluation is sampled only. Each evaluation runs `eval_episodes` episodes with stochastic actions;
`eval/reward` and `eval/sampled_reward` record the same mean sampled return, and the highest sampled
mean selects `best_model.zip`. The greedy pass and `eval/greedy_reward` are removed, so objectives,
pruning and checkpoint selection that read `eval/reward` now score the sampled policy. Each
`evaluation_events.jsonl` record holds one sampled evaluation with episode returns and lengths, seeds
and rollout duration. A single run's evaluation seed is offset from its drawn run seed.

- `parallel_eval: true` runs one evaluation environment per episode and batches policy inference across them.
- An environment profile's `observation_wrapper: export://<package>/<name>` wraps every environment, for
  training and evaluation, in the environment package's observation wrapper (MiniGrid's object-level state,
  for one). Saved datasets record the wrapped observation. It rejects Atari.
- `lookahead: export://<package>/<name>` wraps every vector environment in the environment package's one-step
  lookahead wrapper, which appends each action's simulated outcome to the observation. It requires
  `observation_scaling: none` and does not combine with `save_dataset`; it rejects Atari.
- `observation_scaling: bounds` maps each observation dimension from its finite bounds onto [-1, 1] with a
  fixed affine map, for training and evaluation alike; symmetric ranges keep zero and sign. Atari keeps `none`.
- Theta models train on the device SB3 resolves. `trainer.accelerator: cuda` (or `gpu`) requires a visible
  CUDA device and requests a GPU allocation; the PPO update reads device statistics back once per update.
- When model monitoring keeps samples (`monitoring_max_samples`), each evaluation's sampled states and the
  model's per-state responses are saved in `eval_monitoring_samples.npz`, with `observation_names` when the
  environment lists them.
- `runtime.json` records setup, training, evaluation and finalization durations, and the training device.
  PPO's `profile_updates: N` profiles updates 2 through N+1 with `torch.profiler` and writes `update_profile.txt`.

# 2.4.0

With `save_dataset: true`, every algorithm records the run's training experience as a
`theta.transitions/v1` dataset in the run's `dataset/` folder: every environment step in order,
with the observation before and after the action, terminal and time-limit ends kept apart, and
the producer's transition index. Episodes still running when training ends are stored as
truncated. A run that does not complete leaves no manifest, so its partial dataset is never read.
The run reports the dataset as a `kind: dataset` artifact. Requires Theta SDK 3.6.

# 2.3.0

PPO advertises rollout-aligned transition budgets to compatible tuners. Native
PPO supports scheduled learning-rate and entropy updates, plus peer transfer of
policy and optimizer state at rollout boundaries. The recipient uses its own
seed stream and resets the environment. Requires Theta SDK 3.5.

# 2.2.0

PPO serves three opt-in model protocols, which a model lists in `sb3_protocols`:

- `rollout_context.v1`: the model may return `aux["rollout_context"]` while sampling (`phase="rollout"`). PPO stores it with each transition and passes it back when it re-evaluates that transition (`phase="update"`); next-state values use `phase="bootstrap"`.
- `training_progress.v1`: PPO calls `on_rollout_start(num_timesteps, total_timesteps)` before each rollout and `on_env_step(dones, infos)` after each environment step. An optional `training_metrics()` is read at each rollout end and logged as `diagnostics/<name>`.
- `auxiliary_losses.v1`: PPO adds the model's `compute_auxiliary_losses(batch, output)` terms (already weighted and signed) to each minibatch loss and logs them as `losses/train/aux_loss/<name>`.

A model that declares none of them trains with SB3's own PPO update. A model that declares any trains only with `sb3/ppo`; A2C rejects it. Requires stable-baselines3 2.9, whose PPO update this release follows.

# 2.1.0

Compatibility is declared once, as capability `requires` rules in the manifest. The package-level `paradigms` list, profile `compatible_paradigms`, `execution_features.input_types` and class-level `get_supported_paradigms` are gone; nothing reads them. Requires an IDE with Theta SDK 3.1 (the compatibility-requirements release); earlier IDEs reject the manifest. Algorithms block a configured `data_module` or `dataset_path`: they train from the live environment only.

# SB3 Suite 2.0.0

Algorithm capabilities for execution contract v1: the paradigm runner calls `sb3_runner.py:execute(cfg, context)` with `backend: sb3`. Profiles no longer declare a script `entrypoint`, and select `sb3/ppo`, `sb3/dqn`, `sb3/a2c` or `sb3/sac` (the bare aliases `ppo`, `dqn`, `a2c` and `sac` are removed). Every evaluation records matched greedy and sampled returns; `eval/reward` remains the greedy return. Mechanistic monitors attach after each optimizer update. Checkpoints are written to the run's artifact directory. Exact training resume is rejected; inference reload of `.zip` checkpoints is supported. Package format v3 (`storage_version: 3`) with host imports from the Theta SDK only. Requires an IDE that reads storage-v3 packages, with execution contract v1 and SDK 2.2.

# SB3 Suite 1.1.0

Final evaluation and diagnostics follow the final optimizer update. Best and latest checkpoints remain distinct. Explicit linear learning-rate decay is supported; training seeds and vector environment counts are honored. Routing diagnostics sample across the entire evaluation.
