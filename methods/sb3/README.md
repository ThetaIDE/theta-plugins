# Stable-Baselines3 Suite

PPO, DQN, A2C and SAC from Stable-Baselines3 as Theta algorithm capabilities
(`sb3/ppo`, `sb3/dqn`, `sb3/a2c`, `sb3/sac`) for the online RL paradigm.

## Evaluation

Evaluation uses sampled actions at step zero, at the configured interval, and
after the final training update. Each evaluation runs `eval_episodes` episodes.
**Parallel evaluation** (`parallel_eval: true`) runs one evaluation environment
per episode and batches policy inference across them, so an evaluation lasts as
long as its longest episode. Environment physics steps remain serial. Setting the
toggle off uses one evaluation environment.
`eval/reward` and `eval/sampled_reward` record the same mean sampled return,
with corresponding `_std` metrics. The highest sampled mean selects
`best_model.zip`.

Evaluation preserves the training random state. It uses the launch's evaluation
seed, or an offset from the run seed for single runs. With batched evaluation,
each checkpoint advances the base seed by the evaluation environment count.
Each record in `evaluation_events.jsonl` contains the
episode returns and lengths, action and environment seeds, and rollout duration.

`runtime.json` records worker setup, training, evaluation, and finalization
durations. PPO's `profile_updates: N` (default 0) profiles updates 2 through N+1
with `torch.profiler`. It writes per-update operator, kernel-launch, host-sync and
device-copy counts to `runtime.json` under `update_profile`. `update_profile.txt`
ranks events by self time. Profiling inflates the measured update time, so compare
the counts and use unprofiled runs for wall time. The PPO update reads device
statistics back once per update, plus one read per minibatch for the `target_kl`
check. The legacy `training_time_seconds` field still includes evaluation.
The runtime also records the resolved training device and CUDA device name when
available. Set `trainer.accelerator: cuda` to require CUDA.

## Execution contract v1

The paradigm runner invokes `sb3_runner.py:execute(cfg, context)` as a backend.
Profiles do not select scripts. Capabilities declare `execution_contract: 1`
and `backend: sb3`; select `sb3/*` in a method's `agent`. Checkpoints are native
SB3 `.zip` files in the run's artifact directory. Exact training resume is
rejected; native inference reload is supported.

Mechanistic monitors attach at SB3's post-update boundary through
`sb3_monitoring.py`, which this package owns.

## Model protocols for PPO

Theta models drive PPO and A2C through `theta_sb3_policy.py`. PPO additionally
serves three opt-in protocols, which a model lists in its `sb3_protocols`
attribute:

| Protocol | The model implements | PPO |
| --- | --- | --- |
| `rollout_context.v1` | `get_action_and_value(obs, action=None, *, phase, context=None)` | samples with `phase="rollout"` and stores any `aux["rollout_context"]` (`[batch, width]`) with the transition; re-evaluates it with `phase="update"` and that context; values next states with `phase="bootstrap"` |
| `training_progress.v1` | `on_rollout_start(num_timesteps, total_timesteps)`, `on_env_step(dones, infos)`, optionally `training_metrics()` | calls them before each rollout and after each environment step; at each rollout end records every `training_metrics()` entry as `diagnostics/<name>` |
| `auxiliary_losses.v1` | `compute_auxiliary_losses(batch, output)` | adds the returned scalar terms, already weighted and signed, to each minibatch loss and logs `losses/train/aux_loss/<name>`; `batch` holds observations, actions, old values and log-probabilities, raw advantages, returns and contexts |

Without them, PPO uses SB3's own update. With them, `ThetaPPO.train` follows
the SB3 2.9 PPO update exactly and adds only these terms, so the package pins
`stable-baselines3>=2.9,<2.10`. Evaluation never passes a phase: it calls
`get_action_probs`. A2C rejects a model that declares any protocol.
