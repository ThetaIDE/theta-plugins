# 2.3.2

Declares the papers the package is tied to (`references`). Requires a Theta host with SDK 3.11 or later.

# 2.3.1

- Declares `n_steps_per_epoch` for every algorithm and `dataset_sizes` as an experiment-level setting
  (`experiment_settings`, SDK 3.7). Theta's config verifier rejects settings a component does not declare.
- The `d3rlpy/cql` profile lists d3rlpy's discrete CQL defaults, `alpha: 1.0` and `target_update_interval: 8000`, so experiments
  show the values they train with. Training is unchanged.

# 2.3.0

- `d3rlpy/cql_sac`: discrete CQL on SAC. d3rlpy's DiscreteSAC with CQL's conservative term on each critic, and a
  Theta model as the whole policy, so the critic values the model's own policy and both train together.
- `cql_sac` options: `prior` regularizes toward the policy model's `get_prior_probs` (for BlendRL, the rules' advice)
  instead of toward maximum entropy; `actor_warmup_steps` trains the critic alone first.
- `d3rlpy/cql` trains any Theta model that implements `get_q_values(obs)` as its critic, for discrete actions. The
  model's Q-values are the Q-function, with no d3rlpy head on top, and its `configure_optimizer_groups` rates are
  kept. Select the model in the method's `model:` block; the environment must name its actions
  (`env.action_meanings`). Saved `.d3` bundles reload with the model.
- `dataset_sizes` (experiment level): nested random whole-episode subsets, one fresh learner per size. It replaces
  `eval_freq_steps`; the two do not combine.
- Declares tuning, winner promotion and episode outcomes: evaluation runs through Theta's environment evaluator,
  which records each episode's return for objectives. Tuners promote the winning settings; `.d3` bundles are not
  kept as trial checkpoints, so held-out runs retrain from those settings.
- The policy model's own monitoring (for BlendRL, the gate's weight on each expert) is logged at each dataset size.
- Run metrics report training losses and `eval/reward` only.

# 2.2.0

Datasets are `theta.transitions/v1` directories, such as the `dataset/` folder an online run
writes with `save_dataset: true`. Terminal and time-limit episode ends reach d3rlpy separately.

When the experiment defines an evaluation (`eval_episodes`, with the environment the dataset was
recorded in), the run evaluates in that environment through Theta's environment evaluator and logs
`eval/reward` against `transitions`, the number of dataset transitions the evaluated learner was
trained on. Every `eval_freq_steps` transitions, and on the whole dataset, a fresh learner with the
same initialization trains for `n_steps` updates on the first transitions the producer experienced;
point 0 evaluates the untrained learner. An online and an offline run evaluated at the same
transition counts therefore compare learners that saw the same experience. The saved `.d3` bundle
is the learner trained on the whole dataset. Every algorithm declares that it reads
`theta.transitions/v1` at `dataset_path` (`execution_features.accepts`). Enter the producing run's
`dataset/` directory as `dataset_path`. Requires Theta SDK 3.6.

# 2.1.0

Compatibility is declared once, as capability `requires` rules in the manifest. The package-level `paradigms` list, profile `compatible_paradigms`, `execution_features.input_types` and class-level `get_supported_paradigms` are gone; nothing reads them. Requires an IDE with Theta SDK 3.1 (the compatibility-requirements release); earlier IDEs reject the manifest. Algorithms block a configured `data_module`: they read the offline dataset from `dataset_path`.

# d3rlpy Offline RL Suite 2.0.0

Algorithm capabilities for execution contract v1: the paradigm runner calls `d3rlpy_backend.py:execute(cfg, context)` with `backend: d3rlpy`. Profiles no longer declare a script `entrypoint`, and select `d3rlpy/bc`, `d3rlpy/cql`, `d3rlpy/iql` or `d3rlpy/td3_bc` (the bare aliases are removed) with the new encoder model `d3rlpy/vector`. Agent keys the selected d3rlpy algorithm accepts, such as `gamma`, `expectile`, `weight_temp` and `alpha`, now reach it; `cql_alpha`, which no d3rlpy configuration accepts, is removed. Training records losses only; it never runs a simulator. Exact training resume is rejected; `.d3` bundles reload for inference. Package format v3 (`storage_version: 3`) with host imports from the Theta SDK only. Requires an IDE that reads storage-v3 packages, with execution contract v1 and SDK 2.2.
