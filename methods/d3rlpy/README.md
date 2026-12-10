# d3rlpy Offline RL Suite

BC, CQL, IQL and TD3+BC from d3rlpy as Theta algorithm capabilities
(`d3rlpy/bc`, `d3rlpy/cql`, `d3rlpy/iql`, `d3rlpy/td3_bc`) for the offline RL
paradigm, with the vector encoder model `d3rlpy/vector`.

The paradigm runner invokes `d3rlpy_backend.py:execute(cfg, context)` (execution
contract v1). Select `d3rlpy/vector` as the method's model and set `dataset_path`
to a `theta.transitions/v1` dataset directory (an online run's `dataset/` folder).
The backend performs the selected learner's updates and records training losses.

With `eval_episodes` and the dataset's environment in the experiment, the run also
evaluates in that environment and logs `eval/reward` against `transitions`: every
`eval_freq_steps` dataset transitions, and on the whole dataset, a fresh learner with
the same initialization trains `n_steps` updates on the first transitions the producer
experienced. Point 0 evaluates the untrained learner. The saved bundle is the learner
trained on the whole dataset.

Agent profile keys that the selected d3rlpy algorithm accepts (`gamma`,
`expectile`, `weight_temp`, `alpha`, ...) are passed to it; `learning_rate`
sets every learning rate of the algorithm. `n_steps` must be divisible by
`n_steps_per_epoch`. IQL and TD3+BC require continuous actions.

Native `.d3` bundles reload with `d3rlpy.load_learnable`; exact training resume
is rejected. Tuners score trials on the evaluation returns and promote the winning settings; `.d3`
bundles are not kept as trial checkpoints, so held-out runs retrain from those settings.

## Theta models as the CQL critic

`d3rlpy/cql` also accepts any Theta model with `get_q_values(obs) -> [batch, actions]` for discrete actions:
DiscreteCQL trains the model's own Q-values, and the model's optimizer groups keep their rates. Models whose
experts act only through a policy, such as BlendRL, reject Q-only training.

## CQL-SAC: a Theta model as the policy (`d3rlpy/cql_sac`)

`cql_sac` is CQL's actor-critic form for discrete actions: d3rlpy's DiscreteSAC with CQL's conservative term
(`alpha`) added to each critic's loss. The method's model, any Theta model with `get_action_probs`, is the whole
policy; the critics (`agent.critic`: `hidden_units`, `activation`; `n_critics`) value that policy, and both train
together on every batch. The actor minimizes the expected `temperature * log pi - min Q` under its own distribution.
The temperature is fixed by `initial_temperature` when `temp_learning_rate` is 0; DiscreteSAC's tuning targets 98% of
the maximum entropy, which keeps the policy close to uniform. For BlendRL this is the offline counterpart of PPO:
the critic values the blended policy and the gate moves toward the expert whose actions it values more. Evaluation
acts greedily on the policy; the saved `.d3` bundle holds policy and critics.

With `prior: true` the actor's loss and the critic's target regularize toward a reference policy instead of toward
maximum entropy: `temperature * (log pi - log rho)` replaces `temperature * log pi` (KL-regularized RL with a
behavior prior). rho is the policy model's `get_prior_probs(obs)` from a frozen copy taken at initialization; for
BlendRL it is the rules' advice, uniform where no clause fires. Leaving the rules costs `temperature * KL(pi || rho)`,
so the critic must show a larger advantage to override them. The temperature is then fixed (`temp_learning_rate: 0`).
`actor_warmup_steps` trains the critic alone for that many updates before the actor starts.

With `dataset_sizes` (experiment level), each size trains fresh learners on whole episodes drawn at random with the
run's seed until they reach that many transitions; the draws are nested.
