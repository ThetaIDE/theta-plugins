"""d3rlpy method backend, execution contract v1.

The learner trains on a ``theta.transitions/v1`` dataset. When the experiment defines an
evaluation (``eval_episodes`` and its environment), each evaluation point ``k`` trains a fresh
learner, seeded alike, on ``k`` transitions and evaluates it in the experiment's environment
through Theta's environment evaluator:

- by default the points are every ``eval_freq_steps`` transitions and the whole dataset, and point
  ``k`` holds the first ``k`` transitions the producer experienced (point 0 is the untrained
  learner), so an online and an offline run evaluated at ``k`` saw the same experience;
- with ``dataset_sizes``, point ``k`` holds whole episodes drawn at random from the dataset with the
  run's seed until they reach ``k`` transitions. The draws are nested: a larger size extends the
  smaller one.

``d3rlpy/cql_sac`` is CQL's actor-critic form: the method's model is the policy and a d3rlpy
critic (``agent.critic``) values it, trained together (see ``cql_sac.py``).
"""

ALGORITHMS = {('bc', True): 'DiscreteBCConfig', ('bc', False): 'BCConfig',
              ('cql', True): 'DiscreteCQLConfig', ('cql', False): 'CQLConfig',
              ('cql_sac', True): 'DiscreteCQLSACConfig',
              ('iql', False): 'IQLConfig', ('td3_bc', False): 'TD3PlusBCConfig'}


def create_encoder(cfg):
    from d3rlpy.models.encoders import VectorEncoderFactory
    return VectorEncoderFactory(hidden_units=list(cfg.get("hidden_units", [256, 256])),
                                activation=str(cfg.get("activation", "relu")))


def theta_model_factories(cfg, selection, algorithm):
    """d3rlpy factories that make the selected Theta model the CQL critic, or the CQL-SAC policy."""
    from omegaconf import OmegaConf
    from .theta_models import (ThetaGroupsAdamFactory, ThetaModelEncoderFactory, ThetaQFunctionFactory,
                               model_environment)

    name, meanings = model_environment(cfg)
    policy = algorithm == 'cql_sac'
    encoder = ThetaModelEncoderFactory(theta_model=selection, theta_config=OmegaConf.to_container(cfg, resolve=True),
                                       n_actions=len(meanings), env_name=name, action_meanings=meanings,
                                       method="get_action_probs" if policy else "get_q_values", algorithm=algorithm)
    if policy:
        return {"actor_encoder_factory": encoder, "actor_optim_factory": ThetaGroupsAdamFactory(),
                "critic_encoder_factory": create_encoder(cfg.agent.get('critic') or {})}
    return {"encoder_factory": encoder, "q_func_factory": ThetaQFunctionFactory(),
            "optim_factory": ThetaGroupsAdamFactory()}


def evaluation_points(cfg, transitions):
    """The dataset sizes the run evaluates at; [transitions] alone without an evaluation."""
    sizes = cfg.get("dataset_sizes")
    if sizes is not None:
        if cfg.get("eval_freq_steps") is not None:
            raise ValueError("Choose dataset_sizes or eval_freq_steps, not both.")
        sizes = list(sizes)
        if not sizes or any(isinstance(size, bool) or not isinstance(size, int) or size < 1 for size in sizes) \
                or sizes != sorted(set(sizes)):
            raise ValueError("dataset_sizes must be increasing positive integer transition counts.")
        if sizes[-1] > transitions:
            raise ValueError(f"dataset_sizes reaches {sizes[-1]} transitions; the dataset holds {transitions}.")
        return sizes
    if not int(cfg.get("eval_episodes") or 0):
        return [transitions]
    frequency = cfg.get("eval_freq_steps")
    if frequency is None:
        return [0, transitions]
    if isinstance(frequency, bool) or not isinstance(frequency, int) or frequency < 1:
        raise ValueError("eval_freq_steps must be a positive integer number of dataset transitions")
    return [0] + list(range(frequency, transitions, frequency)) + [transitions]


def episode_draws(reader, sizes, seed):
    """Row indices of nested random whole-episode subsets, one per size."""
    import numpy as np
    ends = np.flatnonzero((reader.terminals | reader.timeouts).cpu().numpy().reshape(-1))
    if not len(ends) or ends[-1] != len(reader) - 1:
        raise ValueError("dataset_sizes needs a dataset whose last transition ends an episode.")
    starts = np.concatenate([[0], ends[:-1] + 1])
    order = np.random.default_rng(seed).permutation(len(starts))
    lengths = (ends - starts + 1)[order]
    reached = np.cumsum(lengths)
    draws = {}
    for size in sizes:
        episodes = order[:int(np.searchsorted(reached, size)) + 1]
        draws[size] = np.concatenate([np.arange(starts[e], ends[e] + 1) for e in np.sort(episodes)])
    return draws


def mdp_dataset(reader, rows=None, *, action_size=None):
    """A d3rlpy replay buffer holding every recorded transition, or only ``rows`` (whole episodes).

    ``action_size`` fixes the discrete action count, so a subset that lacks some actions builds
    the same learner as the whole dataset.
    """
    import numpy as np
    from d3rlpy.constants import ActionSpace
    from d3rlpy.dataset import Episode, InfiniteBuffer, ReplayBuffer

    take = (lambda tensor: tensor.cpu().numpy()) if rows is None else (lambda tensor: tensor.cpu().numpy()[rows])
    observations = take(reader.obs).astype(np.float32)
    actions = take(reader.actions)
    discrete = np.issubdtype(actions.dtype, np.integer)
    if discrete:
        actions = actions.reshape(-1, 1)
    rewards = take(reader.rewards).reshape(-1, 1)
    terminals = take(reader.terminals).reshape(-1)
    timeouts = take(reader.timeouts).reshape(-1)
    next_observations = take(reader.next_obs)

    episodes = []
    start = 0
    for end in np.flatnonzero(terminals | timeouts):
        obs = observations[start:end + 1]
        act = actions[start:end + 1]
        rew = rewards[start:end + 1]
        if not terminals[end]:
            # d3rlpy needs a trailing observation to sample a nonterminal last step.
            # The zero-reward placeholder supplies that state without adding training work.
            obs = np.concatenate((obs, next_observations[end:end + 1]))
            act = np.concatenate((act, np.zeros_like(act[-1:])))
            rew = np.concatenate((rew, np.zeros_like(rew[-1:])))
        episodes.append(Episode(obs, act, rew, bool(terminals[end])))
        start = end + 1

    buffer = ReplayBuffer(InfiniteBuffer(), episodes=episodes, action_size=action_size,
                          action_space=ActionSpace.DISCRETE if discrete else ActionSpace.CONTINUOUS)
    if buffer.transition_count != len(observations):
        raise ValueError("d3rlpy replay must preserve every recorded transition")
    return buffer, discrete


def execute(cfg, context):
    import inspect
    import time

    import d3rlpy
    import numpy as np
    from omegaconf import OmegaConf
    from src.app.api import telemetry
    from src.app.api.data import TransitionReader
    from src.app.api.evaluation import EnvironmentEvaluator
    from src.app.api.execution import RunResult, TrainingCancelled
    from src.app.api.packages import selected_capability
    from src.app.api.tuning import trial_log_version

    if cfg.get("resume") or cfg.get("recover") or context.checkpoint:
        raise ValueError("d3rlpy-suite supports inference reload of .d3 bundles; exact training resume is unsupported")
    context.check_cancelled()
    agent = cfg.agent
    algorithm = str(agent.algorithm).rsplit('/', 1)[-1].lower()
    model = cfg.model
    reader = TransitionReader(cfg.dataset_path)
    selection = str(model.get('architecture') or model.get('name'))
    selected = selected_capability('model', selection, paths=context.workspace)
    if selected is None:
        raise ValueError(f"Unknown model {selection!r}: select d3rlpy/vector or a Theta model")
    theta_model = selected.metadata.get('backend') != 'd3rlpy'
    joint = algorithm == 'cql_sac'
    if joint and not theta_model:
        raise ValueError("d3rlpy/cql_sac trains a Theta model as its policy, such as basics/dnn or blendrl_bets; "
                         "the critic is set by agent.critic.")
    if theta_model and algorithm not in ('cql', 'cql_sac'):
        raise ValueError(f"Theta models train with d3rlpy/cql or cql_sac; d3rlpy/{algorithm} needs "
                         "d3rlpy/vector")
    count = len(reader)
    if count < 2:
        raise ValueError('d3rlpy-suite needs at least two transitions')
    points = evaluation_points(cfg, count)
    evaluating = int(cfg.get("eval_episodes") or 0) > 0
    if evaluating:
        env_id = (cfg.get("env") or {}).get("env_id")
        if env_id != reader.environment["env_id"]:
            raise ValueError(f"The experiment evaluates in {env_id!r}, but the dataset was recorded in "
                             f"{reader.environment['env_id']!r}")
    full, discrete = mdp_dataset(reader)
    if theta_model and not discrete:
        raise ValueError("Theta models train with discrete actions; this dataset's actions are continuous.")
    name = ALGORITHMS.get((algorithm, discrete))
    if name is None:
        raise ValueError(f'd3rlpy/{algorithm} does not support this action space')
    if joint:
        from . import cql_sac
        config_cls = getattr(cql_sac, name)
    else:
        config_cls = getattr(d3rlpy.algos, name)
    fields = inspect.signature(config_cls).parameters
    options = {key: value for key, value in agent.items() if key in fields}
    options.update(batch_size=int(agent.get('batch_size', 256)))
    rate = float(agent.get('learning_rate', 3e-4))
    for key in ('learning_rate', 'actor_learning_rate', 'critic_learning_rate'):
        if key in fields:
            options[key] = float(agent.get(key, rate))
    if theta_model:
        options.update(theta_model_factories(cfg, selection, algorithm))
    else:
        for key in ('encoder_factory', 'actor_encoder_factory', 'critic_encoder_factory'):
            if key in fields:
                options[key] = selected.load()(model)
    budget = int(cfg.get('n_steps', agent.get('n_steps', 50000)))
    interval = int(agent.get('n_steps_per_epoch', min(1000, budget)))
    if budget < 1 or interval < 1 or budget % interval:
        raise ValueError('n_steps must be positive and divisible by positive n_steps_per_epoch')
    draws = episode_draws(reader, points, context.seed) if cfg.get("dataset_sizes") is not None else None

    def fresh_learner():
        # Every point starts from the same initialization; only the data differs.
        d3rlpy.seed(context.seed)
        return config_cls(**options).create(device=False)

    def step_callback(algo, epoch, total_step):
        context.check_cancelled()

    sinks, system_interval = telemetry.settings_from_config(cfg)
    log = telemetry.init(str(cfg.group), str(cfg.experiment_id), str(agent.name), sinks=sinks,
                         config=OmegaConf.to_container(cfg, resolve=True), system_interval=system_interval,
                         version=cfg.get('variability_version') or trial_log_version(cfg))
    method = str(cfg.get("variability_method") or agent.name)
    evaluator = None
    if evaluating:
        evaluator = EnvironmentEvaluator(cfg, log, method=method,
                                         run_id=str(cfg.get("variability_run_id") or context.run_id))
    status = 'failed'
    start = time.time()
    metrics = {}
    updates = 0
    rewards = []
    learner = None
    try:
        for size in points:
            context.check_cancelled()
            learner = fresh_learner()
            if size == 0:
                learner.build_with_dataset(full)
                rows = None
            else:
                if draws is not None:
                    rows = draws[size]
                    dataset = mdp_dataset(reader, rows, action_size=full.dataset_info.action_size)[0]
                else:
                    rows = None
                    dataset = (full if size == count else
                               mdp_dataset(reader.prefix(size), action_size=full.dataset_info.action_size)[0])
                for epoch, losses in learner.fitter(dataset, n_steps=budget, n_steps_per_epoch=interval,
                                                    show_progress=False, callback=step_callback,
                                                    with_timestamp=False, save_interval=budget + 1,
                                                    logger_adapter=d3rlpy.logging.NoopAdapterFactory()):
                    metrics = {f'train/{key}': float(value) for key, value in losses.items()}
                    log.log(metrics, step=updates + epoch * interval, transitions=size)
                updates += budget
            if joint:
                # The policy's own monitoring on the states it trained on (BlendRL: gate weight on each expert).
                from .cql_sac import model_diagnostics, policy_model
                observations = reader.obs.cpu().numpy() if rows is None else reader.obs.cpu().numpy()[rows]
                diagnostics = model_diagnostics(policy_model(learner), observations, np.random.default_rng(context.seed))
                if diagnostics:
                    log.log(diagnostics, step=updates, transitions=size)
            context.report_progress('updates', updates)
            if evaluator is not None:
                current = learner

                def act(obs):
                    return current.predict(np.asarray(obs)[None])[0]
                rewards.append(evaluator.evaluate(act, step=updates, transitions=size))
        # The saved bundle is the learner trained on the largest dataset.
        for name in ('latest_model.d3', 'best_model.d3'):
            learner.save(str(context.artifacts / name))
            log.artifact(context.artifacts / name, kind='checkpoint')
        status = 'completed'
    except (TrainingCancelled, KeyboardInterrupt):
        status = 'cancelled'
        raise
    finally:
        if evaluator is not None:
            evaluator.close()
        log.save_runtime_metadata(config=OmegaConf.to_container(cfg, resolve=True),
                                  training_time_seconds=time.time() - start)
        log.finish(status=status)
    metrics = {key: value for key, value in metrics.items() if key.startswith('train/')}
    definitions = {key: {"meaning": "d3rlpy training epoch mean " + key, "direction": "minimize"} for key in metrics}
    if rewards:
        metrics["eval/reward"] = rewards[-1]
        definitions["eval/reward"] = {"direction": "maximize",
                                      "meaning": "Mean greedy episodic return of the policy trained on the largest dataset"}
    artifacts = [{'path': str(context.artifacts / 'latest_model.d3'), 'kind': 'checkpoint', 'format': 'd3rlpy.d3'}]
    return RunResult(metrics=metrics, metric_definitions=definitions, artifacts=artifacts,
                     progress={'unit': 'updates', 'completed': updates})
