"""d3rlpy method backend, execution contract v1.

The learner trains on a ``theta.transitions/v1`` dataset. When the experiment defines an
evaluation (``eval_episodes`` and its environment), each evaluation point ``k`` (every
``eval_freq_steps`` transitions of the dataset, then the whole dataset) trains a fresh learner,
seeded alike, on the first ``k`` transitions the producer experienced, and evaluates it in the
experiment's environment through Theta's environment evaluator. Point 0 evaluates the untrained
learner. Each point's learner therefore has seen exactly ``k`` transitions, the same amount an
online run had seen when it evaluated at ``k``.
"""


def create_encoder(cfg):
    from d3rlpy.models.encoders import VectorEncoderFactory
    return VectorEncoderFactory(hidden_units=list(cfg.get("hidden_units", [256, 256])),
                                activation=str(cfg.get("activation", "relu")))


def evaluation_points(cfg, transitions):
    """The dataset sizes the run evaluates at; [transitions] alone without an evaluation."""
    if not int(cfg.get("eval_episodes") or 0):
        return [transitions]
    frequency = cfg.get("eval_freq_steps")
    if frequency is None:
        return [0, transitions]
    if isinstance(frequency, bool) or not isinstance(frequency, int) or frequency < 1:
        raise ValueError("eval_freq_steps must be a positive integer number of dataset transitions")
    return [0] + list(range(frequency, transitions, frequency)) + [transitions]


def mdp_dataset(reader, *, action_size=None):
    import numpy as np
    from d3rlpy.constants import ActionSpace
    from d3rlpy.dataset import Episode, InfiniteBuffer, ReplayBuffer

    observations = reader.obs.cpu().numpy().astype(np.float32)
    actions = reader.actions.cpu().numpy()
    discrete = np.issubdtype(actions.dtype, np.integer)
    if discrete:
        actions = actions.reshape(-1, 1)
    rewards = reader.rewards.cpu().numpy().reshape(-1, 1)
    terminals = reader.terminals.cpu().numpy().reshape(-1)
    timeouts = reader.timeouts.cpu().numpy().reshape(-1)
    next_observations = reader.next_obs.cpu().numpy()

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
    selected = selected_capability('model', model.get('architecture'), paths=context.workspace)
    if selected is None or selected.metadata.get('backend') != 'd3rlpy':
        raise ValueError("d3rlpy-suite requires an explicit d3rlpy encoder model, e.g. d3rlpy/vector")
    encoder = selected.load()(model)
    reader = TransitionReader(cfg.dataset_path)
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
    names = {('bc', True): 'DiscreteBCConfig', ('bc', False): 'BCConfig',
             ('cql', True): 'DiscreteCQLConfig', ('cql', False): 'CQLConfig',
             ('iql', False): 'IQLConfig', ('td3_bc', False): 'TD3PlusBCConfig'}
    name = names.get((algorithm, discrete))
    if name is None:
        raise ValueError(f'd3rlpy/{algorithm} does not support this action space')
    config_cls = getattr(d3rlpy.algos, name)
    fields = inspect.signature(config_cls).parameters
    options = {key: value for key, value in agent.items() if key in fields}
    options.update(batch_size=int(agent.get('batch_size', 256)))
    rate = float(agent.get('learning_rate', 3e-4))
    for key in ('learning_rate', 'actor_learning_rate', 'critic_learning_rate'):
        if key in fields:
            options[key] = rate
    for key in ('encoder_factory', 'actor_encoder_factory', 'critic_encoder_factory'):
        if key in fields:
            options[key] = encoder
    budget = int(cfg.get('n_steps', agent.get('n_steps', 50000)))
    interval = int(agent.get('n_steps_per_epoch', min(1000, budget)))
    if budget < 1 or interval < 1 or budget % interval:
        raise ValueError('n_steps must be positive and divisible by positive n_steps_per_epoch')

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
            else:
                dataset = (full if size == count else
                           mdp_dataset(reader.prefix(size), action_size=full.dataset_info.action_size)[0])
                for epoch, losses in learner.fitter(dataset, n_steps=budget, n_steps_per_epoch=interval,
                                                    show_progress=False, callback=step_callback,
                                                    with_timestamp=False, save_interval=budget + 1,
                                                    logger_adapter=d3rlpy.logging.NoopAdapterFactory()):
                    metrics = {f'train/{key}': float(value) for key, value in losses.items()}
                    log.log(metrics, step=updates + epoch * interval, transitions=size)
                updates += budget
                context.report_progress('updates', updates)
            if evaluator is not None:
                policy = learner
                rewards.append(evaluator.evaluate(lambda obs: policy.predict(np.asarray(obs)[None])[0],
                                                  step=updates, transitions=size))
        # The saved bundle is the learner trained on the whole dataset.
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
    definitions = {key: {"meaning": "d3rlpy training epoch mean " + key, "direction": "minimize"} for key in metrics}
    if rewards:
        metrics["eval/reward"] = rewards[-1]
        definitions["eval/reward"] = {"direction": "maximize",
                                      "meaning": "Mean greedy episodic return of the learner trained on the whole dataset"}
    return RunResult(metrics=metrics, metric_definitions=definitions,
                     artifacts=[{'path': str(context.artifacts / 'latest_model.d3'), 'kind': 'checkpoint',
                                 'format': 'd3rlpy.d3'}],
                     progress={'unit': 'updates', 'completed': updates})
