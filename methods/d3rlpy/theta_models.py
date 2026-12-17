"""Theta models as d3rlpy Q-functions and policies.

A Theta model is a whole d3rlpy module, with no head added on top: with ``get_q_values(obs)`` the
Q-function of DiscreteCQL; with ``get_action_probs(obs)`` the policy of ``cql_sac.py``.
The optimizer uses the model's ``configure_optimizer_groups`` when it has one, so a composite
model such as BlendRL keeps its per-part rates (neural expert, rules, gate).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import torch
from torch import nn
from d3rlpy.models.encoders import EncoderFactory, register_encoder_factory
from d3rlpy.models.q_functions import QFunctionFactory, register_q_func_factory
from d3rlpy.models.torch import DiscreteQFunction, DiscreteQFunctionForwarder
from d3rlpy.models.torch.q_functions.base import QFunctionOutput
from d3rlpy.models.torch.q_functions.mean_q_function import DiscreteMeanQFunctionForwarder
from d3rlpy.optimizers.optimizers import OptimizerFactory, register_optimizer_factory
from d3rlpy.serializable_config import CONFIG_STORAGE


class ModelEnvironment:
    """Describe the dataset's environment to a model: its spaces and action names, nothing to step."""

    def __init__(self, observation_shape, n_actions, name, action_meanings):
        from gymnasium import spaces
        self.observation_space = spaces.Box(-float("inf"), float("inf"), tuple(observation_shape))
        self.action_space = spaces.Discrete(n_actions)
        self.n_actions = n_actions
        self.name = name
        self._action_meanings = list(action_meanings or [])

    def reset(self):
        import numpy as np
        return np.zeros((1, *self.observation_space.shape), dtype=np.float32)

    def get_action_meanings(self):
        if len(self._action_meanings) != self.n_actions:
            raise ValueError("The environment must provide one symbolic action name per action through "
                             "env.action_meanings.")
        return list(self._action_meanings)


def build_theta_model(theta_config, theta_model, observation_shape, n_actions, env_name, action_meanings, device="cpu",
                      *, algorithm="cql", method="get_q_values"):
    from omegaconf import OmegaConf
    from src.app.api.models import build_model

    cfg = OmegaConf.create(theta_config)
    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    for key in ("name", "architecture"):
        model_cfg.pop(key, None)
    environment = ModelEnvironment(observation_shape, n_actions, env_name, action_meanings)
    model = build_model(theta_model, env=environment, device=device, cfg=cfg, **model_cfg)
    validate = getattr(model, "validate_engine_compatibility", None)
    if callable(validate):
        validate("d3rlpy", algorithm)
    if not callable(getattr(model, method, None)):
        raise ValueError(f"Model {theta_model!r} cannot be used with d3rlpy/{algorithm}: implement {method}(obs).")
    return model


def model_environment(cfg):
    """The environment's name and action names, as the experiment's env config gives them."""
    env_cfg = cfg.get("env") or {}
    meanings = [str(name) for name in (env_cfg.get("action_meanings") or [])]
    if not meanings:
        raise ValueError("A Theta model needs the environment's action names: set env.action_meanings.")
    name = env_cfg.get("symbolic_name") or str(env_cfg.get("name") or env_cfg.get("env_id")).rsplit("/", 1)[-1]
    return str(name), meanings


def optimizer_groups(model, lr, weight_decay=0.0):
    """The model's own parameter groups, or all its parameters at ``lr``."""
    configure = getattr(model, "configure_optimizer_groups", None)
    if callable(configure):
        return configure(base_lr=lr, weight_decay=weight_decay)
    return [{"params": list(model.parameters()), "lr": lr}]


class ThetaModelOutput(nn.Module):
    """The encoder slot: the Theta model's output for every action (Q-values or action probabilities)."""

    def __init__(self, model, n_actions, method="get_q_values"):
        super().__init__()
        self.model = model
        self.n_actions = n_actions
        self.method = method

    def forward(self, x):
        values = getattr(self.model, self.method)(x)
        if values.ndim != 2 or values.shape[1] != self.n_actions:
            raise ValueError(f"Model {self.method}(obs) must return [batch, number of actions] values.")
        return values


@dataclasses.dataclass()
class ThetaModelEncoderFactory(EncoderFactory):
    theta_model: str = ""
    theta_config: dict[str, Any] = dataclasses.field(default_factory=dict)
    n_actions: int = 0
    env_name: str = ""
    action_meanings: list[str] = dataclasses.field(default_factory=list)
    #: ``get_q_values`` for a Q-function, ``get_action_probs`` for a policy.
    method: str = "get_q_values"
    #: The d3rlpy-suite algorithm, for the model's own compatibility check.
    algorithm: str = "cql"

    def create(self, observation_shape):
        model = build_theta_model(self.theta_config, self.theta_model, observation_shape, self.n_actions, self.env_name,
                                  self.action_meanings, algorithm=self.algorithm, method=self.method)
        return ThetaModelOutput(model, self.n_actions, self.method)

    def create_with_action(self, observation_shape, action_size, discrete_action=False):
        raise ValueError("Theta models serve discrete Q-learning in d3rlpy-suite; continuous critics are not supported.")

    @staticmethod
    def get_type() -> str:
        return "theta_model"


class ThetaQFunction(DiscreteQFunction):
    """Q(s, ·) is the model's output itself."""

    def __init__(self, encoder):
        super().__init__()
        self._encoder = encoder

    def forward(self, x):
        return QFunctionOutput(q_value=self._encoder(x), quantiles=None, taus=None)

    @property
    def encoder(self):
        return self._encoder


@dataclasses.dataclass()
class ThetaQFunctionFactory(QFunctionFactory):
    def create_discrete(self, encoder, hidden_size, action_size) -> tuple[DiscreteQFunction, DiscreteQFunctionForwarder]:
        q_func = ThetaQFunction(encoder)
        return q_func, DiscreteMeanQFunctionForwarder(q_func, action_size)

    def create_continuous(self, encoder, hidden_size):
        raise ValueError("Theta models serve discrete Q-learning in d3rlpy-suite; continuous critics are not supported.")

    @staticmethod
    def get_type() -> str:
        return "theta_model"


def _theta_models(named_modules):
    return [module.model for _, module in named_modules if isinstance(module, ThetaModelOutput)]


@dataclasses.dataclass()
class ThetaGroupsAdamFactory(OptimizerFactory):
    """Adam over the model's own parameter groups, or all its parameters when it defines none."""

    weight_decay: float = 0.0

    def create_optimizer(self, named_modules, lr):
        named_modules = list(named_modules)
        groups = []
        for model in _theta_models(named_modules):
            groups.extend(optimizer_groups(model, lr, self.weight_decay))
        seen = {id(p) for group in groups for p in group["params"]}
        rest = [p for _, module in named_modules for p in module.parameters() if id(p) not in seen]
        rest = list({id(p): p for p in rest}.values())
        if rest:
            groups.append({"params": rest, "lr": lr})
        return torch.optim.Adam(groups, lr=lr, weight_decay=self.weight_decay)

    @staticmethod
    def get_type() -> str:
        return "theta_groups_adam"


def _register(base, register, cls):
    # The backend module may be imported more than once in a process; d3rlpy refuses repeats.
    if cls.get_type() not in CONFIG_STORAGE[base].config_list:
        register(cls)


_register(EncoderFactory, register_encoder_factory, ThetaModelEncoderFactory)
_register(QFunctionFactory, register_q_func_factory, ThetaQFunctionFactory)
_register(OptimizerFactory, register_optimizer_factory, ThetaGroupsAdamFactory)
