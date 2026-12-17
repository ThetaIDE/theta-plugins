"""Discrete CQL on SAC (``d3rlpy/cql_sac``): actor and critic trained together, offline.

This is CQL's actor-critic form (Kumar et al. 2020, CQL(H) on SAC) for discrete actions, built on
d3rlpy's own DiscreteSAC (Christodoulou 2019). Each update, on one dataset batch:

- the critic regresses on the soft value of the next state under the current actor,
  r + gamma * sum_a' pi(a'|s') (Q_targ(s', a') - temperature * log pi(a'|s')),
  plus CQL's conservative term alpha * (logsumexp_a Q(s, a) - Q(s, a_data)) for each critic;
- the actor minimizes sum_a pi(a|s) (temperature * log pi(a|s) - min_k Q_k(s, a)).

The additions to DiscreteSAC are the conservative term and the actor's form: any Theta model with
``get_action_probs(obs)`` is the whole policy, with no head of d3rlpy's on top, so the critic values
the model's own blended policy, as PPO's critic does online. The actor's optimizer keeps the model's
parameter groups (BlendRL's neural expert, rules and gate). Two options:

- ``prior``: KL regularization toward a reference policy rho (Tirumala et al. 2020; offline,
  BRAC and ABM): temperature * log pi becomes temperature * (log pi - log rho) in both the actor's
  loss and the critic's target. rho is the policy model's ``get_prior_probs(obs)`` (for BlendRL, the
  rules' advice: uniform where no clause fires) from a frozen copy taken at initialization, so the
  rules as written stay the reference while their trainable copy in the policy learns. Leaving the
  rules then costs temperature * KL(pi || rho), and the critic must show a larger advantage.
- ``actor_warmup_steps``: the critic alone trains for this many updates before the actor starts, so
  the actor does not chase a critic that holds no returns yet.
"""

from __future__ import annotations

import copy
import dataclasses
import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from d3rlpy.base import LearnableConfig, register_learnable
from d3rlpy.algos.qlearning.sac import DiscreteSAC, DiscreteSACConfig
from d3rlpy.algos.qlearning.torch.sac_impl import DiscreteSACImpl, DiscreteSACModules
from d3rlpy.models.builders import create_categorical_policy, create_discrete_q_function, create_parameter
from d3rlpy.serializable_config import CONFIG_STORAGE
from d3rlpy.models.torch import get_parameter

from .theta_models import ThetaModelEncoderFactory, ThetaModelOutput


class ThetaPolicy(nn.Module):
    """pi(.|s) is the model's action distribution itself."""

    def __init__(self, encoder: ThetaModelOutput):
        super().__init__()
        self._encoder = encoder

    def forward(self, x):
        return Categorical(probs=self._encoder(x))

    @property
    def model(self):
        return self._encoder.model


@dataclasses.dataclass(frozen=True)
class DiscreteCQLSACModules(DiscreteSACModules):
    #: The frozen reference policy; a module here is saved and loaded with the learner.
    prior: nn.Module | None = None


class DiscreteCQLSACImpl(DiscreteSACImpl):
    def __init__(self, *args, alpha: float, actor_warmup_steps: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self._alpha = alpha
        self._prior = self._modules.prior
        self._actor_warmup_steps = actor_warmup_steps

    def temperature(self):
        log_temp = self._modules.log_temp
        return 0.0 if log_temp is None else get_parameter(log_temp).exp()

    def regularizer(self, dist, obs):
        """log pi - log rho per action ([batch, actions]); log pi without a prior (SAC's entropy term)."""
        log_probs = dist.logits
        if self._prior is None:
            return log_probs
        with torch.no_grad():
            prior = self._prior.get_prior_probs(obs).clamp_min(1e-8)
        return log_probs - prior.log()

    def compute_target(self, batch):
        with torch.no_grad():
            dist = self._modules.policy(batch.next_observations)
            target = self._targ_q_func_forwarder.compute_target(batch.next_observations)
            penalty = self.temperature() * self.regularizer(dist, batch.next_observations)
            probs = dist.probs
            if target.dim() == 3:
                return (probs.unsqueeze(-1) * (target - penalty.unsqueeze(-1))).sum(dim=1)
            return (probs * (target - penalty)).sum(dim=1, keepdim=True)

    def compute_actor_loss(self, batch):
        with torch.no_grad():
            q_t = self._q_func_forwarder.compute_expected_q(batch.observations, reduction="min")
        dist = self._modules.policy(batch.observations)
        loss = {}
        if self._modules.temp_optim:
            loss.update(self.update_temp(dist))
        penalty = self.temperature() * self.regularizer(dist, batch.observations)
        loss["loss"] = (dist.probs * (penalty - q_t)).sum(dim=1).mean()
        return loss

    def inner_update(self, batch, grad_step):
        metrics = self.update_critic(batch)
        if grad_step >= self._actor_warmup_steps:
            metrics.update(self.update_actor(batch))
        if grad_step % self._target_update_interval == 0:
            self.update_target()
        return metrics

    def conservative_loss(self, batch):
        actions = batch.actions.long().view(-1, 1)
        loss = 0.0
        for q_func in self._modules.q_funcs:
            values = q_func(batch.observations).q_value
            loss = loss + (torch.logsumexp(values, dim=1, keepdim=True) - values.gather(1, actions)).mean()
        return loss

    def compute_critic_grad(self, batch):
        self._modules.critic_optim.zero_grad()
        td_loss = self.compute_critic_loss(batch, self.compute_target(batch))
        conservative_loss = self.conservative_loss(batch)
        loss = td_loss + self._alpha * conservative_loss
        loss.backward()
        return {"loss": loss, "td_loss": td_loss, "conservative_loss": conservative_loss}

    def update_critic(self, batch):
        losses = self._compute_critic_grad(batch)
        self._modules.critic_optim.step()
        return {"critic_loss": float(losses["loss"].detach()), "td_loss": float(losses["td_loss"].detach()),
                "conservative_loss": float(losses["conservative_loss"].detach())}


@dataclasses.dataclass()
class DiscreteCQLSACConfig(DiscreteSACConfig):
    """DiscreteSAC's settings, plus CQL's conservative weight ``alpha``, the rules prior and the warm-up."""

    alpha: float = 1.0
    #: Regularize toward the policy model's ``get_prior_probs`` (frozen at initialization) instead of
    #: toward maximum entropy.
    prior: bool = False
    actor_warmup_steps: int = 0

    def create(self, device=False, enable_ddp=False):
        return DiscreteCQLSAC(self, device, enable_ddp)

    @staticmethod
    def get_type() -> str:
        return "discrete_cql_sac"


class DiscreteCQLSAC(DiscreteSAC):
    def inner_create_impl(self, observation_shape, action_size):
        config = self._config
        if config.alpha < 0:
            raise ValueError("alpha must be nonnegative.")
        if config.actor_warmup_steps < 0:
            raise ValueError("actor_warmup_steps must be nonnegative.")
        q_funcs, q_func_forwarder = create_discrete_q_function(
            observation_shape, action_size, config.critic_encoder_factory, config.q_func_factory,
            n_ensembles=config.n_critics, device=self._device, enable_ddp=self._enable_ddp)
        targ_q_funcs, targ_q_func_forwarder = create_discrete_q_function(
            observation_shape, action_size, config.critic_encoder_factory, config.q_func_factory,
            n_ensembles=config.n_critics, device=self._device, enable_ddp=self._enable_ddp)
        if isinstance(config.actor_encoder_factory, ThetaModelEncoderFactory):
            policy = ThetaPolicy(config.actor_encoder_factory.create(observation_shape))
        else:
            policy = create_categorical_policy(observation_shape, action_size, config.actor_encoder_factory,
                                               device=self._device, enable_ddp=self._enable_ddp)
        prior = None
        if config.prior:
            if not isinstance(policy, ThetaPolicy) or not callable(getattr(policy.model, "get_prior_probs", None)):
                raise ValueError("prior needs a policy model with get_prior_probs(obs), such as blendrl_bets.")
            if config.temp_learning_rate > 0:
                raise ValueError("Temperature tuning targets an entropy; with a prior, fix the temperature "
                                 "(temp_learning_rate: 0).")
            if config.initial_temperature <= 0:
                raise ValueError("A prior needs initial_temperature > 0, its weight.")
            prior = copy.deepcopy(policy.model).eval()
            prior.requires_grad_(False)
        log_temp = (create_parameter((1, 1), math.log(config.initial_temperature), device=self._device,
                                     enable_ddp=self._enable_ddp) if config.initial_temperature > 0 else None)
        temp_optim = None
        if config.temp_learning_rate > 0:
            if log_temp is None:
                raise ValueError("Tuning the temperature needs initial_temperature > 0.")
            temp_optim = config.temp_optim_factory.create(log_temp.named_modules(), lr=config.temp_learning_rate,
                                                          compiled=self.compiled)
        modules = DiscreteCQLSACModules(
            policy=policy, q_funcs=q_funcs, targ_q_funcs=targ_q_funcs, log_temp=log_temp,
            actor_optim=config.actor_optim_factory.create(policy.named_modules(), lr=config.actor_learning_rate,
                                                          compiled=self.compiled),
            critic_optim=config.critic_optim_factory.create(q_funcs.named_modules(), lr=config.critic_learning_rate,
                                                            compiled=self.compiled),
            temp_optim=temp_optim, prior=prior)
        self._impl = DiscreteCQLSACImpl(
            observation_shape=observation_shape, action_size=action_size, modules=modules,
            q_func_forwarder=q_func_forwarder, targ_q_func_forwarder=targ_q_func_forwarder,
            target_update_interval=config.target_update_interval, gamma=config.gamma, compiled=self.compiled,
            device=self._device, alpha=config.alpha, actor_warmup_steps=config.actor_warmup_steps)


def policy_model(learner):
    """The Theta model that is the learner's policy."""
    policy = learner.impl.policy
    if not isinstance(policy, ThetaPolicy):
        raise ValueError("This learner's policy is not a Theta model.")
    return policy.model


def model_diagnostics(model, observations, rng, samples=4096):
    """The model's own scalar monitoring on a sample of dataset states, when it reports any."""
    collect = getattr(model, "collect_monitoring", None)
    if not callable(collect):
        return {}
    index = rng.choice(len(observations), size=min(samples, len(observations)), replace=False)
    with torch.no_grad():
        metrics, _ = collect(torch.as_tensor(observations[index], dtype=torch.float32))
    return {key: float(value) for key, value in metrics.items()
            if isinstance(value, (int, float, np.floating)) and np.isfinite(value)}


# The backend module may be imported more than once in a process; d3rlpy refuses repeats.
if DiscreteCQLSACConfig.get_type() not in CONFIG_STORAGE[LearnableConfig].config_list:
    register_learnable(DiscreteCQLSACConfig)
