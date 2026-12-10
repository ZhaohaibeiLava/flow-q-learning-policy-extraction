"""Evaluation-only best-of-K policy for the official JAX FQL agent."""

from functools import partial

import jax
import jax.numpy as jnp

CANDIDATE_COUNTS = (1, 2, 4, 8, 16, 32)


@partial(jax.jit, static_argnames=("count",))
def score_candidates(agent, observation, seed, count):
    # Use the official actor key for the first candidate. Fold in indices so
    # larger K values extend the same noise sequence.
    actor_key, extra_key = jax.random.split(seed)
    other_keys = jax.vmap(lambda index: jax.random.fold_in(extra_key, index))(
        jnp.arange(1, count))
    keys = jnp.concatenate((actor_key[None], other_keys), axis=0)
    noises = jax.vmap(lambda key: jax.random.normal(key, (agent.config["action_dim"],)))(keys)
    observations = jnp.broadcast_to(observation, (count, *observation.shape))
    candidates = agent.network.select("actor_onestep_flow")(observations, noises)
    candidates = jnp.clip(candidates, -1, 1)
    values = agent.network.select("critic")(observations, actions=candidates)
    return candidates, values


@partial(jax.jit, static_argnames=("count", "reduction"))
def _select_action(agent, observation, seed, count, reduction):
    candidates, values = score_candidates(agent, observation, seed, count)
    scores = values.min(axis=0) if reduction == "min" else values.mean(axis=0)
    return candidates[jnp.argmax(scores)]


def sample_action(agent, observation, seed, count, *, reduction="mean"):
    """Return one action for a single state-based observation."""
    if count not in CANDIDATE_COUNTS:
        raise ValueError(f"K must be one of {CANDIDATE_COUNTS}")
    if reduction not in {"mean", "min"}:
        raise ValueError("Critic reduction must be mean or min")
    if count == 1:
        return agent.sample_actions(observation, seed=seed)
    return _select_action(agent, observation, seed, count, reduction)
