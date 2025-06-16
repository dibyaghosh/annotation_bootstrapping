import collections
from typing import Any, Dict, Protocol, Tuple

import jax
import jax.numpy as jnp
from icecream import ic
from jaxtyping import Array, Float, Int, PRNGKeyArray

Cache = Dict[str, Any]


class Decoder(Protocol):
    def prefill_cache(
        self,
        encoder_states: Float[Array, "b li d"],
        input_ids: Int[Array, "b lt"],
        prefix_mask: Float[Array, "b lt"],
        attention_mask: Float[Array, "b lt"],
        max_decode_len: int,
    ) -> tuple[Float[Array, "b ? d"], Cache]:
        logits = ...
        cache = ...
        return logits, cache

    def next_token(
        self, input_ids: Int[Array, "b 1"], cache: Cache
    ) -> tuple[Float[Array, "b 1 d"], Cache]:
        logits = ...
        cache = ...
        return logits, cache


def decode(
    prefill_cache_fn: callable,
    next_token_fn: callable,
    encoder_states: Float[Array, "b li d"],
    input_ids: Int[Array, "b lt"],
    prefix_mask: Float[Array, "b lt"],
    attention_mask: Float[Array, "b lt"],
    max_decode_len,
    key: PRNGKeyArray,
):
    """Sample token continuations to the input sequences. Assumes right-aligned input!!!"""
    # Prefill the model cache and generate logits for first token.
    init_logits, cache = prefill_cache_fn(
        encoder_states=encoder_states,
        input_ids=input_ids,
        prefix_mask=prefix_mask,
        attention_mask=attention_mask,
        max_decode_len=max_decode_len,
    )
    init_token = jax.random.categorical(key, init_logits[:, -1:])

    def loop(carry, key: PRNGKeyArray):
        last_sampled_token, cache = carry
        ic(last_sampled_token.shape)
        logits, new_cache = next_token_fn(last_sampled_token, cache)
        next_token = jax.random.categorical(key, logits)

        return (next_token, new_cache), (next_token, logits)

    _, (sampled_tokens, model_logits) = jax.lax.scan(
        loop, (init_token, cache), jax.random.split(key, max_decode_len)
    )
    sampled_tokens = jnp.concatenate([init_token[None, :], sampled_tokens], axis=0)
    sampled_logits = jnp.concatenate([init_logits[None, :, -1:], model_logits], axis=0)
    sampled_tokens = jnp.swapaxes(jnp.squeeze(sampled_tokens, axis=2), 0, 1)
    sampled_logits = jnp.swapaxes(jnp.squeeze(sampled_logits, axis=2), 0, 1)

    return sampled_tokens, sampled_logits


def decode_infill(
    prefill_cache_fn: callable,
    next_token_fn: callable,
    encoder_states: Float[Array, "b li d"],
    input_ids: Int[Array, "b lt"],
    prefix_mask: Float[Array, "b lt"],
    attention_mask: Float[Array, "b lt"],
    min_prefix_len: int = 1,
    *,
    key: PRNGKeyArray,
):
    """Sample token continuations to the input sequences."""
    # Prefill the model cache and generate logits for first token.
    max_decode_len = input_ids.shape[1] - min_prefix_len - 1
    init_logits, cache = prefill_cache_fn(
        encoder_states=encoder_states,
        input_ids=input_ids[:, :min_prefix_len],
        prefix_mask=prefix_mask[:, :min_prefix_len],
        attention_mask=attention_mask[:, :min_prefix_len],
        max_decode_len=max_decode_len,
    )
    init_token = jax.random.categorical(key, init_logits[:, -1:])

    init_token = jnp.where(
        prefix_mask[:, min_prefix_len][:, None],
        input_ids[:, min_prefix_len][:, None],
        init_token,
    )

    def loop(carry, inputs):
        key, prefix_mask, existing_token = (
            inputs["key"],
            inputs["prefix_mask"],
            inputs["existing_token"],
        )  # prefix mask and existing token is [b 1]
        last_sampled_token, cache = carry
        logits, new_cache = next_token_fn(last_sampled_token, cache)
        next_token = jax.random.categorical(key, logits)
        next_token = jnp.where(prefix_mask, existing_token, next_token)

        return (next_token, new_cache), (next_token, logits)

    def _to_scan_shape(x: Float[Array, "b l ..."]) -> Float[Array, "l b 1 ..."]:
        return jnp.swapaxes(x, 0, 1)[:, :, None]

    def _from_scan_shape(x: Float[Array, "l b 1 ..."]) -> Float[Array, "b l ..."]:
        return jnp.swapaxes(jnp.squeeze(x, axis=2), 0, 1)

    inputs = {
        "key": jax.random.split(key, max_decode_len),
        "prefix_mask": _to_scan_shape(prefix_mask[:, min_prefix_len + 1 :]),
        "existing_token": _to_scan_shape(input_ids[:, min_prefix_len + 1 :]),
    }

    _, (sampled_tokens, sampled_logits) = jax.lax.scan(
        loop, (init_token, cache), inputs
    )
    sampled_tokens = _from_scan_shape(sampled_tokens)
    sampled_logits = _from_scan_shape(sampled_logits)

    sampled_tokens = jnp.concatenate(
        [input_ids[:, 1:min_prefix_len], init_token, sampled_tokens], axis=1
    )
    sampled_logits = jnp.concatenate([init_logits, sampled_logits], axis=1)

    return sampled_tokens, sampled_logits
