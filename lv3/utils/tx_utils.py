import fnmatch
from typing import Any, Callable, Optional, Union, NamedTuple

import flax
import jax
import jax.numpy as jnp
import optax


class GradientTransformationWithSchedules(NamedTuple):
    """Additionally keeps track of schedules (e.g. learning rate, weight decay) for easy logging and access."""

    init: optax.TransformInitFn
    update: optax.TransformUpdateFn
    schedules: dict[str, optax.Schedule]


def weight_decay_mask(
    params, skip_patterns=(), include_patterns=("*kernel*",), verbose=False
):
    """Returns a mask for weight decay, excluding biases and LayerNorm parameters."""
    assert isinstance(skip_patterns, tuple) and isinstance(include_patterns, tuple)
    any_match = lambda x, patterns: any(
        fnmatch.fnmatch(x, pattern) for pattern in patterns
    )

    def _mask(path, _):
        path = "/".join(path)
        return any_match(path, include_patterns) and not any_match(path, skip_patterns)

    mask = flax.traverse_util.path_aware_map(_mask, params)
    if verbose:
        print(
            flax.core.pretty_repr(jax.tree.map(lambda x, m: (x.shape, m), params, mask))
        )
    return mask


def default_tx(
    *,
    max_steps: int,
    warmup_steps: int,
    peak_lr: float,
    weight_decay: float,
    max_grad_norm: float | None,
    b2: float = 0.999,
    end_value: float = 0,
):
    lr_schedule = optax.warmup_cosine_decay_schedule(
        init_value=0,
        peak_value=peak_lr,
        end_value=end_value,
        warmup_steps=warmup_steps,
        decay_steps=max_steps,
    )
    tx = optax.adamw(
        learning_rate=lr_schedule,
        b2=b2,
        weight_decay=weight_decay,
        mu_dtype="bfloat16",
        mask=weight_decay_mask,
    )
    if max_grad_norm is not None:
        tx = optax.chain(optax.clip_by_global_norm(max_grad_norm), tx)
    return GradientTransformationWithSchedules(tx.init, tx.update, {"lr": lr_schedule})
