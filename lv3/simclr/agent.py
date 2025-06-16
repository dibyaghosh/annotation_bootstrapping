from collections import defaultdict
from functools import partial
from typing import Annotated, Callable, NotRequired, Optional, TypedDict

import flax
import flax.linen as nn
import flax.struct
import jax
import jax.numpy as jnp
import optax
from einops import rearrange
from jaxtyping import Array, Float, Int

import lv3.core
import lv3.models
from lv3 import serialization
import logging
from icecream import ic
import dataclasses
import math

from lv3.dino import agent as dino_agent


def normalize(x):
    return x / optax.safe_norm(x, 1e-6, axis=-1, keepdims=True)


class SimCLRBatch(TypedDict):
    views: Float[Array, "b n_views h w c"]


class SimCLRHead(nn.Module):
    n_layers: int = 3
    hidden_dim: int = 2048
    bottleneck_dim: int = 128
    pool_type: str = "cls"

    @nn.compact
    def __call__(self, tokens: Float[Array, "... l d"], train: bool = True):
        *batch_dims, l, d = tokens.shape
        tokens = tokens.reshape(-1, l, d)

        if self.pool_type == "cls":
            if (l - 1) != int(math.sqrt(l - 1)) ** 2:
                logging.error(
                    f"This implementation uses a CLS token. Received token shape {tokens.shape}, are you sure it has a CLS token?"
                )
            x = tokens[:, 0, :]
        elif self.pool_type == "gap":
            x = tokens.mean(axis=1)
        else:
            raise ValueError(f"Invalid pool type: {self.pool_type}")

        kernel_init = nn.initializers.truncated_normal(0.02)
        for _ in range(self.n_layers - 1):
            x = nn.Dense(self.hidden_dim, kernel_init=kernel_init)(x)
            x = nn.gelu(x, approximate=False)
        x = nn.Dense(self.bottleneck_dim, kernel_init=kernel_init, use_bias=False)(x)
        x = normalize(x)
        return x.reshape(*batch_dims, *x.shape[1:])


class SimCLRAgent(lv3.core.BaseAgent):
    model: Annotated[lv3.core.TrainState, lv3.models.ImageModel]
    temp: float = flax.struct.field(pytree_node=False)

    @staticmethod
    def _loss_fn(
        all_reprs: Float[Array, "b n d"],
        temp: float,
    ):
        # Factoring this out into a separate function makes it easier to use
        # in other agents like clip_simclr_agent.py

        b, n_views, _ = all_reprs.shape
        all_reprs = all_reprs / optax.safe_norm(all_reprs, 1e-6, axis=-1, keepdims=True)
        all_reprs = rearrange(all_reprs, "b n d -> (b n) d", b=b, n=n_views)

        image_idxs = jnp.arange(b * n_views) // n_views
        targets = image_idxs[:, None] == image_idxs[None, :]
        mask = jnp.eye(b * n_views, dtype=jnp.bool_)
        targets = targets & ~mask

        logits = all_reprs @ all_reprs.T / temp
        logits = jnp.where(mask, -jnp.inf, logits)

        def accuracy(logits, targets):
            max_nontarget = jnp.where(targets, -jnp.inf, logits).max(axis=-1)
            return (logits > max_nontarget).mean() / targets.mean()

        loss = optax.safe_softmax_cross_entropy(
            logits, targets.astype(jnp.float32)
        ).mean()
        accuracy = accuracy(logits, targets)

        return loss, {
            "loss": loss,
            "simclr_accuracy": accuracy,
            "accuracy": accuracy,
            "avg_logits": jnp.where(mask, 0.0, logits).mean() / (~mask).mean(),
            "max_neg_logits": jnp.where(~targets, logits, -jnp.inf).max(-1).mean(),
            "avg_pos_logits": (logits * targets).mean() / targets.mean(),
        }

    def loss_fn(
        agent: "SimCLRAgent",
        batch: SimCLRBatch | dino_agent.DinoBatch,
        params: dict,
        *,
        train: bool,
        key: jax.random.PRNGKey,
    ):
        def get_repr(images, params: dict, train: bool):
            return agent.model(
                images=images,
                train=train,
                params=params,
                rngs={"dropout": key},
            )

        if "global_views" in batch:
            list_of_images = [batch["global_views"], batch["local_views"]]
        else:
            list_of_images = [batch["views"]]

        all_reprs = jnp.concatenate(
            [get_repr(image, params, train=True) for image in list_of_images], axis=1
        )
        return agent._loss_fn(all_reprs, agent.temp)

    @property
    def encoder(self) -> lv3.core.ExportableEncoder:
        return lv3.core.ExportableEncoder.create_from_state(
            self.model,
            apply_kwargs={"train": False},
            pooling_type="cls",
            submodule="backbone",
        )


def create_learner(
    model: lv3.models.ImageModel,
    batch_size: int,
    temp: float,
    optimizer: callable,
    *,
    sharding,
    num_steps: int,
    verbose: bool = False,
    debug: bool = False,
):
    assert batch_size is not None, (
        "Don't forget to manually set batch_size in agent to correctly set epoch lengths!"
    )

    # Optax optimizer needs to be serialized correctly
    tx = serialization.wrap(optimizer)(max_steps=num_steps, batch_size=batch_size)

    @partial(jax.jit, out_shardings=sharding)
    def init():
        inputs = {"images": jnp.zeros((1, 224, 224, 3), jnp.uint8), "train": False}
        if verbose:
            tabulate_fn = nn.tabulate(model, jax.random.PRNGKey(0), depth=2)
            print(tabulate_fn(**inputs))
        params = model.init(jax.random.PRNGKey(0), **inputs)["params"]
        train_state = lv3.core.TrainState.create(
            model_def=model, params=params, tx=tx, key=jax.random.PRNGKey(0)
        )
        return SimCLRAgent(model=train_state, temp=temp)

    return init()


@lv3.serialization.to_mlc_wrapper
def get_config(vit_version: str = "torch"):
    from ml_collections.config_dict import placeholder
    from lv3.models import big_vision_vit
    from lv3.models import torch_vit

    if vit_version == "big_vision":
        encoder = big_vision_vit.ViTEncoder(
            variant="S/16",
            kwargs={"posemb": "sincos2d", "num_cls_tokens": 1, "drop_path": 0.1},
        )
    else:
        encoder = torch_vit.DinoViT("S/16", kwargs={"drop_path_rate": 0.1})

    model = lv3.models.ImageModel(backbone=encoder, head=SimCLRHead())
    return partial(
        create_learner,
        batch_size=placeholder(int),
        model=model,
        temp=0.1,
        optimizer=partial(
            dino_agent.dino_optimizer,
            config=dino_agent.DinoOptimizerConfig(
                freeze_last_layer=None, base_learning_rate=None, learning_rate=1e-3
            ),
        ),
    )
