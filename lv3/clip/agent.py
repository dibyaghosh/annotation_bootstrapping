from typing import TypedDict, Annotated, Optional, Literal

import flax
import flax.linen as nn
import flax.struct
import jax
import jax.numpy as jnp
import optax
import math

from lv3 import core, models, serialization
from functools import partial
from jaxtyping import Array, Int, Float
from absl import logging


class Text(TypedDict):
    input_ids: Int[Array, "b l"]


class ClipBatch(TypedDict):
    image: Int[Array, "b h w c"]
    text: Text


class ClipHead(nn.Module):
    hidden_dims: tuple[int]

    @nn.compact
    def __call__(self, x: Float[Array, "b d"], train=True, **kwargs):
        for hidden_dim in self.hidden_dims[:-1]:
            x = nn.Dense(hidden_dim)(x)
            x = nn.LayerNorm()(x)
            x = nn.relu(x)
        x = nn.Dense(self.hidden_dims[-1])(x)
        return x


def normalize(x):
    return x / optax.safe_norm(x, 1e-6, axis=-1, keepdims=True)


class ExportableZShotEncoder(core.ExportableEncoder):
    image_apply_kwargs: dict = flax.struct.field(
        pytree_node=False, default_factory=dict
    )
    text_apply_kwargs: dict = flax.struct.field(pytree_node=False, default_factory=dict)

    def image_features(self, images: Int[Array, "b h w c"]):
        return self.module.apply(
            {"params": self.params}, images, **self.image_apply_kwargs
        )

    def text_features(self, text: Text):
        if isinstance(text, jax.Array):
            text = {"input_ids": text}
        return self.module.apply(
            {"params": self.params}, text, **self.text_apply_kwargs
        )

    def similarities(self, images: Int[Array, "b h w c"], text: Int[Array, "n l"]):
        phi = self.image_features(images)
        psi = self.text_features(text)
        return phi @ psi.T


def pool(
    x: Float[Array, "... l d"],
    attention_mask: Int[Array, "... l"],
    pool_type: Literal["gap", "cls", "final"],
):
    if pool_type == "gap":
        attention_mask = attention_mask[..., None]
        x = jnp.where(attention_mask, x, 0)  # Mask out padding tokens
        x = x.mean(axis=-2) / attention_mask.mean(axis=-2)
    elif pool_type == "cls":
        assert attention_mask.ndim == 2, (
            "Haven't implemented this yet for arbitrary dims"
        )
        first = attention_mask.argmax(axis=1)
        return x[jnp.arange(x.shape[0]), first, :]
    elif pool_type == "final":
        assert attention_mask.ndim == 2, (
            "Haven't implemented this yet for arbitrary dims"
        )
        last = attention_mask.shape[1] - 1 - jnp.argmax(attention_mask[:, ::-1], axis=1)
        return x[jnp.arange(x.shape[0]), last, :]
    else:
        raise ValueError(f"Invalid pool type: {pool_type}")
    return x


class ContrastiveImageTextModel(nn.Module):
    backbone: nn.Module
    text_backbone: nn.Module
    image_pooling: Literal["gap", "cls", "final"]
    text_pooling: Literal["gap", "cls", "final"]
    projection_head: ClipHead
    text_projection_head: ClipHead
    scaling_init: float = 1 / 0.07
    bias_init: float = 0.0

    def setup(self):
        self.t = jnp.exp(
            self.param(
                "logt", nn.initializers.constant(math.log(self.scaling_init)), tuple()
            )
        )
        self.b = self.param("bias", nn.initializers.constant(self.bias_init), tuple())

    def image_features(self, images, train, **kwargs):
        tokens = self.backbone(images, train=train, **kwargs)
        phi = pool(
            tokens, jnp.ones_like(tokens[..., 0], dtype=jnp.int32), self.image_pooling
        )
        return normalize(self.projection_head(phi, train=train))

    def text_features(self, text: Text, train):
        attention_mask = text.get("attention_mask", jnp.ones_like(text["input_ids"]))
        tokens = self.text_backbone(text, train=train)
        psi = pool(tokens, attention_mask, self.text_pooling)
        return normalize(self.text_projection_head(psi, train=train))

    def __call__(self, images, text, train: bool, **kwargs):
        out = {"t": self.t, "b": self.b}
        if images is not None:
            out["image"] = self.image_features(images, train=train, **kwargs)
        if text is not None:
            out["text"] = self.text_features(text, train=train, **kwargs)
        return out

    def scaled_text_features(self, text: Text, train):
        # Hack needed for lv2 probe
        return self.text_features(text, train) * self.t

    def similarities(self, images: Int[Array, "b h w c"], text: Text, train: bool):
        out = self(images, text, train=train)
        return out["image"] @ out["text"].T * out["t"] + out["b"]


class Agent(core.BaseAgent):
    model: Annotated[core.TrainState, models.ImageModel]

    @staticmethod
    def _loss_fn(logits: Float[Array, "b b"]):
        # Factoring this out so that it can be used by other agents
        # such as those in clip_ssl/
        labels = jnp.eye(logits.shape[-1])
        image_text_loss = optax.softmax_cross_entropy(
            logits=logits, labels=labels
        ).mean()
        text_image_loss = optax.softmax_cross_entropy(
            logits=logits.T, labels=labels.T
        ).mean()

        image_text_accuracy = jnp.mean(
            jnp.argmax(logits, axis=-1) == jnp.argmax(labels, axis=-1)
        )
        text_image_accuracy = jnp.mean(
            jnp.argmax(logits.T, axis=-1) == jnp.argmax(labels.T, axis=-1)
        )
        loss = (image_text_loss + text_image_loss) / 2
        return loss, {
            "loss": loss,
            "image_text_loss": image_text_loss,
            "text_image_loss": text_image_loss,
            "image_text_accuracy": image_text_accuracy,
            "text_image_accuracy": text_image_accuracy,
            "max_logits": jnp.max(logits, axis=-1).mean(),
        }

    def loss_fn(
        agent: "Agent",
        batch: ClipBatch,
        params: dict,
        *,
        train: bool = True,
        key: jax.random.PRNGKey,
    ) -> tuple[Float[Array, ""], dict[str, Float[Array, ""]]]:
        out = agent.model(
            images=batch["image"],
            text=batch["text"],
            train=train,
            params=params,
            rngs={"dropout": key},
        )
        logits = out["image"] @ out["text"].T * out["t"]
        loss, info = agent._loss_fn(logits)
        info.update({"t": out["t"], "b": out["b"]})
        return loss, info

    @property
    def encoder(self) -> core.ExportableEncoder:
        return ExportableZShotEncoder.create_from_state(
            self.model,
            apply_kwargs={"method": "backbone", "train": False},
            pooling_type="cls",
            image_apply_kwargs={"train": False, "method": "image_features"},
            # We need to scale the text features by t to make sure logits are correctly scaled
            text_apply_kwargs={"train": False, "method": "scaled_text_features"},
        )

    @property
    def representations(self):
        return {
            "token": self.representation,
            "zero_shot": self.zero_shot_representation,
        }

    @property
    def zero_shot_representation(self):
        from lv2.probe.core import ZeroShotRepresentation

        def image_fn(images, params):
            return self.encoder.replace(params=params).image_features(images)

        def text_fn(text, params):
            return self.encoder.replace(params=params).text_features(text)

        return ZeroShotRepresentation(
            image_fn=image_fn, text_fn=text_fn, params=self.model.params
        )


def create_learner(
    model: ContrastiveImageTextModel,
    tx_factory: callable,
    *,
    sharding,
    num_steps: int,
    verbose: bool = False,
    debug: bool = False,
):
    tx = serialization.wrap(tx_factory)(max_steps=num_steps)

    @partial(jax.jit, out_shardings=sharding)
    def init():
        inputs = {
            "images": jnp.zeros((1, 224, 224, 3), jnp.uint8),
            "text": {"input_ids": jnp.zeros((1, 1), jnp.int32)},
            "train": False,
        }
        if verbose:
            tabulate_fn = nn.tabulate(model, jax.random.PRNGKey(0), depth=2)
            print(tabulate_fn(**inputs))

        params = model.init(jax.random.PRNGKey(0), **inputs)["params"]
        train_state = core.TrainState.create(
            model_def=model, params=params, tx=tx, key=jax.random.PRNGKey(0)
        )
        return Agent(train_state)

    return init()
