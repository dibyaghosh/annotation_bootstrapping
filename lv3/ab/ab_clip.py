import math
from functools import partial
from typing import Annotated, TypedDict

import flax.linen as nn
import jax
import jax.numpy as jnp
import lv3.ab.utils as ab_utils
import optax
from absl import logging
from jaxtyping import Array, Float, Int
from lv3 import core, serialization
from lv3.clip import agent as clip_agent


class MultiViewBatch(TypedDict):
    views: Float[Array, "b n_views h w c"]
    bboxes: Float[Array, "b n_views 4"]


class ABCLIPBatch(TypedDict):
    clip: clip_agent.ClipBatch
    ab: MultiViewBatch


class ABCLIPModel(clip_agent.ContrastiveImageTextModel):
    # Additional MAE specific fields
    ab_decoder: ab_utils.ABDecoder = None
    ab_projection_head: nn.Module = None
    ab_text_projection_head: nn.Module = None

    def setup(self):
        super().setup()
        self.ab_t = jnp.exp(
            self.param(
                "logt_ab",
                nn.initializers.constant(math.log(self.scaling_init)),
                tuple(),
            )
        )
        self.ab_b = self.param(
            "bias_ab", nn.initializers.constant(self.bias_init), tuple()
        )

    def ab_image_features(
        self,
        images: Int[Array, "... h w c"],
        action_descriptions: Int[Array, "... n_actions action_length"],
        train: bool,
        **kwargs,
    ):
        tokens = self.backbone(images, train=train, **kwargs)
        action_tokens = self.ab_decoder(
            image_tokens=tokens,
            action_descriptions=action_descriptions,
            train=train,
        )
        phi = clip_agent.pool(
            action_tokens,
            jnp.ones_like(action_tokens[..., 0], dtype=jnp.int32),
            "gap",
        )
        ab_image_features = clip_agent.normalize(
            self.ab_projection_head(phi, train=train)
        )
        return ab_image_features

    def ab_text_features(self, text: clip_agent.Text, train):  #
        attention_mask = text.get("attention_mask", jnp.ones_like(text["input_ids"]))
        tokens = self.text_backbone(text, train=train)
        psi = clip_agent.pool(tokens, attention_mask, self.text_pooling)
        ab_text_features = clip_agent.normalize(
            self.ab_text_projection_head(psi, train=train)
        )
        return ab_text_features

    def run_ab(
        self,
        images: Float[Array, "... h w c"],
        action_descriptions: Int[Array, "... n_actions action_length"],
        text: clip_agent.Text,
        train: bool,
    ):
        out = {"t": self.ab_t, "b": self.ab_b}
        out["image"] = self.ab_image_features(images, action_descriptions, train)
        out["text"] = self.ab_text_features(text, train)
        return out


class Agent(clip_agent.Agent):
    model: Annotated[core.TrainState, ABCLIPModel]
    ema_params: dict
    loss_ratio: float
    tau: float

    def clip_loss_fn(
        agent: "Agent",
        batch: clip_agent.ClipBatch,
        params: dict,
        *,
        train: bool = True,
        key: jax.random.PRNGKey,
    ) -> tuple[Float[Array, ""], dict[str, Float[Array, ""]]]:
        return super().loss_fn(batch, params, train=train, key=key)

    def ab_loss_fn(
        agent: "Agent",
        batch: MultiViewBatch,
        text: clip_agent.Text,
        params: dict,
        *,
        train: bool = True,
        key: jax.random.PRNGKey,
    ) -> tuple[Float[Array, ""], dict[str, Float[Array, ""]]]:
        ema_reward_out = agent.model(
            images=batch["views"],
            text=text,
            train=False,
            params=agent.ema_params,
        )
        target_reward_logits = (
            ema_reward_out["image"] @ ema_reward_out["text"].T * ema_reward_out["t"]
            + ema_reward_out["b"]
        )
        print(f"{target_reward_logits.shape=}")  # (b, n_views, num_annotations)

        action_descriptions_tokenized = ab_utils.get_pairwise_actions(batch["bboxes"])
        ema_ab_out = agent.model(
            images=batch["views"],
            action_descriptions=action_descriptions_tokenized,
            text=text,
            train=False,
            params=agent.ema_params,
        )  # JAX will optimize this + ema_reward_out together to only do one forward pass

        target_ab_logits = (
            ema_ab_out["image"] @ ema_ab_out["text"].T * ema_ab_out["t"]
            + ema_ab_out["b"]
        )

        out = agent.model.run_ab(
            images=batch["views"],
            action_descriptions=action_descriptions_tokenized,
            text=text,
            train=train,
            params=params,
            rngs={"dropout": key},
        )
        logits = out["image"] @ out["text"].T * out["t"] + out["b"]
        print(f"{logits.shape=}")  # (b, n_views, n_views, num_annotations)
        loss, info = ab_utils.loss_fn(
            q_logits=logits,
            r_logits=target_reward_logits,
            target_q_logits=target_ab_logits,
        )
        return loss, {
            **info,
            "ab_t": out["t"],
            "ab_b": out["b"],
        }

    def loss_fn(
        agent: "Agent",
        batch: ABCLIPBatch,
        params: dict,
        *,
        train: bool = True,
        key: jax.random.PRNGKey,
    ) -> tuple[Float[Array, "..."], dict[str, Float[Array, "..."]]]:
        clip_loss, clip_info = agent.clip_loss_fn(
            batch["clip"], params, train=train, key=key
        )
        ab_loss, ab_info = agent.ab_loss_fn(
            batch["ab"], batch["clip"]["text"], params, train=train, key=key
        )
        loss = clip_loss + agent.loss_ratio * ab_loss
        info = {"clip": clip_info, "ab": ab_info}
        info["loss_ratio"] = agent.loss_ratio
        return loss, info

    def update(
        agent: "Agent",
        batch: ABCLIPBatch,
        train: bool = True,
        in_shard_map=False,
    ):
        agent, info = clip_agent.Agent.update(
            agent, batch=batch, train=train, in_shard_map=in_shard_map
        )
        tau = agent.tau
        new_ema_params = optax.incremental_update(
            agent.model.params, agent.ema_params, tau
        )
        info["tau"] = tau
        return (agent.replace(ema_params=new_ema_params), info)


def create_learner(
    model: ABCLIPModel,
    loss_ratio: float,
    tx_factory: callable,
    momentum_teacher: float,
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
            "action_descriptions": jnp.zeros((1, 1, 4), jnp.int32),
            "text": {"input_ids": jnp.zeros((1, 1), jnp.int32)},
            "train": False,
        }

        def init_fn(model, images, action_descriptions, text, train):
            # Do a forward pass to initialize the CLIP model
            model(images=images, text=text, train=train)
            # Do a forward pass to initialize the AB parts
            model.run_ab(
                images=images,
                action_descriptions=action_descriptions,
                text=text,
                train=train,
            )

        if verbose:
            tabulate_fn = nn.tabulate(
                model, jax.random.PRNGKey(0), depth=2, method=init_fn
            )
            print(tabulate_fn(**inputs))

        params = model.init(jax.random.PRNGKey(0), **inputs, method=init_fn)["params"]
        train_state = core.TrainState.create(
            model_def=model, params=params, tx=tx, key=jax.random.PRNGKey(0)
        )

        logging.warning(
            f"Using fixed EMA tau of {1 - momentum_teacher} (note: from SiLC, different from DINO)"
        )
        return Agent(
            train_state,
            loss_ratio=loss_ratio,
            tau=1 - momentum_teacher,
            ema_params=params,
        )

    return init()
