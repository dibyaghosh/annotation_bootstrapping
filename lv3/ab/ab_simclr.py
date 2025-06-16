import math
from functools import partial
from typing import Annotated, Literal, Optional, TypedDict

import einops
import flax
import flax.linen as nn
import flax.struct
import jax
import jax.numpy as jnp
import lv3.ab.utils as ab_utils
import lv3.clip
import lv3.simclr
import numpy as np
import optax
from absl import logging
from jaxtyping import Array, Float, Int
from lv3 import core, models, serialization
from lv3.clip import agent as clip_agent
from lv3.dino import agent as dino_agent
from lv3.models import big_vision_vit

normalize = lv3.simclr.agent.normalize


class ABSimCLRBatch(TypedDict):
    simclr: lv3.simclr.agent.SimCLRBatch
    ab: ab_utils.MultiViewBatch


class ABSimCLRModel(nn.Module):
    backbone: nn.Module
    head: nn.Module
    ab_decoder: ab_utils.ABDecoder
    ab_decoder_head: nn.Module
    ab_annotation_head: nn.Module

    def setup(self):
        self.t = jnp.exp(
            self.param("log_t", nn.initializers.constant(np.log(10.0)), ())
        )

    def __call__(self, images: Float[Array, "... h w c"], train: bool):
        tokens = self.backbone(images, train=train)
        return self.head(tokens, train=train)

    def run_ab(
        self,
        images: Float[Array, "... h w c"],
        action_descriptions: Int[Array, "... n_actions action_length"],
        train: bool,
    ):
        out = {"t": self.t}
        tokens = self.backbone(images, train=train)
        decoded_tokens = self.ab_decoder(tokens, action_descriptions, train=train)
        out["image"] = normalize(self.ab_decoder_head(decoded_tokens, train=train))
        out["text"] = normalize(self.ab_annotation_head(tokens, train=train))
        return out


class Agent(lv3.simclr.agent.SimCLRAgent):
    model: Annotated[core.TrainState, ABSimCLRModel]
    ema_params: dict
    loss_ratio: float
    tau: float

    def simclr_loss_fn(
        agent: "Agent",
        batch: lv3.simclr.agent.SimCLRBatch,
        params: dict,
        *,
        train: bool = True,
        key: jax.random.PRNGKey,
    ) -> tuple[Float[Array, ""], dict[str, Float[Array, ""]]]:
        return super().loss_fn(batch, params, train=train, key=key)

    def ab_loss_fn(
        agent: "Agent",
        batch: ab_utils.MultiViewBatch,
        params: dict,
        *,
        train: bool = True,
        key: jax.random.PRNGKey,
    ) -> tuple[Float[Array, ""], dict[str, Float[Array, ""]]]:
        ema_reward_out = agent.model(
            batch["views"], train=False, params=agent.ema_params
        )
        ema_reward_out = lv3.simclr.agent.normalize(ema_reward_out)

        target_reward_logits = (
            ema_reward_out
            @ einops.rearrange(ema_reward_out, "b n d -> (b n) d").T
            / agent.temp
        )

        action_descriptions_tokenized = ab_utils.get_pairwise_actions(batch["bboxes"])

        ema_value_out = agent.model.run_ab(
            images=batch["views"],
            action_descriptions=action_descriptions_tokenized,
            train=train,
            params=agent.ema_params,
            rngs={"dropout": key},
        )
        ema_value_out["text"] = einops.rearrange(
            normalize(ema_value_out["text"]), "b n d -> (b n) d"
        )
        ema_value_out["image"] = normalize(ema_value_out["image"])
        target_value_logits = (
            ema_value_out["image"] @ ema_value_out["text"].T * ema_value_out["t"]
        )

        out = agent.model.run_ab(
            images=batch["views"],
            action_descriptions=action_descriptions_tokenized,
            train=train,
            params=params,
            rngs={"dropout": key},
        )
        out["text"] = einops.rearrange(normalize(out["text"]), "b n d -> (b n) d")
        out["image"] = normalize(out["image"])

        logits = out["image"] @ out["text"].T * out["t"]

        loss, info = ab_utils.loss_fn(
            q_logits=logits,
            r_logits=target_reward_logits,
            target_q_logits=target_value_logits,
        )
        info["ab_t"] = out["t"]
        return loss, info

    def loss_fn(
        agent: "Agent",
        batch: ABSimCLRBatch,
        params: dict,
        *,
        train: bool = True,
        key: jax.random.PRNGKey,
    ) -> tuple[Float[Array, "..."], dict[str, Float[Array, "..."]]]:
        simclr_loss, simclr_info = agent.simclr_loss_fn(
            batch["simclr"], params, train=train, key=key
        )
        ab_loss, ab_info = agent.ab_loss_fn(batch["ab"], params, train=train, key=key)
        loss = simclr_loss + agent.loss_ratio * ab_loss
        info = {"simclr": simclr_info, "ab": ab_info}
        info["loss_ratio"] = agent.loss_ratio
        return loss, info

    def update(
        agent: "Agent",
        batch: ABSimCLRBatch,
        train: bool = True,
        in_shard_map=False,
    ):
        agent, info = lv3.simclr.agent.SimCLRAgent.update(
            agent, batch=batch, train=train, in_shard_map=in_shard_map
        )
        tau = agent.tau
        new_ema_params = optax.incremental_update(
            agent.model.params, agent.ema_params, tau
        )
        info["tau"] = tau
        return (agent.replace(ema_params=new_ema_params), info)


def create_learner(
    model: ABSimCLRModel,
    loss_ratio: float,
    tx_factory: callable,
    momentum_teacher: float,
    batch_size: int,
    *,
    sharding,
    num_steps: int,
    verbose: bool = False,
    debug: bool = False,
):
    tx = serialization.wrap(tx_factory)(max_steps=num_steps, batch_size=batch_size)

    @partial(jax.jit, out_shardings=sharding)
    def init():
        inputs = {
            "images": jnp.zeros((1, 224, 224, 3), jnp.uint8),
            "action_descriptions": jnp.zeros((1, 1, 4), jnp.int32),
            "train": False,
        }

        def init_fn(model, images, action_descriptions, train):
            # Do a forward pass to initialize the SimCLR model
            model(images=images, train=train)
            # Do a forward pass to initialize the AB parts
            model.run_ab(
                images=images, action_descriptions=action_descriptions, train=train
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
            temp=0.1,
        )

    return init()
