from collections import defaultdict
from functools import partial
from typing import Annotated, Callable, NotRequired, Optional, TypedDict, Literal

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


class DinoBatch(TypedDict):
    global_views: Int[Array, "b n_global h w c"]
    local_views: Int[Array, "b n_local h2 w2 c"]


def normalize(x):
    return x / optax.safe_norm(x, 1e-6, axis=-1, keepdims=True)


class DinoHead(nn.Module):
    n_layers: int = 3
    hidden_dim: int = 2048
    bottleneck_dim: int = 256
    out_dim: int = 65_536
    norm_last_layer: bool = True
    pool_type: Literal["cls", "gap"] = "cls"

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
            x = tokens.mean(axis=1, keepdims=True)
        else:
            raise ValueError(f"Invalid pool_type: {self.pool_type}")

        kernel_init = nn.initializers.truncated_normal(0.02)
        for _ in range(self.n_layers - 1):
            x = nn.Dense(self.hidden_dim, kernel_init=kernel_init)(x)
            x = nn.gelu(x, approximate=False)
        x = nn.Dense(self.bottleneck_dim, kernel_init=kernel_init)(x)
        x = normalize(x)

        last_layer_init = lambda key, shape: jax.random.uniform(key, shape, minval=-1) / math.sqrt(self.bottleneck_dim)  # fmt: skip

        last_layer = self.param(
            "last_layer", last_layer_init, (self.out_dim, self.bottleneck_dim)
        )
        last_layer = normalize(last_layer)
        if not self.norm_last_layer:
            scaling = self.param(
                "last_layer_scaling", nn.initializers.ones(), (self.out_dim,)
            )
            last_layer = last_layer * scaling[:, None]
        logits = x @ last_layer.T
        return logits.reshape(*batch_dims, *logits.shape[1:])


class DinoConfig(TypedDict):
    teacher_temp: optax.Schedule
    student_temp: float
    tau: optax.Schedule
    center_tau: float
    debug: bool


class DinoAgent(lv3.core.BaseAgent):
    model: Annotated[lv3.core.TrainState, lv3.models.ImageModel]
    config: DinoConfig = flax.struct.field(pytree_node=False)
    ema_params: dict
    center: Float[Array, " n_embeddings"]

    @staticmethod
    def _loss_fn(
        teacher_out: Float[Array, "b n_global d"],
        student_out: Float[Array, "b n_global+n_local d"],
        student_temp: float,
        teacher_temp: float,
        center: Float[Array, " d"],
    ):
        # Factoring this out to make it easier to use in other places
        # like clip_ssl/clip_dino_agent.py

        unnormalized_teacher_out = teacher_out

        student_out = student_out / student_temp
        teacher_out = jax.nn.softmax((teacher_out - center) / teacher_temp, axis=-1)
        teacher_out = jax.lax.stop_gradient(teacher_out)
        avg_teacher_out = jnp.mean(teacher_out, axis=1)

        total_loss = 0
        n_loss_terms = 0
        for iq in range(teacher_out.shape[1]):
            for jq in range(student_out.shape[1]):
                if iq == jq:
                    continue
                logits = student_out[:, jq]
                labels = teacher_out[:, iq]
                loss = -1 * jnp.sum(
                    labels * jax.nn.log_softmax(logits, axis=-1), axis=-1
                )
                total_loss += loss.mean()
                n_loss_terms += 1
        total_loss /= n_loss_terms

        min_loss = (
            -1 * jnp.sum(avg_teacher_out * jnp.log(avg_teacher_out), axis=-1).mean()
        )

        avg_target_logits = jnp.mean(unnormalized_teacher_out, axis=(0, 1))

        return total_loss, {
            "loss": total_loss,
            "min_loss": min_loss,
            "gap": total_loss - min_loss,
            "n_loss_terms": n_loss_terms,
            "avg_target_logits": avg_target_logits,
            "teacher_temp": teacher_temp,
            "student_temp": student_temp,
        }

    def loss_fn(
        agent: "DinoAgent",
        batch: DinoBatch,
        params: dict,
        *,
        train: bool,
        key: jax.random.PRNGKey,
    ):
        def get_logits(images, params: dict, train: bool):
            return agent.model(
                images=images,
                train=train,
                params=params,
                rngs={"dropout": key},
            )

        teacher_temp = agent.config["teacher_temp"](agent.model.step)
        student_temp = agent.config["student_temp"]

        student_output = jnp.concatenate(
            [
                get_logits(batch["global_views"], params, train=True),
                get_logits(batch["local_views"], params, train=True),
            ],
            axis=1,
        )
        teacher_output = get_logits(
            batch["global_views"], agent.ema_params, train=False
        )
        loss, info = agent._loss_fn(
            teacher_out=teacher_output,
            student_out=student_output,
            student_temp=student_temp,
            teacher_temp=teacher_temp,
            center=agent.center,
        )
        return loss, {
            "dino": {
                "embedding_norm": optax.global_norm(params["head"]["last_layer"]),
                **info,
            },
        }

    def update(
        agent: "DinoAgent",
        batch: DinoBatch,
        train: bool = True,
        in_shard_map=False,
    ):
        agent, info = lv3.core.BaseAgent.update(
            agent, batch=batch, train=train, in_shard_map=in_shard_map
        )
        tau = agent.config["tau"](agent.model.step)
        new_ema_params = optax.incremental_update(
            agent.model.params, agent.ema_params, tau
        )
        info["tau"] = tau

        center_tau = agent.config["center_tau"]
        info["dino"], avg_target_logits = flax.core.pop(info["dino"], "avg_target_logits")  # fmt: skip
        new_center = optax.incremental_update(
            avg_target_logits, agent.center, center_tau
        )
        info["center_tau"] = center_tau

        return (agent.replace(ema_params=new_ema_params, center=new_center), info)

    def metrics(agent: "DinoAgent", batch: DinoBatch, in_shard_map=False):
        info = lv3.core.BaseAgent.metrics(agent, batch, in_shard_map=in_shard_map)
        # Remove avg_target_logits from info
        info["dino"], _ = flax.core.pop(info["dino"], "avg_target_logits")
        return info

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
    momentum_teacher: float,
    teacher_temp: float,
    warmup_teacher_temp: float,
    warmup_teacher_temp_epochs: int,
    optimizer,
    *,
    sharding,
    num_steps: int,
    verbose: bool = False,
    debug: bool = False,
):
    assert batch_size is not None, (
        "Don't forget to manually set batch_size in agent to correctly set schedules!"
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
        center = jnp.zeros((model.head.out_dim,), jnp.float32)

        imagenet_epoch_length = 1281167 // batch_size
        if warmup_teacher_temp_epochs:
            warmup_teacher_temp_steps = (
                warmup_teacher_temp_epochs * imagenet_epoch_length
            )
            teacher_schedule = serialization.wrap(optax.linear_schedule)(
                warmup_teacher_temp,
                teacher_temp,
                warmup_teacher_temp_steps,
            )
            logging.warning(
                f"Linearly warming up teacher temperature from {warmup_teacher_temp} to {teacher_temp} over {warmup_teacher_temp_steps} steps"
            )
        else:
            teacher_schedule = serialization.wrap(optax.constant_schedule)(teacher_temp)

        tau_schedule = serialization.wrap(optax.cosine_decay_schedule)(
            1 - momentum_teacher, num_steps
        )
        logging.warning(
            f"Cosine decaying EMA tau from {1 - momentum_teacher} to 0 over {num_steps} steps"
        )

        config = {
            "teacher_temp": teacher_schedule,
            "student_temp": 0.1,
            "tau": tau_schedule,
            "center_tau": 0.1,
        }
        return DinoAgent(
            model=train_state, ema_params=params, center=center, config=config
        )

    return init()


def clip_gradients(threshold):
    # Implementation from DINO:
    # similar to optax.clip_by_block_rms except it uses l2 norm not RMS

    import optax._src.base as base
    import optax._src.numerics as numerics

    def init_fn(params):
        del params
        return base.EmptyState()

    # Weird clipping done in dino code
    def update_fn(updates, state, params=None):
        del params

        def _clip_fn(u):
            clip_denom = jnp.maximum(
                1.0, jnp.sqrt(jnp.sum(numerics.abs_sq(u))) / threshold
            )
            return u / clip_denom

        updates = jax.tree.map(_clip_fn, updates)
        return updates, state

    return base.GradientTransformation(init_fn, update_fn)


@dataclasses.dataclass
class DinoOptimizerConfig:
    base_learning_rate: float | None = 0.0005
    learning_rate: float | None = None
    weight_decay: float = 0.04
    weight_decay_end: float = 0.4
    clip_grad: float = 3.0
    freeze_last_layer: int = 1
    warmup_epochs: int = 10
    min_lr: float = 1e-6


def dino_optimizer(max_steps: int, batch_size: int, config: DinoOptimizerConfig):
    from lv3.utils import tx_utils

    imagenet_epoch_length = 1281167 // batch_size
    if config.learning_rate is None:
        peak_lr = config.base_learning_rate * batch_size / 256
        print(
            f"Peak LR: {peak_lr} = ({config.base_learning_rate=} * {batch_size=} / 256)"
        )
    else:
        peak_lr = config.learning_rate
        print(f"Peak LR: {peak_lr}")

    print(f"Warmup steps: {(config.warmup_epochs * imagenet_epoch_length)}")
    print(f"Max steps: {max_steps}")

    schedules = {}

    learning_rate = optax.warmup_cosine_decay_schedule(
        init_value=0,
        peak_value=peak_lr,
        end_value=config.min_lr,
        warmup_steps=(config.warmup_epochs * imagenet_epoch_length),
        decay_steps=max_steps,
    )
    wd_schedule = optax.cosine_decay_schedule(
        config.weight_decay,
        max_steps,
        alpha=config.weight_decay_end / config.weight_decay,
    )
    schedules["learning_rate"] = learning_rate
    schedules["weight_decay"] = wd_schedule

    def wd_mask(params):
        return jax.tree.map(lambda x: x.ndim > 1, params)

    tx = optax.inject_hyperparams(optax.adamw, static_args=("mu_dtype", "mask"))(
        learning_rate=learning_rate,
        weight_decay=wd_schedule,
        mu_dtype="bfloat16",
        mask=wd_mask,
    )

    txs = [tx]
    if config.clip_grad:
        txs.insert(0, clip_gradients(config.clip_grad))

    if config.freeze_last_layer:
        time_to_freeze = config.freeze_last_layer * imagenet_epoch_length
        print(f"Freezing last layer for {time_to_freeze} steps")

        def freeze_last_layer_mask(params):
            return flax.traverse_util.path_aware_map(
                lambda path, _: "last_layer" in path or "last_layer_scaling" in path,
                params,
            )

        freeze_schedule = optax.join_schedules(
            [optax.constant_schedule(0), optax.constant_schedule(1)],
            [time_to_freeze],
        )
        schedules["freeze_schedule"] = freeze_schedule
        txs.append(
            optax.masked(
                optax.scale_by_schedule(freeze_schedule), freeze_last_layer_mask
            )
        )
    tx = optax.chain(*txs)
    return tx_utils.GradientTransformationWithSchedules(tx.init, tx.update, schedules)


@lv3.serialization.to_mlc_wrapper
def get_config(vit_version: str = "torch"):
    from ml_collections.config_dict import placeholder
    from lv3.models import big_vision_vit
    from lv3.models import torch_vit

    if vit_version == "big_vision":
        encoder = big_vision_vit.models.ViTEncoder(
            variant="S/16",
            kwargs={"posemb": "sincos2d", "num_cls_tokens": 1, "drop_path": 0.1},
        )
    else:
        encoder = torch_vit.DinoViT("S/16", kwargs={"drop_path_rate": 0.1})

    head = DinoHead(out_dim=65_536, norm_last_layer=True)
    model = lv3.models.ImageModel(backbone=encoder, head=head)

    return partial(
        create_learner,
        model=model,
        batch_size=placeholder(int),
        momentum_teacher=0.996,
        teacher_temp=0.07,
        warmup_teacher_temp=0.04,
        warmup_teacher_temp_epochs=30,
        optimizer=partial(dino_optimizer, config=DinoOptimizerConfig()),
    )
