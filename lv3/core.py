import flax
import flax.training.train_state
import jax
import jax.numpy as jnp
import optax
from absl import logging
from flax import struct
import flax.linen as nn
from functools import partial
from jaxtyping import Float, PyTree, Array, Int
from typing import Protocol


class TrainState(flax.training.train_state.TrainState):
    model_def: nn.Module = struct.field(pytree_node=False)  # Hold onto module
    variables: dict = struct.field(pytree_node=True)  # Hold onto non-param variables
    key: jax.random.PRNGKey  # Hold onto random key

    def __call__(
        self, *args, variables: dict | None = None, params: dict | None = None, **kwargs
    ):
        """Magic method: enables train_state(...) instead of train_state.apply_fn({'params': train_state.params}, ...})"""
        variables = variables or self.variables
        params = params or self.params
        if "params" not in variables:
            variables = flax.core.copy(variables, {"params": params})
        return self.apply_fn(variables, *args, **kwargs)

    def __getattr__(self, method_name: str):
        """Magic method: enables train_state.backbone(...) instead of train_state(..., method='backbone')"""
        return partial(self.__call__, method=method_name)

    @property
    def apply_fn(self):
        return self.model_def.apply

    @apply_fn.setter
    def apply_fn(self, value):
        # print("Ignoring apply_fn setter")
        pass

    @classmethod
    def create(cls, *, model_def, params, tx=None, variables=None, **kwargs):
        """Overrides the default create method to
        1. Pass in a model_def instead of an apply_fn
        2. Allow no tx to be passed in, in which case opt_state is None
        3. Allow extra variables to be passed in
        """

        if tx is None:
            opt_state = None
        else:
            opt_state = tx.init(params)

        variables = variables or {}

        key = kwargs.pop("key", jax.random.PRNGKey(0))

        return cls(
            step=0,
            model_def=model_def,
            apply_fn=model_def.apply,
            params=params,
            tx=tx,
            opt_state=opt_state,
            variables=variables,
            key=key,
            **kwargs,
        )


class BaseAgent(flax.struct.PyTreeNode):
    model: TrainState

    def loss_fn(
        agent: "BaseAgent",
        batch: dict,
        params: dict,
        *,
        train: bool = True,
        key: jax.random.PRNGKey,
    ) -> tuple[Float[Array, "..."], dict[str, Float[Array, "..."]]]: ...

    def update(
        agent: "BaseAgent", batch: dict, train: bool = True, in_shard_map: bool = False
    ):
        logging.info(
            f"Updating agent with batch: {jax.tree_util.tree_map(jnp.shape, batch)}"
        )
        new_key, rng = jax.random.split(agent.model.key)

        def loss_fn(params):
            return agent.loss_fn(batch, params, train=train, key=rng)

        (loss, info), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            agent.model.params
        )
        if in_shard_map:
            (loss, info), grads = jax.lax.pmean(
                ((loss, info), grads), axis_name="batch"
            )

        info["grad_norm"] = optax.global_norm(grads)
        info["max_grad_norm"] = jnp.max(
            jnp.stack(jax.tree.leaves(jax.tree.map(optax.global_norm, grads)))
        )
        info["param_norm"] = optax.global_norm(agent.model.params)
        try:
            for k, schedule in agent.model.tx.schedules.items():
                info[k] = schedule(agent.model.step)
        except AttributeError:
            logging.warning("No schedules found in optimizer")

        new_model = agent.model.apply_gradients(grads=grads, key=new_key)
        return agent.replace(model=new_model), info

    def metrics(agent: "BaseAgent", batch: dict, in_shard_map: bool = False):
        info = agent.loss_fn(
            batch, agent.model.params, train=False, key=agent.model.key
        )[1]
        if in_shard_map:
            info = jax.lax.pmean(info, axis_name="batch")
        return info

    @property
    def encoder(agent: "BaseAgent") -> "Encoder": ...

    @property
    def representation(self):
        # Temporary hack to get the representation for lv2
        from lv2.probe.core import FlaxRepresentation

        encoder = self.encoder
        return FlaxRepresentation(
            lambda x, params: encoder.replace(params=params).tokens(x),
            encoder.params,
        )

    @property
    def representations(self):
        return {
            "token": self.representation,
        }


class Encoder(Protocol):
    def tokens(self, images: Int[Array, "b h w c"]) -> Float[Array, "b l d"]: ...

    def pooled(self, images: Int[Array, "b h w c"]) -> Float[Array, "b d"]: ...


class ExportableEncoder(flax.struct.PyTreeNode, Encoder):
    module: nn.Module = struct.field(pytree_node=False)
    params: dict
    apply_kwargs: dict = struct.field(pytree_node=False, default_factory=dict)
    pooling_type: str = struct.field(pytree_node=False, default="gap")

    def tokens(self, images: Int[Array, "b h w c"]) -> Float[Array, "b l d"]:
        return self.module.apply({"params": self.params}, images, **self.apply_kwargs)

    def pooled(self, images: Int[Array, "b h w c"]) -> Float[Array, "b d"]:
        tokens = self.tokens(images)
        print("tokens.shape", tokens.shape, self.pooling_type)
        if self.pooling_type == "gap":
            return jnp.mean(tokens, axis=1)
        elif self.pooling_type == "cls":
            return tokens[:, 0, :]
        else:
            raise ValueError(f"Unknown pooling type: {self.pooling_type}")

    @classmethod
    def create_from_state(
        cls,
        state: TrainState,
        apply_kwargs: dict,
        pooling_type: str = "gap",
        submodule: str | None = None,
        **kwargs,
    ) -> "ExportableEncoder":
        module, params = state.model_def, state.params
        if submodule is not None and hasattr(module, submodule):
            module = getattr(module, submodule)
            params = params[submodule]
        else:
            apply_kwargs.setdefault("method", submodule)

        return cls(
            module=module,
            params=params,
            apply_kwargs=apply_kwargs,
            pooling_type=pooling_type,
            **kwargs,
        )
