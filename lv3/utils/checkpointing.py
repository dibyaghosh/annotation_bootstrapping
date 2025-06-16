from functools import partial
from typing import Callable, Optional

import jax
import orbax.checkpoint as ocp
from absl import logging
from etils import epath
from flax.training import checkpoints

from lv3 import serialization
from lv3 import core
import flax.struct


def save(mngr: ocp.CheckpointManager, obj: flax.struct.PyTreeNode, step: int):
    mngr.save(
        step,
        args=ocp.args.Composite(
            state=ocp.args.StandardSave(obj),
            metadata=ocp.args.JsonSave(serialization.to_serializable(obj)),
        ),
    )
    mngr.wait_until_finished()


def load_abstract(
    load_dir: epath.PathLike = None,
    *,
    mngr: ocp.CheckpointManager = None,
    step: int | None = None,
):
    if mngr is None:
        mngr = ocp.CheckpointManager(load_dir)
    if step is None:
        step = mngr.latest_step()
    metadata = mngr.restore(
        step, args=ocp.args.Composite(metadata=ocp.args.JsonRestore())
    )["metadata"]
    return serialization.from_serializable(metadata)


def load(
    load_dir: epath.PathLike,
    sharding: jax.sharding.Sharding | None = None,
    step: int | None = None,
):
    mngr = ocp.CheckpointManager(load_dir)
    if step is None:
        step = mngr.latest_step()
    obj = load_abstract(mngr=mngr, step=step)

    if sharding is not None:

        def set_sharding(x, sharding):
            assert isinstance(x, jax.ShapeDtypeStruct)
            return jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sharding)

        obj = jax.tree.map(lambda x: set_sharding(x, sharding), obj)

    return mngr.restore(
        step, args=ocp.args.Composite(state=ocp.args.StandardRestore(obj))
    )["state"]
