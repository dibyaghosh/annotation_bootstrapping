import jax


import os
from functools import partial

import flax
import ml_collections.config_flags
import numpy as np
import tensorflow as tf
import tqdm
import wandb
from absl import app, flags, logging
from etils import epath
from jax import sharding

from lv3 import serialization
from lv3.utils import checkpointing, script_utils
import lv3.core
import orbax.checkpoint as ocp

jax.config.update("jax_threefry_partitionable", True)
jax.config.update("jax_default_prng_impl", "rbg")

FLAGS = flags.FLAGS

flags.DEFINE_bool("debug", False, "Debug mode")
flags.DEFINE_integer("num_steps", None, "Number of training steps", required=True)
flags.DEFINE_string("save_dir", None, "Directory to save checkpoints")
flags.DEFINE_integer("save_interval", 5000, "Interval to save checkpoints")
flags.DEFINE_boolean("run_full_val", True, "Run full validation")
flags.DEFINE_boolean("save_all", False, "Save the encoder")

script_utils.allow_mlc_module_configs()

ml_collections.config_flags.DEFINE_config_file(
    "config", "examples/i1k_classification.py", "Unified config file", lock_config=False
)
ml_collections.config_flags.DEFINE_config_file("probe", None, "Probe configuration")


def main(_, hooks=()):
    # Hooks are functions that are called at each step of the training loop, allowing for custom train loop things (like special metric logging or visualizations)

    if FLAGS.debug:
        os.environ["WANDB_MODE"] = "disabled"
        FLAGS.save_dir = "/tmp/debug"

    assert FLAGS.save_dir is not None, "Please provide a save_dir"

    tfds_data_dir = os.environ.get("TFDS_DATA_DIR", "")
    script_utils.check_same_zone([tfds_data_dir, FLAGS.save_dir])

    jax.distributed.initialize()

    logging.info(
        f"This is process {jax.process_index()} / {jax.process_count()} ({jax.local_device_count()} local devices)"
    )

    mesh = sharding.Mesh(jax.devices(), axis_names="batch")
    _rs = replicated_sharding = sharding.NamedSharding(mesh, sharding.PartitionSpec())
    _ds = dp_sharding = sharding.NamedSharding(mesh, sharding.PartitionSpec("batch"))

    agent = serialization.from_mlc(FLAGS.config.agent)(
        sharding=replicated_sharding,
        verbose=True,
        debug=FLAGS.debug,
        num_steps=FLAGS.num_steps,
    )

    ds, val_dses = serialization.from_mlc(FLAGS.config.dataset)(debug=FLAGS.debug)

    if jax.process_count() == 1:
        # shard_batch makes the code run a bit slower on single-host
        shard = lambda x: x
    else:
        shard = partial(script_utils.shard_batch, sharding=dp_sharding, mesh=mesh)

    iterator = map(shard, ds.as_numpy_iterator())
    val_iterators = {
        k: map(shard, val_ds.repeat().prefetch(tf.data.AUTOTUNE).as_numpy_iterator())
        for k, val_ds in val_dses.items()
    }

    if FLAGS.probe is not None:
        probe = serialization.from_mlc(FLAGS.probe)
    else:
        from lv3.probe.core import Probe

        probe = Probe()  # Dummy probe

    probe_state, probe_iterator = probe.setup(
        encoder=agent.encoder,
        mesh=mesh,
        model_sharding=_rs,
        data_sharding=_ds,
    )

    @partial(
        jax.jit,
        in_shardings=(_rs, _rs, _ds, _ds),
        out_shardings=_rs,
        donate_argnums=(0,),
    )
    def train_step(agent, probe_state, batch, probe_batch):
        new_agent, info = agent.update(batch, train=True)

        new_probe_state, probe_info = probe.update(
            agent.encoder, probe_state, probe_batch
        )
        info["probe"] = probe_info
        return new_agent, new_probe_state, info

    @partial(jax.jit, in_shardings=(_rs, _ds), out_shardings=_rs)
    def get_metrics(agent, batch):
        return agent.metrics(batch)

    resumed, wandb_info = script_utils.init_wandb()
    FLAGS.save_dir = (
        epath.Path(FLAGS.save_dir) / wandb_info["project"] / wandb_info["id"]
    )
    print(f"Saving to {FLAGS.save_dir}")
    ckpt_mngr = ocp.CheckpointManager(
        FLAGS.save_dir, options=ocp.CheckpointManagerOptions(max_to_keep=1)
    )
    encoder_ckpt_mngr = ocp.CheckpointManager(
        FLAGS.save_dir / "encoder",
        options=ocp.CheckpointManagerOptions(max_to_keep=1000 if FLAGS.save_all else 1),
    )

    if jax.process_index() == 0:
        wandb.config.update({"save_dir": FLAGS.save_dir}, allow_val_change=True)
        FLAGS.save_dir.mkdir(exist_ok=True, parents=True)
        with (FLAGS.save_dir / "config.json").open("w") as f:
            f.write(FLAGS.config.to_json_best_effort())

    #
    # Resume from checkpoint if available
    #
    if ckpt_mngr.latest_step() is not None:
        agent = ckpt_mngr.restore(
            ckpt_mngr.latest_step(),
            args=ocp.args.Composite(state=ocp.args.StandardRestore(agent)),
        )["state"]

    if FLAGS.debug:
        # In debug mode, run train, val, and save_all once
        init_step = -1
        n_steps = 0
    else:
        init_step = int(jax.device_get(agent.model.step))
        n_steps = FLAGS.num_steps

    for step in script_utils.tqdm_trange(init_step + 1, n_steps + 1):
        batch = next(iterator)
        probe_batch = next(probe_iterator)
        agent, probe_state, info = train_step(agent, probe_state, batch, probe_batch)
        if FLAGS.debug:
            print(flax.core.pretty_repr(info))

        for hook in hooks:
            # Allows for custom train loop things (like special metric logging or visualizations)
            hook(locals())

        if step % 100 == 0:
            val_infos = {}
            for k, val_iterator in val_iterators.items():
                val_batch = next(val_iterator)
                val_info = get_metrics(agent, val_batch)
                val_infos[k] = val_info
            probe_info = probe.validation_step(agent.encoder, probe_state)
            script_utils.wandb_log(
                {"train": info, "val": val_infos, "probe": probe_info}, step=step
            )
            if FLAGS.debug:
                print(flax.core.pretty_repr(info))

        if step % FLAGS.save_interval == 0 or step == n_steps:
            if not FLAGS.debug:
                checkpointing.save(ckpt_mngr, agent, step)
                checkpointing.save(encoder_ckpt_mngr, agent.encoder, step)

            full_val_dict = {}

            if FLAGS.run_full_val:
                for dataset_name, val_ds in val_dses.items():
                    val_infos = []
                    for batch in tqdm.tqdm(
                        map(shard, val_ds.as_numpy_iterator()), total=50
                    ):
                        val_infos.append(get_metrics(agent, batch))
                    val_infos = jax.device_get(val_infos)
                    full_val_dict[dataset_name] = jax.tree_map(
                        lambda *x: np.stack(x).mean(), *val_infos
                    )

            probe_metrics = probe.full_validation(agent.encoder, probe_state)
            full_val_dict["probe"] = probe_metrics
            probe_state = probe.reset_state()

            script_utils.wandb_log({"full_val": full_val_dict}, step=step)
            if FLAGS.debug:
                print(flax.core.pretty_repr(full_val_dict))


if __name__ == "__main__":
    app.run(main)
