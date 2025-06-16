import importlib
import os
import types
from typing import Any

import flax
import jax
import ml_collections
import ml_collections.config_flags.config_flags
import numpy as np
from absl import logging
from jax.experimental import multihost_utils
from jaxtyping import PyTree

# jax.config.update("jax_explain_cache_misses", True)

codebase_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))


def shard_batch(batch: PyTree[np.array], sharding, mesh) -> PyTree[jax.Array]:
    def _shard(x):
        local_ds = mesh.local_devices
        xs = jax.device_put(np.split(x, len(local_ds), axis=0), local_ds)
        global_shape = (x.shape[0] * jax.process_count(), *x.shape[1:])
        return jax.make_array_from_single_device_arrays(global_shape, sharding, xs)

    return jax.tree_util.tree_map(_shard, batch)


def init_wandb(wandb_kwargs=None, code_path=codebase_path):
    """wandb.init but handles multi-process and logging code.

    Returns:
        resumed: bool, whether the run was resumed
        run_info: dict, containing wandb id, project
    """

    if wandb_kwargs is None:
        wandb_kwargs = {}

    import wandb
    from absl import flags

    # wandb.require("core")

    if jax.process_index() == 0:
        wandb.init(**wandb_kwargs)
    # breakpoint()
    resumed = wandb.run.resumed if jax.process_index() == 0 else False
    resumed = multihost_utils.broadcast_one_to_all(resumed)

    if jax.process_index() == 0:
        run_id = wandb.run.id
        project_name = wandb.run.project
    else:
        run_id = wandb_kwargs.get("id", os.environ.get("WANDB_RUN_ID", None))
        project_name = wandb_kwargs.get(
            "project", os.environ.get("WANDB_PROJECT", None)
        )

    if resumed:
        logging.info(f"Resuming run {run_id} in project {project_name}")
    else:
        logging.info(f"Starting new run {run_id} in project {project_name}")

    if jax.process_index() == 0 and not resumed:
        logging.info(f"Logging code from: {code_path}")
        wandb.run.log_code(code_path)
        logging.info("Logging flags")
        wandb.config.update(flags.FLAGS)

    return resumed, dict(
        id=run_id,
        project=project_name,
    )


def wandb_log(info, step):
    """wandb.log, but handles multi-process, nested dicts, and device arrays"""
    import wandb

    if jax.process_index() != 0:
        return
    info = flax.traverse_util.flatten_dict(info, sep="/")
    wandb.log(jax.device_get(info), step=step)


def tqdm_trange(start, stop=None, **kwargs):
    """More sane defaults for tqdm.trange"""
    import tqdm

    if stop is None:
        start, stop = 0, start

    return tqdm.trange(
        start,
        stop,
        initial=start,
        total=stop,
        dynamic_ncols=True,
        smoothing=0.01,
        **kwargs,  # fmt: skip
    )


def DEFINE_toplevel_dict(config: ml_collections.ConfigDict):
    config = ml_collections.ConfigDict(config)
    from absl import flags

    mapping = {
        int: flags.DEFINE_integer,
        float: flags.DEFINE_float,
        str: flags.DEFINE_string,
        bool: flags.DEFINE_boolean,
        list: flags.DEFINE_list,
    }
    for k in config.keys():
        ref = config.get_ref(k)
        _type = ref._field_type
        if _type in mapping:
            mapping[_type](k, ref._value, "", required=ref._required)
            print(
                f"{mapping[_type].__name__}({k}, {ref._value}, '', required={ref._required})"
            )
        elif (
            _type == dict or _type == ml_collections.config_dict.config_dict.ConfigDict
        ):
            ml_collections.config_flags.DEFINE_config_dict(k, config[k])
            print(f"ml_collections.config_flags.DEFINE_config_dict({k}, config[{k}])")
        else:
            raise ValueError(f"Type {_type} from key {k} not supported:")


def check_same_zone(urls):
    import requests
    from google.cloud import storage

    client = None

    def get_vm_location():
        try:
            vm_metadata = requests.get(
                "http://metadata.google.internal/computeMetadata/v1/instance?recursive=true",
                headers={"Metadata-Flavor": "Google"},
            ).json()
            zone = vm_metadata["zone"].rpartition("/")[2]
            return zone
        except Exception as e:
            logging.warning(str(e))
            return None

    def get_bucket_location(path):
        nonlocal client
        if client is None:
            client = storage.Client()
        bucket_name = path.removeprefix("gs://").partition("/")[0]
        try:
            bucket = client.get_bucket(bucket_name)
            return bucket.location
        except Exception as e:
            logging.warning(e)
            logging.warning(
                f"Could not determine bucket location for gs://{bucket_name}"
            )
            return None

    zone = get_vm_location()
    if zone is None:
        logging.warning("Could not determine zone of VM. Skipping check.")
        return
    match = zone.rpartition("-")[0].upper()
    for url in urls:
        if url.startswith("gs://"):
            location = get_bucket_location(url)
            if location != match:
                raise ValueError(f"URL {url} is in {location} but VM is in {zone}")


old_LoadConfigModule = ml_collections.config_flags.config_flags._LoadConfigModule


def _LoadConfigModule(name: str, path: str):
    """Loads a script from external file specified by path.

    Unprefixed path is looked for in the current working directory using
    regular file open operation. This should work with relative config paths.

    Args:
      name: Name of the new module.
      path: Path to the .py file containing the module.

    Returns:
      Module loaded from the given path.

    Raises:
      IOError: If the config file cannot be found.
    """
    if path.endswith(".py"):
        print("Loading config through file path: ", path)
        return old_LoadConfigModule(name, path)
    else:
        print("Loading config through module name: ", path)
        return importlib.import_module(path)


def allow_mlc_module_configs():
    ml_collections.config_flags.config_flags._LoadConfigModule = _LoadConfigModule
