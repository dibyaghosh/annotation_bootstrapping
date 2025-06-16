# Convenience library for serializing and deserializing dataclasses / flax models / jax dtypestructs / things that are not usually serializable
import dataclasses
import importlib
import json
from functools import partial, wraps

import flax.linen as nn
import numpy as np
import jax
import yaml
import optax
from typing import Callable
import ast


@dataclasses.dataclass
class SerializableWrapper:
    # Useful for serializing optax things, which are generally not serializable

    # factory must be serializable (ie not a lambda)
    function: Callable
    args: list = dataclasses.field(default_factory=list)
    kwargs: dict = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        self.object = self.function(*self.args, **self.kwargs)

    def __getattr__(self, name):
        return getattr(self.object, name)

    def __getitem__(self, name):
        return self.object[name]

    def __call__(self, *args, **kwargs):
        return self.object(*args, **kwargs)


def wrap(serializable_callable: Callable):
    @wraps(serializable_callable)
    def wrapper(*args, **kwargs):
        return SerializableWrapper(
            function=serializable_callable, args=args, kwargs=kwargs
        )

    return wrapper


def yaml_module_representer(dumper, nn_module):
    class_name = "%s.%s" % (
        nn_module.__class__.__module__,
        nn_module.__class__.__name__,
    )
    tag = "tag:yaml.org,2002:python/object/apply:" + class_name
    mapping = {
        "kwds": {
            field.name: getattr(nn_module, field.name)
            for field in dataclasses.fields(nn_module)
            if field.name not in ["name", "parent"]
        }
    }
    return dumper.represent_mapping(tag, mapping)


yaml.add_multi_representer(nn.Module, yaml_module_representer)


def abspath_repr(obj):
    return "%s:%s" % (obj.__module__, obj.__qualname__)


class FlaxJSONEncoder(json.JSONEncoder):
    encode_defaults: bool = True

    def default(self, obj):
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            kwds = {}
            for field in dataclasses.fields(obj):
                if isinstance(obj, nn.Module) and field.name in ["name", "parent"]:
                    continue
                val = getattr(obj, field.name)
                if not getattr(self, "encode_defaults", True) and val == _default(
                    field
                ):
                    continue
                kwds[field.name] = val

            return {
                "__target__": abspath_repr(obj.__class__),
                **kwds,
                "__called__": True,
            }
        elif isinstance(obj, partial):
            obj = flatten_partial(obj)
            target = abspath_repr(obj.func)
            out = {
                "__target__": target,
                **obj.keywords,
            }
            if len(obj.args) > 0:
                out["_args"] = obj.args
            return out
        elif isinstance(obj, type) or callable(obj):
            return {"__target__": abspath_repr(obj)}
        elif isinstance(obj, (jax.ShapeDtypeStruct, np.ndarray, jax.Array)):
            return {
                "__target__": "jax:ShapeDtypeStruct",
                "shape": obj.shape,
                "dtype": str(obj.dtype),
                "__called__": True,
            }
        elif isinstance(obj, tuple) and hasattr(obj, "_fields"):
            return {
                "__target__": abspath_repr(obj.__class__),
                "_args": tuple(obj),
                "__called__": True,
            }
        else:
            raise TypeError(
                f"Object of type {obj.__class__.__name__} is not JSON serializable"
            )


class SuccinctFlaxJSONEncoder(FlaxJSONEncoder):
    encode_defaults: bool = False


def _default(field: dataclasses.Field):
    if field.default != dataclasses.MISSING:
        return field.default
    elif field.default_factory != dataclasses.MISSING:
        return field.default_factory()
    else:
        return dataclasses.MISSING


def flatten_partial(obj):
    obj, args, kwargs = obj.func, obj.args, obj.keywords
    while isinstance(obj, partial):
        args = obj.args + args
        kwargs = {**obj.keywords, **kwargs}  # shallower kwargs take precedence
        obj = obj.func
    return partial(obj, *args, **kwargs)


def to_serializable(obj, strict=False):
    """Given an object, return a serializable version of it.

    E.g. if it contains a `nn.Module` object, it will turn the object into a dictionary
    that can later be restored using `from_serializable`.

    """
    recursor = partial(to_serializable, strict=strict)
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):  # Named tuple
        return recursor(FlaxJSONEncoder.default(None, obj))
    elif isinstance(obj, (list, tuple)):
        return obj.__class__(map(recursor, obj))
    elif isinstance(obj, dict):
        return {k: recursor(v) for k, v in obj.items()}
    elif isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    else:
        try:
            return recursor(FlaxJSONEncoder.default(None, obj))
        except TypeError as e:
            if strict:
                raise e
            else:
                print("Skipping serialization of ", obj, e)
                return obj


def from_serializable(obj, strict=True):
    """Reverse operation of `to_serializable`.

    Alternatively, if you saved a JSON file using `json.dump` with the `cls=FlaxJSONEncoder`, you can bring it back
    either as:
        >>> json.load(f, object_hook=flax_object_hook)
        >>> from_serializable(json.load(f))
    """
    recursor = partial(from_serializable, strict=strict)
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):  # Named tuple
        return obj._replace(**{k: recursor(getattr(obj, k)) for k in obj._fields})
    elif isinstance(obj, (list, tuple)):
        return obj.__class__(map(recursor, obj))
    elif isinstance(obj, dict):
        try:
            return flax_object_hook({k: recursor(v) for k, v in obj.items()})
        except Exception as e:
            if strict:
                raise e
            else:
                print(
                    f"Error deserializing {obj}: {e}. Skipping deserialization of {obj}."
                )
                return obj
    else:
        return obj


# Convenience functions for working with ml_collections.ConfigDict
# since it's a common use case for this codebase


def from_mlc(obj):
    """Unserializes a `ml_collections.ConfigDict`"""
    return from_serializable(obj.to_dict())


def to_mlc(obj):
    """Convert a serializable object to a `ml_collections.ConfigDict`."""
    from ml_collections import ConfigDict

    return ConfigDict(to_serializable(obj))


def to_mlc_wrapper(fn):
    """Wrapper for ml_collections get_config functions.

    Does two things:
        1. Parses the input string

    """

    @wraps(fn)
    def wrapper(*args, **kwargs):
        def convert_arg(arg):
            try:
                return ast.literal_eval(arg)
            except ValueError:
                return arg

        if len(args) == 1 and isinstance(args[0], str) and len(kwargs) == 0:
            # Being called from the command line
            return to_mlc(fn(*map(convert_arg, args[0].split(":"))))
        else:
            # Being called normally
            return to_mlc(fn(*args, **kwargs))

    return wrapper


def _import(abspath):
    module_name, qualname = abspath.split(":")
    o = importlib.import_module(module_name)
    try:
        for part in qualname.split("."):
            o = getattr(o, part)
    except Exception as e:
        if "." in qualname:
            module_name, _, qualname = qualname.rpartition(".")
            new_name = f"{module_name}:{qualname}"
            print(f"Error importing {abspath}: {e}. Trying alternative path {new_name}")
            return _import(new_name)
        else:
            raise e
    return o


def flax_object_hook(dct):
    dct = dict(dct)
    if "__target__" in dct:
        f = dct.pop("__target__")
        f = _import(f) if isinstance(f, str) else f
        args = dct.pop("_args", ())
        called = dct.pop("__called__", False)
        if called:
            return f(*args, **dct)
        else:
            return partial(f, *args, **dct)

    elif "__importpath__" in dct:  # legacy
        return _import(dct["__importpath__"])

    return dct


loads = partial(json.loads, object_hook=flax_object_hook)
load = partial(json.load, object_hook=flax_object_hook)
dumps = partial(json.dumps, cls=FlaxJSONEncoder)
dump = partial(json.dump, cls=FlaxJSONEncoder)

dumps_short = partial(json.dumps, cls=SuccinctFlaxJSONEncoder)
dump_short = partial(json.dump, cls=SuccinctFlaxJSONEncoder)


def patch():
    json.loads = loads
    json.load = load
    json.dumps = dumps
    json.dump = dump
