# Copy-pasted from big_vision.models.vit with minor modifications.
# Copyright 2024 Big Vision Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A refactored and simplified ViT.

However, the names of modules are made to match the old ones for easy loading.
"""

import os
from functools import partial
from typing import Optional, Sequence, Union

import flax
import flax.linen as nn
import flax.training.checkpoints
import jax
import jax.numpy as jnp
import numpy as np
import scipy.ndimage
from absl import logging
import dataclasses
from jaxtyping import Array, Float
from lv3.models import mha as custom_mha


def posemb_sincos_2d(h, w, width, temperature=10_000.0, dtype=jnp.float32):
    """Follows the MoCo v3 logic."""
    y, x = jnp.mgrid[:h, :w]

    assert width % 4 == 0, "Width must be mult of 4 for sincos posemb"
    omega = jnp.arange(width // 4) / (width // 4 - 1)
    omega = 1.0 / (temperature**omega)
    y = jnp.einsum("m,d->md", y.flatten(), omega)
    x = jnp.einsum("m,d->md", x.flatten(), omega)
    pe = jnp.concatenate([jnp.sin(x), jnp.cos(x), jnp.sin(y), jnp.cos(y)], axis=1)
    return jnp.asarray(pe, dtype)[None, :, :]


def get_posemb(self, typ, seqshape, width, name, dtype=jnp.float32):
    if typ == "learn":
        return self.param(
            name,
            nn.initializers.normal(stddev=1 / np.sqrt(width)),
            (1, np.prod(seqshape), width),
            dtype,
        )
    elif typ == "sincos2d":
        return posemb_sincos_2d(*seqshape, width, dtype=dtype)
    else:
        raise ValueError(f"Unknown posemb type: {typ}")


class MlpBlock(nn.Module):
    """Transformer MLP / feed-forward block."""

    mlp_dim: Optional[int] = None  # Defaults to 4x input dim
    dropout: float = 0.0
    dtype_mm: str = "float32"

    @nn.compact
    def __call__(self, x, deterministic=True):
        """Applies Transformer MlpBlock module."""
        inits = dict(
            kernel_init=nn.initializers.xavier_uniform(),
            bias_init=nn.initializers.normal(stddev=1e-6),
        )

        n, l, d = x.shape  # pylint: disable=unused-variable
        x = nn.Dense(self.mlp_dim or 4 * d, dtype=self.dtype_mm, **inits)(x)
        x = nn.gelu(x)
        x = nn.Dropout(rate=self.dropout)(x, deterministic)
        x = nn.Dense(d, dtype=self.dtype_mm, **inits)(x)
        return x


class DropPath(nn.Module):
    """Used in DINO"""

    rate: float = 0.0

    @nn.compact
    def __call__(self, x: Float[Array, "b ..."], deterministic=True):
        if self.rate == 0.0 or deterministic:
            return x
        keep_prob = 1 - self.rate
        shape = (x.shape[0],) + (1,) * (
            x.ndim - 1
        )  # work with diff dim tensors, not just 2D ConvNets
        random_tensor = jax.random.bernoulli(self.make_rng("dropout"), keep_prob, shape)
        output = (x / keep_prob) * random_tensor
        return output


class Encoder1DBlock(nn.Module):
    """Single transformer encoder block (MHSA + MLP)."""

    mlp_dim: Optional[int] = None  # Defaults to 4x input dim
    num_heads: int = 12
    dropout: float = 0.0
    drop_path: float = 0.0
    dtype_mm: str = "float32"

    @nn.compact
    def __call__(self, x, deterministic=True, attention_mask=None):
        input_x = x
        out = {}
        x = nn.with_logical_constraint(x, ("act_batch", "act_len", "act_emb"))
        y = nn.LayerNorm()(x)
        y = out["sa"] = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            kernel_init=nn.initializers.xavier_uniform(),
            deterministic=deterministic,
            dtype=self.dtype_mm,
        )(y, y, mask=attention_mask)
        y = nn.with_logical_constraint(y, ("act_batch", "act_len", "act_emb"))
        y = nn.Dropout(rate=self.dropout)(y, deterministic)
        y = DropPath(rate=self.drop_path)(y, deterministic)
        x = out["+sa"] = x + y

        y = nn.LayerNorm()(x)
        y = out["mlp"] = MlpBlock(
            mlp_dim=self.mlp_dim,
            dropout=self.dropout,
            dtype_mm=self.dtype_mm,
        )(y, deterministic)
        y = nn.with_logical_constraint(y, ("act_batch", "act_len", "act_emb"))
        y = nn.Dropout(rate=self.dropout)(y, deterministic)
        y = DropPath(rate=self.drop_path)(y, deterministic)
        x = out["+mlp"] = x + y
        x = nn.with_logical_constraint(x, ("act_batch", "act_len", "act_emb"))
        return x, out


class Encoder(nn.Module):
    """Transformer Model Encoder for sequence to sequence translation."""

    depth: int
    mlp_dim: Optional[int] = None  # Defaults to 4x input dim
    num_heads: int = 12
    dropout: float = 0.0
    drop_path: float = 0.0
    scan: bool = False
    remat_policy: str = "nothing_saveable"
    dtype_mm: str = "float32"

    @nn.compact
    def __call__(self, x, deterministic=True, attention_mask=None):
        out = {}

        if self.scan:
            assert self.drop_path == 0.0, "Drop path must be 0.0 for scan!"
            block = nn.remat(
                Encoder1DBlock,
                prevent_cse=False,
                static_argnums=(2,),  # 0=self, 2=deterministic
                policy=getattr(jax.checkpoint_policies, self.remat_policy, None),
            )
            x, scan_out = nn.scan(
                block,
                variable_axes={"params": 0},
                split_rngs={"params": True, "dropout": True},
                in_axes=nn.broadcast,
                length=self.depth,
            )(
                name="encoderblock",
                dtype_mm=self.dtype_mm,
                mlp_dim=self.mlp_dim,
                num_heads=self.num_heads,
                dropout=self.dropout,
                drop_path=self.drop_path,
            )(x, deterministic, attention_mask)
            for lyr in range(self.depth):
                out[f"block{lyr:02d}"] = jax.tree.map(lambda o, l=lyr: o[l], scan_out)
        else:
            # Input Encoder
            for lyr in range(self.depth):
                block_cur = Encoder1DBlock(
                    name=f"encoderblock_{lyr}",
                    dtype_mm=self.dtype_mm,
                    mlp_dim=self.mlp_dim,
                    num_heads=self.num_heads,
                    dropout=self.dropout,
                    drop_path=self.drop_path * (lyr / (self.depth - 1)),
                )
                x, out[f"block{lyr:02d}"] = block_cur(x, deterministic, attention_mask)
            out["pre_ln"] = x  # Alias for last block, but without the number in it.

        return nn.LayerNorm(name="encoder_norm")(x), out


class MAPHead(nn.Module):
    """Multihead Attention Pooling."""

    mlp_dim: Optional[int] = None  # Defaults to 4x input dim
    num_heads: int = 12

    @nn.compact
    def __call__(self, x):
        # TODO
        n, l, d = x.shape  # pylint: disable=unused-variable
        probe = self.param(
            "probe", nn.initializers.xavier_uniform(), (1, 1, d), x.dtype
        )
        probe = jnp.tile(probe, [n, 1, 1])

        x = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads, kernel_init=nn.initializers.xavier_uniform()
        )(probe, x)

        # TODO: dropout on head?
        y = nn.LayerNorm()(x)
        x = x + MlpBlock(mlp_dim=self.mlp_dim)(y)
        return x[:, 0]


class _Model(nn.Module):
    """ViT model."""

    transformer_factory: callable
    patch_size: Sequence[int] = (16, 16)
    width: int = 768
    posemb: str = "learn"  # Can also be "sincos2d"
    embedding_dropout: float = 0.0
    dtype_mm: str = "float32"
    num_cls_tokens: int = 0

    @nn.compact
    def __call__(
        self, image, *, train=False, return_outputs=False, **transformer_kwargs
    ):
        out = {}

        *batch_dims, h, w, c = image.shape
        image = jnp.reshape(image, (-1, h, w, c))

        image = (image / 255.0) * 2.0 - 1.0
        image = jnp.asarray(image, self.dtype_mm)

        # Patch extraction
        x = out["stem"] = nn.Conv(
            self.width,
            self.patch_size,
            strides=self.patch_size,
            padding="VALID",
            name="embedding",
            dtype=self.dtype_mm,
        )(image)

        n, h, w, c = x.shape
        x = jnp.reshape(x, [n, h * w, c])

        # Add posemb before adding extra token.
        x = out["with_posemb"] = x + get_posemb(
            self, self.posemb, (h, w), c, "pos_embedding", x.dtype
        )

        if self.num_cls_tokens > 0:
            cls = self.param(
                "cls", nn.initializers.zeros, (1, self.num_cls_tokens, c), x.dtype
            )
            x = jnp.concatenate([jnp.tile(cls, [n, 1, 1]), x], axis=1)

        n, l, c = x.shape  # pylint: disable=unused-variable
        x = nn.Dropout(rate=self.embedding_dropout)(x, not train)

        x, out["encoder"] = self.transformer_factory(name="Transformer")(
            x, deterministic=not train, **transformer_kwargs
        )

        out["encoded"] = x

        if self.num_cls_tokens > 0:
            out["cls"] = x[:, : self.num_cls_tokens]
            out["2d"] = x[:, self.num_cls_tokens :]
        else:
            out["2d"] = x

        x = jnp.reshape(x, (*batch_dims, *x.shape[1:]))
        if return_outputs:
            out = {
                k: jnp.reshape(v, (*batch_dims, *v.shape[1:])) for k, v in out.items()
            }
            return x, out
        return x


class TransformerHead(nn.Module):
    """Head for the transformer model."""

    hidden_dims: Sequence[int]
    pool_type: str = "gap"
    num_heads: int = 12
    mlp_dim: Optional[int] = None  # Defaults to 4x input dim
    num_cls_tokens: int = 0
    rep_size: Union[int, bool] = False
    activations: callable = nn.tanh
    head_zeroinit: bool = False

    @nn.compact
    def __call__(self, tokens, train=True):
        x = tokens
        *batch_dims, l, d = x.shape
        x = jnp.reshape(x, (-1, l, d))

        if self.pool_type == "map":
            x = MAPHead(num_heads=self.num_heads, mlp_dim=self.mlp_dim)(x)
        elif self.pool_type == "gap":
            x = x[:, self.num_cls_tokens :]
            x = jnp.mean(x, axis=1)
        elif self.pool_type == "cls":
            x = x[:, : self.num_cls_tokens]
            x = jnp.mean(x, axis=1)

        if self.rep_size:
            rep_size = x.shape[-1] if self.rep_size is True else self.rep_size
            hid = nn.Dense(rep_size, name="pre_logits")
            x = nn.tanh(hid(x))

        for i, dim in enumerate(self.hidden_dims, 1):
            if i == len(self.hidden_dims) and self.head_zeroinit:
                kw = {"kernel_init": nn.initializers.zeros}
            else:
                kw = {}
            x = nn.Dense(dim, **kw)(x)
            if i < len(self.hidden_dims):
                x = self.activations(x)

        x = jnp.reshape(x, (*batch_dims, *x.shape[1:]))
        return x


# def ViTEncoder(*, variant=None, **kw):  # pylint: disable=invalid-name
#     """Factory function, because linen really don't like what I'm doing!"""
#     all_kwargs = {**decode_variant(variant), **kw}
#     transformer_factory = all_kwargs.pop("transformer_factory", Encoder)

#     model_kwargs = [
#         "patch_size",
#         "width",
#         "posemb",
#         "dropout",
#         "num_cls_tokens",
#     ]
#     model_kwargs = {k: all_kwargs[k] for k in all_kwargs if k in model_kwargs}
#     transformer_kwargs = {k: all_kwargs[k] for k in all_kwargs if k not in model_kwargs}
#     transformer_factory = partial(transformer_factory, **transformer_kwargs)
#     print("transformer_factory", transformer_factory)
#     print(model_kwargs)
#     return _Model(transformer_factory, **model_kwargs)


class ViTEncoder(nn.Module):
    """Convenience wrapper that allows us to directly pass in a variant string (especially on the command line)."""

    variant: str
    kwargs: dict = dataclasses.field(default_factory=dict)

    def setup(self):
        all_kwargs = {**decode_variant(self.variant), **self.kwargs}
        transformer_factory = all_kwargs.pop("transformer_factory", Encoder)

        model_kwargs = [
            "patch_size",
            "width",
            "posemb",
            "embedding_dropout",
            "num_cls_tokens",
        ]
        model_kwargs = {k: all_kwargs[k] for k in all_kwargs if k in model_kwargs}
        transformer_kwargs = {
            k: all_kwargs[k] for k in all_kwargs if k not in model_kwargs
        }
        transformer_factory = partial(transformer_factory, **transformer_kwargs)
        print("transformer_factory", transformer_factory)
        print(model_kwargs)
        self.model = _Model(transformer_factory, **model_kwargs)
        nn.share_scope(self.model, self)

    def __call__(
        self, image, *, train=False, return_outputs=False, **transformer_kwargs
    ):
        return self.model(
            image, train=train, return_outputs=return_outputs, **transformer_kwargs
        )


def decode_variant(variant):
    """Converts a string like "B" or "B/32" into a params dict."""
    if variant is None:
        return {}

    v, patch = variant, {}
    if "/" in variant:
        v, patch = variant.split("/")
        patch = {"patch_size": (int(patch), int(patch))}

    return {
        # pylint:disable=line-too-long
        # Reference: Table 2 of https://arxiv.org/abs/2106.04560.
        "width": {
            "mu": 32,
            "Ti": 192,
            "S": 384,
            "M": 512,
            "B": 768,
            "L": 1024,
            "So400m": 1152,
            "H": 1280,
            "g": 1408,
            "g-opt": 1536,
            "G": 1664,
            "G-opt": 1536,
            "e": 1792,
        }[v],
        "depth": {
            "mu": 1,
            "Ti": 12,
            "S": 12,
            "M": 12,
            "B": 12,
            "L": 24,
            "So400m": 27,
            "H": 32,
            "g": 40,
            "g-opt": 40,
            "G": 48,
            "G-opt": 48,
            "e": 56,
        }[v],
        "mlp_dim": {
            "mu": 128,
            "Ti": 768,
            "S": 1536,
            "M": 2048,
            "B": 3072,
            "L": 4096,
            "So400m": 4304,
            "H": 5120,
            "g": 6144,
            "g-opt": 6144,
            "G": 8192,
            "G-opt": 8192,
            "e": 15360,
        }[v],
        "num_heads": {
            "mu": 2,
            "Ti": 3,
            "S": 6,
            "M": 8,
            "B": 12,
            "L": 16,
            "So400m": 16,
            "H": 16,
            "g": 16,
            "g-opt": 16,
            "G": 16,
            "G-opt": 16,
            "e": 16,
        }[v],
        # pylint:enable=line-too-long
        **patch,
    }


def resample_posemb(old, new):
    """This function implements "high-res finetuning" for transformer models."""
    # Rescale the grid of position embeddings. Param shape is (1,N,1024)
    if old.shape == new.shape:
        return old

    logging.info("ViT: resize %s to %s", old.shape, new.shape)
    gs_old = int(np.sqrt(old.shape[1]))
    gs_new = int(np.sqrt(new.shape[1]))
    logging.info("ViT: grid-size from %s to %s", gs_old, gs_new)
    grid = old.reshape(gs_old, gs_old, -1)

    zoom = (gs_new / gs_old, gs_new / gs_old, 1)
    grid = scipy.ndimage.zoom(grid, zoom, order=1)
    grid = grid.reshape(1, gs_new * gs_new, -1)
    return grid
