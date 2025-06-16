# From https://github.com/facebookresearch/dino/blob/main/vision_transformer.py
# Copyright (c) Facebook, Inc. and its affiliates.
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
"""
Mostly copy-paste from timm library.
https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/vision_transformer.py
"""

import math
from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import dataclasses


default_kernel_init = nn.initializers.truncated_normal(stddev=0.02)
default_bias_init = nn.initializers.zeros
Dense = partial(nn.Dense, kernel_init=default_kernel_init, bias_init=default_bias_init)


class DropPath(nn.Module):
    drop_prob: float = 0.0

    def __call__(self, x, train: bool):
        if self.drop_prob == 0.0 or not train:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        print("shape", shape, "keep_prob", keep_prob)
        random_tensor = jax.random.bernoulli(self.make_rng("dropout"), keep_prob, shape)
        output = x / keep_prob * random_tensor
        return output


class Mlp(nn.Module):
    in_features: int
    hidden_features: int = None
    out_features: int = None
    act: callable = partial(jax.nn.gelu, approximate=False)
    drop: float = 0.0

    def setup(self):
        in_features = self.in_features
        out_features = self.out_features or in_features
        hidden_features = self.hidden_features or in_features
        self.fc1 = Dense(hidden_features)
        self.fc2 = Dense(out_features)
        self.drop_module = nn.Dropout(self.drop)

    def __call__(self, x, train: bool):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop_module(x, not train)
        x = self.fc2(x)
        x = self.drop_module(x, not train)
        return x


class Attention(nn.Module):
    dim: int
    num_heads: int = 8
    qkv_bias: bool = False
    qk_scale: float = None
    attn_drop: float = 0.0
    proj_drop: float = 0.0

    def setup(self):
        head_dim = self.dim // self.num_heads
        self.scale = self.qk_scale or head_dim**-0.5

        self.qkv = Dense(self.dim * 3, use_bias=self.qkv_bias)
        self.attn_drop_module = nn.Dropout(self.attn_drop)
        self.proj = Dense(self.dim)
        self.proj_drop_module = nn.Dropout(self.proj_drop)

    def __call__(self, x, train: bool):
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .transpose(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ jnp.swapaxes(k, -2, -1)) * self.scale
        attn = jax.nn.softmax(attn, axis=-1)
        attn = self.attn_drop_module(attn, not train)

        x = jnp.swapaxes((attn @ v), 1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop_module(x, not train)
        return x, attn


class Block(nn.Module):
    dim: int
    num_heads: int
    mlp_ratio: float = 4.0
    qkv_bias: bool = False
    qk_scale: float = None
    drop: float = 0.0
    attn_drop: float = 0.0
    drop_path: float = 0.0
    act: callable = partial(jax.nn.gelu, approximate=False)
    norm_layer: callable = nn.LayerNorm

    def setup(self):
        self.norm1 = self.norm_layer()
        self.attn = Attention(
            self.dim,
            num_heads=self.num_heads,
            qkv_bias=self.qkv_bias,
            qk_scale=self.qk_scale,
            attn_drop=self.attn_drop,
            proj_drop=self.drop,
        )
        if self.drop_path > 0.0:
            self.drop_path_module = DropPath(self.drop_path)
        else:
            self.drop_path_module = lambda *args, **kwargs: args[0]

        self.norm2 = self.norm_layer()
        mlp_hidden_dim = int(self.dim * self.mlp_ratio)
        self.mlp = Mlp(
            in_features=self.dim,
            hidden_features=mlp_hidden_dim,
            act=self.act,
            drop=self.drop,
        )

    def __call__(self, x, train: bool, return_attention=False):
        y, attn = self.attn(self.norm1(x), train=train)
        if return_attention:
            return attn
        x = x + self.drop_path_module(y, train=train)
        x = x + self.drop_path_module(self.mlp(self.norm2(x), train=train), train=train)
        return x


class PatchEmbed(nn.Module):
    """Image to Patch Embedding"""

    img_size: int = 224
    patch_size: int = 16
    in_chans: int = 3
    embed_dim: int = 768

    def setup(self):
        self.proj = nn.Conv(
            self.embed_dim,
            self.patch_size,
            strides=self.patch_size,
            padding="VALID",
            name="proj",
        )

    def __call__(self, x):
        x = self.proj(x)
        n, h, w, c = x.shape
        x = jnp.reshape(x, [n, h * w, c])
        return x


class DinoViT(nn.Module):
    variant: str
    kwargs: dict = dataclasses.field(default_factory=dict)
    image_size: int = 224
    normalization: tuple = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

    def setup(self):
        config = ViTConfig.from_name(self.variant)
        config = dataclasses.replace(config, **self.kwargs)
        print("config", config)
        self.num_features = config.embed_dim
        self.patch_embed = PatchEmbed(
            img_size=self.image_size,
            patch_size=(config.patch_size, config.patch_size),
            in_chans=3,
            embed_dim=config.embed_dim,
        )
        num_patches = (self.image_size // config.patch_size) * (
            self.image_size // config.patch_size
        )

        self.cls_token = self.param(
            "cls_token",
            nn.initializers.truncated_normal(stddev=0.02),
            (1, 1, config.embed_dim),
        )
        self.pos_embed = self.param(
            "pos_embed",
            nn.initializers.truncated_normal(stddev=0.02),
            (1, num_patches + 1, config.embed_dim),
        )
        self.pos_drop = nn.Dropout(config.drop_rate)

        # stochastic depth decay rule
        dpr = np.linspace(0, config.drop_path_rate, config.depth)
        print(dpr)
        self.blocks = [
            Block(
                dim=config.embed_dim,
                num_heads=config.num_heads,
                mlp_ratio=config.mlp_ratio,
                qkv_bias=config.qkv_bias,
                qk_scale=config.qk_scale,
                drop=config.drop_rate,
                attn_drop=config.attn_drop_rate,
                drop_path=dpr[i],
                norm_layer=config.norm_layer,
            )
            for i in range(config.depth)
        ]
        self.norm = config.norm_layer()

    def rescale_pos_embed(self, pos_embed, new_size):
        old_size = int(math.sqrt(pos_embed.shape[1] - 1))
        new_size = int(math.sqrt(new_size - 1))

        square_pos_embed = pos_embed[:, 1:].reshape(old_size, old_size, -1)
        new_pos_embed = jax.image.resize(
            square_pos_embed,
            (new_size, new_size, square_pos_embed.shape[-1]),
            method="bilinear",
        )
        new_pos_embed = new_pos_embed.reshape(1, -1, new_pos_embed.shape[-1])
        return jnp.concatenate([pos_embed[:, :1], new_pos_embed], axis=1)

    def prepare_tokens(self, x, train: bool):
        x = x.astype(jnp.float32) / 255.0
        x = x - jnp.array(self.normalization[0])
        x = x / jnp.array(self.normalization[1])
        x = self.patch_embed(x)  # patch linear embedding
        cls_tokens = jnp.repeat(self.cls_token, x.shape[0], axis=0)
        x = jnp.concatenate([cls_tokens, x], axis=1)
        if x.shape[1] == self.pos_embed.shape[1]:
            pos_embed = self.pos_embed
        else:
            pos_embed = self.rescale_pos_embed(self.pos_embed, x.shape[1])
        x = x + pos_embed
        return self.pos_drop(x, deterministic=not train)

    def __call__(self, x, train: bool = False):
        *batch_dims, h, w, c = x.shape
        x = jnp.reshape(x, [-1, h, w, c])
        x = self.prepare_tokens(x, train)
        for i, blk in enumerate(self.blocks):
            x = blk(x, train)
        x = self.norm(x)
        x = jnp.reshape(x, (*batch_dims, *x.shape[1:]))
        return x

    def get_last_selfattention(self, x, train: bool):
        x = self.prepare_tokens(x, train)
        for i, blk in enumerate(self.blocks):
            if i < len(self.blocks) - 1:
                x = blk(x, train)
            else:
                # return attention of the last block
                return blk(x, train, return_attention=True)

    def get_intermediate_layers(self, x, train: bool, n: int = 1):
        x = self.prepare_tokens(x, train)
        # we return the output tokens from the `n` last blocks
        output = []
        for i, blk in enumerate(self.blocks):
            x = blk(x, train)
            if len(self.blocks) - i <= n:
                output.append(self.norm(x))
        return output

    def get_all(self, x, train: bool):
        outs = []
        x = self.prepare_tokens(x, train)
        outs.append(x)
        for i, blk in enumerate(self.blocks):
            outs.append(blk(x, train, return_attention=True))
            x = blk(x, train)
            outs.append(x)
        x = self.norm(x)
        outs.append(x)
        return outs


@dataclasses.dataclass
class ViTConfig:
    patch_size: int
    embed_dim: int
    depth: int
    num_heads: int
    mlp_ratio: float
    qkv_bias: bool = False
    qk_scale: float = None
    drop_rate: float = 0.0
    attn_drop_rate: float = 0.0
    drop_path_rate: float = 0.0
    norm_layer: callable = nn.LayerNorm

    @classmethod
    def from_name(cls, name: str):
        name, patch_size = name.split("/")
        patch_size = int(patch_size)
        if name == "Ti":
            return ViTConfig(
                patch_size=patch_size,
                embed_dim=192,
                depth=12,
                num_heads=3,
                mlp_ratio=4,
                qkv_bias=True,
            )
        elif name == "S":
            return ViTConfig(
                patch_size=patch_size,
                embed_dim=384,
                depth=12,
                num_heads=6,
                mlp_ratio=4,
                qkv_bias=True,
            )
        elif name == "B":
            return ViTConfig(
                patch_size=patch_size,
                embed_dim=768,
                depth=12,
                num_heads=12,
                mlp_ratio=4,
                qkv_bias=True,
            )
        elif name == "L":
            return ViTConfig(
                patch_size=patch_size,
                embed_dim=1024,
                depth=24,
                num_heads=16,
                mlp_ratio=4,
                qkv_bias=True,
            )
        elif name == "H":
            return ViTConfig(
                patch_size=patch_size,
                embed_dim=1536,
                depth=32,
                num_heads=24,
                mlp_ratio=4,
                qkv_bias=True,
            )
        raise ValueError(f"Unknown model name: {name}")


def from_torch_to_jax(torch_state_dict, image_size: int = 224, patch_size: int = 16):
    import flax
    import torch
    import torch.nn.functional

    def interpolate_pos_encoding(pos_embed, h, w, patch_size):
        npatch = (h // patch_size) * (w // patch_size)
        N = pos_embed.shape[1] - 1
        if npatch == N and w == h:
            return pos_embed

        class_pos_embed = pos_embed[:, 0]
        patch_pos_embed = pos_embed[:, 1:]
        dim = pos_embed.shape[-1]
        w0 = w // patch_size
        h0 = h // patch_size
        # we add a small number to avoid floating point error in the interpolation
        # see discussion at https://github.com/facebookresearch/dino/issues/8
        w0, h0 = w0 + 0.1, h0 + 0.1
        patch_pos_embed = torch.nn.functional.interpolate(
            patch_pos_embed.reshape(
                1, int(math.sqrt(N)), int(math.sqrt(N)), dim
            ).permute(0, 3, 1, 2),
            scale_factor=(w0 / math.sqrt(N), h0 / math.sqrt(N)),
            mode="bicubic",
        )
        assert (
            int(w0) == patch_pos_embed.shape[-2]
            and int(h0) == patch_pos_embed.shape[-1]
        )
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1)

    def translate_key(key):
        key = key.replace("blocks.", "blocks_")
        if "norm" in key:
            return key.replace("weight", "scale")
        else:
            return key.replace("weight", "kernel")

    def translate_weight(weight):
        weight = weight.numpy()
        if weight.ndim == 4:
            return weight.transpose((2, 3, 1, 0))
        elif weight.ndim == 2:
            return weight.T
        else:
            return weight

    flattened_state_dict = {
        translate_key(k): translate_weight(v) for k, v in torch_state_dict.items()
    }
    flattened_state_dict["pos_embed"] = interpolate_pos_encoding(
        flattened_state_dict["pos_embed"], image_size, image_size, patch_size
    )
    return flax.traverse_util.unflatten_dict(flattened_state_dict, sep=".")
