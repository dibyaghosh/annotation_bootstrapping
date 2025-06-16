# from: https://raw.githubusercontent.com/google-research/big_vision/refs/heads/main/big_vision/models/proj/image_text/text_transformer.py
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

"""Transformer encoders for text, similar to CLIP."""

import dataclasses
from functools import partial
from typing import Any, TypedDict, Optional

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Int, Float

from lv3.models import big_vision_vit as vit
from lv3.models import mha as custom_mha
from lv3.models import decoding
import flax


class TokenizedInputs(TypedDict):
    input_ids: Int[Array, "b l"]
    attention_mask: Int[Array, "b l"]
    prefix_mask: Optional[Int[Array, "b l"]]


class _Model(nn.Module):
    transformer: nn.Module
    width: int
    max_len: int = 77

    def setup(self):
        self.posemb = self.param(
            "pos_embedding",
            nn.initializers.normal(stddev=1 / np.sqrt(self.width)),
            (self.max_len, self.width),
        )

    def __call__(
        self,
        embeddings: Int[Array, "b l width"],
        positions: Int[Array, "b l"],
        attention_mask: Int[Array, " b #heads l ?"],
        *,
        train: bool,
        return_outputs=False,
        **transformer_kwargs,
    ):
        out = {}
        x = out["input"] = embeddings
        # Add posemb
        posemb = out["posemb"] = self.posemb[positions]
        x = out["pre_transformer"] = x + posemb

        self.sow("intermediates", "posemb", posemb)
        self.sow("intermediates", "pre_transformer", x)
        self.sow("intermediates", "attention_mask", attention_mask)

        x, encoder_out = self.transformer(
            x,
            train=train,
            attention_mask=attention_mask,
            **transformer_kwargs,
        )
        out.update({"transformed": x, **encoder_out})
        if return_outputs:
            return x, out
        else:
            return x


class Decoder1DBlock(nn.Module):
    """Single transformer encoder block (MHSA + MLP)."""

    mlp_dim: int | None = None  # Defaults to 4x input dim
    num_heads: int = 12
    dropout: float = 0.0
    dtype_mm: str = "float32"

    @nn.compact
    def __call__(
        self,
        x,
        encoder_states,
        deterministic,
        attention_mask=None,
        encoder_attention_mask=None,
        sampling=False,
    ):
        out = {}
        x = nn.with_logical_constraint(x, ("act_batch", "act_len", "act_emb"))
        y = nn.LayerNorm()(x)
        y = out["sa"] = custom_mha.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            kernel_init=nn.initializers.xavier_uniform(),
            deterministic=deterministic,
            dtype=self.dtype_mm,
        )(y, y, mask=attention_mask, sampling=sampling)
        y = nn.with_logical_constraint(y, ("act_batch", "act_len", "act_emb"))
        y = nn.Dropout(rate=self.dropout)(y, deterministic)
        x = out["+sa"] = x + y

        # Cross-attention block.
        if encoder_states is not None:
            y = nn.LayerNorm()(x)
            y = out["ca"] = nn.MultiHeadDotProductAttention(
                num_heads=self.num_heads,
                kernel_init=nn.initializers.xavier_uniform(),
                deterministic=deterministic,
                dtype=self.dtype_mm,
            )(y, encoder_states, mask=encoder_attention_mask)
            y = nn.with_logical_constraint(y, ("act_batch", "act_len", "act_emb"))
            y = nn.Dropout(rate=self.dropout)(y, deterministic=deterministic)
            x = out["+ca"] = x + y

        y = nn.LayerNorm()(x)
        y = out["mlp"] = vit.MlpBlock(
            mlp_dim=self.mlp_dim,
            dropout=self.dropout,
            dtype_mm=self.dtype_mm,
        )(y, deterministic=deterministic)
        y = nn.with_logical_constraint(y, ("act_batch", "act_len", "act_emb"))
        y = nn.Dropout(rate=self.dropout)(y, deterministic=deterministic)
        x = out["+mlp"] = x + y
        x = nn.with_logical_constraint(x, ("act_batch", "act_len", "act_emb"))
        return x, out


class Decoder(nn.Module):
    """Also attends to encoder states (useful for a VQA model)."""

    depth: int
    mlp_dim: int | None = None  # Defaults to 4x input dim
    num_heads: int = 12
    dropout: float = 0.0
    scan: bool = False
    remat_policy: str = "nothing_saveable"
    dtype_mm: str = "float32"

    @nn.compact
    def __call__(
        self,
        x,
        encoder_states,
        train=True,
        attention_mask=None,
        encoder_attention_mask=None,
        sampling=False,
    ):
        deterministic = not train
        out = {}

        if self.scan:
            block = nn.remat(
                Decoder1DBlock,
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
                name="decoderblock",
                dtype_mm=self.dtype_mm,
                mlp_dim=self.mlp_dim,
                num_heads=self.num_heads,
                dropout=self.dropout,
            )(
                x,
                encoder_states,
                deterministic,
                attention_mask,
                encoder_attention_mask,
                sampling,
            )
            for lyr in range(self.depth):
                out[f"block{lyr:02d}"] = jax.tree.map(lambda o, l=lyr: o[l], scan_out)
        else:
            # Input Encoder
            for lyr in range(self.depth):
                block_cur = Decoder1DBlock(
                    name=f"decoderblock_{lyr}",
                    dtype_mm=self.dtype_mm,
                    mlp_dim=self.mlp_dim,
                    num_heads=self.num_heads,
                    dropout=self.dropout,
                )
                x, out[f"block{lyr:02d}"] = block_cur(
                    x,
                    encoder_states,
                    deterministic,
                    attention_mask,
                    encoder_attention_mask,
                    sampling,
                )
            out["pre_ln"] = x  # Alias for last block, but without the number in it.

        return nn.LayerNorm(name="encoder_norm")(x), out


class TextModel(nn.Module):
    """Convenience wrapper."""

    variant: str
    vocab_size: int
    kwargs: dict = dataclasses.field(default_factory=dict)
    transformer_factory: type[nn.Module] = Decoder
    autoregressive: bool = False

    def setup(self):
        kwargs = {**vit.decode_variant(self.variant), **self.kwargs}
        width = kwargs.pop("width")
        model_kwargs = {"width": width, "max_len": kwargs.pop("max_len", 77)}
        transformer = self.transformer_factory(**kwargs)
        self.model = _Model(transformer, **model_kwargs)
        self.embedding = nn.Embed(num_embeddings=self.vocab_size, features=width)
        nn.share_scope(self.model, self)

    def __call__(
        self,
        text: TokenizedInputs,
        encoder_states: Optional[Float[Array, "b li d"]] = None,
        *,
        train=False,
        return_outputs=False,
        **transformer_kwargs,
    ):
        input_ids = text["input_ids"]
        embeddings = self.embedding(input_ids)
        attention_mask = text.get("attention_mask", jnp.ones_like(input_ids))
        positions = jnp.cumsum(attention_mask, axis=1)

        mask = transformer_kwargs.pop("attention_mask", None)
        if self.autoregressive:
            mask = nn.combine_masks(mask, nn.make_causal_mask(input_ids))
        mask = nn.combine_masks(mask, attention_mask[:, None, None, :])

        return self.model(
            embeddings,
            positions,
            attention_mask=mask,
            train=train,
            return_outputs=return_outputs,
            **transformer_kwargs,
            encoder_states=encoder_states,
        )


class LLM(TextModel):
    autoregressive: bool = True

    def __call__(
        self,
        text: TokenizedInputs,
        encoder_states: Optional[Float[Array, "b li d"]] = None,
        *,
        train=False,
        return_outputs=False,
        **transformer_kwargs,
    ):
        assert self.autoregressive, "LLM must be autoregressive"
        transformer_embeddings, outputs = super().__call__(
            text,
            encoder_states=encoder_states,
            train=train,
            return_outputs=True,
            **transformer_kwargs,
        )
        logits = self.embedding.attend(transformer_embeddings)

        if return_outputs:
            return logits, outputs
        else:
            return logits

    def sample(
        self,
        text: TokenizedInputs,
        encoder_states: Optional[Float[Array, "b li d"]] = None,
        *,
        key: jax.random.PRNGKey,
        temperature: float = 1.0,
    ) -> tuple[Int[Array, "b l"], Int[Array, "b l vocab_size"]]:
        unbound_transformer, tparams = self.model.unbind()
        unbound_embedding, eparams = self.embedding.unbind()
        temperature = jnp.clip(temperature, 1e-6, 1e6)

        def prefill_cache_fn(
            encoder_states, input_ids, prefix_mask, attention_mask, max_decode_len
        ):
            bs, l = input_ids.shape
            embeddings = unbound_embedding.apply(eparams, input_ids)
            positions = jnp.cumsum(attention_mask, axis=1)
            mask = jnp.broadcast_to(attention_mask[:, None, None, :], (bs, 1, l, l))
            mask = jnp.concatenate(
                [mask, jnp.ones_like(mask, shape=(bs, 1, l, max_decode_len))], axis=-1
            )
            out, new_cache = unbound_transformer.apply(
                tparams,
                embeddings=embeddings,
                positions=positions,
                attention_mask=mask,
                encoder_states=encoder_states,
                train=False,
                mutable=["cache"],
            )
            logits = unbound_embedding.apply(eparams, out, method="attend")

            new_cache["positions"] = positions[:, -1:] + 1
            new_cache["attention_mask"] = mask[:, :, -1:]
            new_cache["encoder_states"] = encoder_states
            return logits / temperature, new_cache

        def next_token_fn(input_ids: Int[Array, "b 1"], cache: dict):
            embeddings = unbound_embedding.apply(eparams, input_ids)
            cache, positions = flax.core.pop(cache, "positions")
            cache, attention_mask = flax.core.pop(cache, "attention_mask")
            cache, encoder_states = flax.core.pop(cache, "encoder_states")
            out, new_cache = unbound_transformer.apply(
                {**tparams, **cache},
                embeddings=embeddings,
                positions=positions,
                attention_mask=attention_mask,
                encoder_states=encoder_states,
                train=False,
                mutable=["cache"],
            )
            logits = unbound_embedding.apply(eparams, out, method="attend")
            new_cache["positions"] = positions + 1
            new_cache["attention_mask"] = attention_mask
            new_cache["encoder_states"] = encoder_states
            return logits / temperature, new_cache

        sampled_tokens, sampled_logits = decoding.decode_infill(
            prefill_cache_fn=prefill_cache_fn,
            next_token_fn=next_token_fn,
            encoder_states=encoder_states,
            input_ids=text["input_ids"],
            prefix_mask=text.get("prefix_mask", jnp.zeros_like(text["input_ids"])),
            attention_mask=text.get("attention_mask", jnp.ones_like(text["input_ids"])),
            key=key,
        )
        return sampled_tokens, sampled_logits
