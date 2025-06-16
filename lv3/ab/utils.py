import dataclasses
from typing import TypedDict

import einops
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, Float, Int
from lv3.models import big_vision_text_transformer


class MultiViewBatch(TypedDict):
    views: Float[Array, "b n_views h w c"]
    bboxes: Float[Array, "b n_views 4"]


def get_relative_bboxes(
    reference_bbox: Float[Array, "... 4"], other_bboxes: Float[Array, "... 4"]
) -> Float[Array, "... 4"]:
    reference_points = reference_bbox.reshape(reference_bbox.shape[:-1] + (2, 2))
    other_points = other_bboxes.reshape(other_bboxes.shape[:-1] + (2, 2))
    # reshaped to [
    #   [y0, x0],
    #   [y1, x1],
    # ]
    reference_top_left = reference_points[..., 0, :]
    reference_widths = reference_points[..., 1, :] - reference_points[..., 0, :]

    new_points = (other_points - reference_top_left[..., None, :]) / reference_widths[
        ..., None, :
    ]
    return new_points.reshape(new_points.shape[:-2] + (4,))


def _area(bboxes: Float[Array, "... 4"]) -> Float[Array, "..."]:
    points = bboxes.reshape(bboxes.shape[:-1] + (2, 2))
    widths = points[..., 1, :] - points[..., 0, :]
    return jnp.abs(widths[..., 0] * widths[..., 1])


def iou_with_global(bboxes: Float[Array, "... 4"]) -> Float[Array, "..."]:
    area = _area(bboxes)
    intersection = _area(jnp.clip(bboxes, 0, 1))
    union = area + 1 - intersection
    return intersection / union


def get_pairwise_relative_bboxes(
    bboxes: Float[Array, "b n_views 4"],
) -> Float[Array, "b n_views n_views 4"]:
    # outputs[bi, viewi, viewj] = bbox of viewj relative to viewi for batch sample bi
    return jax.vmap(
        jax.vmap(get_relative_bboxes, in_axes=(None, 1), out_axes=1),
        in_axes=(1, None),
        out_axes=1,
    )(bboxes, bboxes)


def get_pairwise_actions(
    bboxes: Float[Array, "b n_views 4"], n=512
) -> Int[Array, "b n_views n_views"]:
    relative_bboxes = get_pairwise_relative_bboxes(bboxes)
    # Tokenize each number into 512 bins uniformly spaced between -3 and 3
    action_descriptions_tokenized = (
        (jnp.clip(relative_bboxes, -3, 3) + 3) * ((n - 1) / 6)
    ).astype(jnp.int32)
    return jnp.clip(action_descriptions_tokenized, 0, n - 1)


class ABDecoder(big_vision_text_transformer.TextModel):
    def __call__(
        self,
        image_tokens: Float[Array, "... l d"],
        action_descriptions: Int[Array, "... n_actions action_length"],
        *,
        train=False,
    ) -> Float[Array, "... n_actions action_length d"]:
        """
        Only special thing this does is that it runs the decoder on all of the actions
        at once (and makes sure the masking is correct)
        """
        # Flatten all leading batch dimensions into a single batch dimension
        batch_dims = image_tokens.shape[:-2]
        image_tokens = einops.rearrange(image_tokens, "... l d -> (...) l d")
        action_descriptions = einops.rearrange(
            action_descriptions,
            "... n_actions action_length -> (...) n_actions action_length",
        )

        n_actions, description_length = action_descriptions.shape[-2:]
        embeddings = self.embedding(action_descriptions)
        positions = jnp.broadcast_to(
            jnp.arange(description_length)[None, None, :], action_descriptions.shape
        )

        # Put all of the actions into a single long sequence
        # So like (bbox1_0, bbox1_1, bbox2_0, bbox2_1, bbox3_0, bbox3_1, ...)
        embeddings = einops.rearrange(
            embeddings,
            "b n_actions action_length d -> b (n_actions action_length) d",
        )
        positions = einops.rearrange(
            positions,
            "b n_actions action_length -> b (n_actions action_length)",
        )
        # Now, we need to make sure each action sees its own tokens
        descriptor_indices = einops.repeat(
            jnp.arange(n_actions * description_length) // description_length,
            "seq_len -> b seq_len",
            b=embeddings.shape[0],
        )
        mask = nn.make_attention_mask(
            descriptor_indices, descriptor_indices, pairwise_fn=jnp.equal
        )

        token_embeddings = self.model(
            embeddings,
            positions,
            attention_mask=mask,
            train=train,
            return_outputs=False,
            encoder_states=image_tokens,
        )

        # Now, we need to split back into per-action
        token_embeddings = einops.rearrange(
            token_embeddings,
            "b (n_actions action_length) d -> b n_actions action_length d",
            n_actions=n_actions,
            action_length=description_length,
        )  # [b, n_actions, action_length, d]

        # Finally, reshape back to the leading batch dimensions
        token_embeddings = jnp.reshape(
            token_embeddings,
            batch_dims + token_embeddings.shape[1:],
        )
        return token_embeddings


def loss_fn(
    q_logits: Float[Array, "b n_views n_views n_annotations"],
    r_logits: Float[Array, "b n_views n_annotations"],
    target_q_logits: Float[Array, "b n_views n_views n_annotations"],
):
    r = jax.nn.softmax(r_logits, axis=-1)
    nv = jax.nn.sigmoid(target_q_logits).max(axis=2)
    targets = 0.5 * r + 0.5 * nv

    loss = optax.sigmoid_binary_cross_entropy(
        logits=q_logits, labels=jax.lax.stop_gradient(targets)
    )
    accuracy = jnp.argmax(q_logits, axis=-1) == jnp.argmax(
        jax.lax.stop_gradient(targets), axis=-1
    )

    return loss.mean(), {
        "accuracy": accuracy.mean(),
        "loss": loss.mean(),
        "q": jax.nn.sigmoid(q_logits).mean(),
        "nv": nv.mean(),
    }
