import dataclasses
from functools import partial, partialmethod
from typing import Literal

import tensorflow as tf
import tensorflow_datasets as tfds

from tfds_data import augmentations as augs
from tfds_data import core, decoding, text, utils
from tfds_data import torch_transforms as transforms
import logging

AUTOTUNE = tf.data.AUTOTUNE


@dataclasses.dataclass
class CLIPDatasetConfig(core.DatasetConfig):
    caption_key: str | None = None


@dataclasses.dataclass
class CLIPDatasetProcessor(core.DatasetProcessor):
    transform: transforms.ImageAndBBoxTransform = None
    val_transform: transforms.ImageAndBBoxTransform = None
    tokenizer: text.Tokenizer | None = None

    def _process(
        self,
        dataset: tf.data.Dataset,
        dataset_config: CLIPDatasetConfig,
        train: bool,
    ) -> tf.data.Dataset:
        dataset = dataset.filter(
            partial(utils.common_image_filter, image_key=dataset_config.image_key)
        )
        dataset = dataset.map(
            partial(self._restructure_frame, dataset_config=dataset_config),
            num_parallel_calls=AUTOTUNE,
        )

        if len(dataset.element_spec["text"].shape) > 0:
            logging.info("Filtering empty captions")
            dataset = dataset.filter(lambda frame: tf.shape(frame["text"])[0] > 0)
            logging.info("Sampling random captions")
            dataset = utils.sample_choice(dataset, ["text"])

        dataset = dataset.map(
            partial(self._decode_image, train=train), num_parallel_calls=AUTOTUNE
        )
        if self.tokenizer:
            self.tokenizer.setup()  # Needs to be setup outside of ds.map()
            dataset = dataset.map(self._tokenize, num_parallel_calls=AUTOTUNE)

        return dataset

    def _restructure_frame(self, frame, dataset_config: CLIPDatasetConfig):
        frame = utils.flatten_dict(frame, sep="/")
        return {
            "image": frame[dataset_config.image_key],
            "text": frame[dataset_config.caption_key],
        }

    def _decode_image(self, frame, train: bool):
        transform = self.transform if train else self.val_transform
        frame["image"], frame["bbox"] = transform(frame["image"], None)
        return frame

    def _tokenize(self, frame: dict):
        frame["text"] = self.tokenizer.tokenize(frame.pop("text"))
        frame["text"]["output_mask"] = frame["text"]["attention_mask"]
        return frame

    train_process = partialmethod(_process, train=True)
    val_process = partialmethod(_process, train=False)


@dataclasses.dataclass
class RocketCLIPDatasetProcessor(CLIPDatasetProcessor):
    strong_transform: transforms.ImageAndBBoxTransform = None
    n_strong_views: int = 2

    def _decode_image(self, frame, train: bool):
        if train:
            frame["image"], frame["bbox"] = self.transform(frame["image"], None)
            outs = [
                self.strong_transform(frame["image"], None)
                for _ in range(self.n_strong_views)
            ]
            strong_views = tf.stack([out[0] for out in outs], axis=0)
            strong_bboxes = tf.stack([out[1] for out in outs], axis=0)
            frame["views"] = strong_views
            frame["bboxes"] = strong_bboxes
        else:
            frame["image"], frame["bbox"] = self.val_transform(frame["image"], None)
            frame["views"] = tf.repeat(
                frame["image"][None], self.n_strong_views, axis=0
            )
            frame["bboxes"] = tf.repeat(
                frame["bbox"][None], self.n_strong_views, axis=0
            )
        return frame
