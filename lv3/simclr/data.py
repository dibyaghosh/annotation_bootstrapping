import dataclasses
import itertools
from functools import partial

import tensorflow as tf
import tensorflow_datasets as tfds

from tfds_data import core, decoding
from tfds_data import torch_transforms as transforms


@dataclasses.dataclass
class SimCLRTransform:
    def __call__(self, image, bbox):
        from lv3.simclr import augmentations

        image, bbox = transforms.RandomHorizontalFlip()(image, bbox)
        image = augmentations.simclr_augment(image, flip=False)
        return image, bbox


@dataclasses.dataclass
class SimCLRDatasetProcessor(core.DatasetProcessor):
    image_size: int = 224
    n_views: int = 2

    def train_process(
        self, dataset: tf.data.Dataset, dataset_config: core.DatasetConfig
    ) -> tf.data.Dataset:
        # fmt: off
        transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    self.image_size,
                    scale=(0.08, 1.0),
                    interpolation="bicubic"
                ),
                SimCLRTransform(),
            ]
        )

        def restructure_frame(frame):
            image = frame[dataset_config.image_key]
            outs = [transform(image, None) for _ in range(self.n_views)]
            views = tf.stack([image for image, _ in outs])
            bboxes = tf.stack([bbox for _, bbox in outs])
            return {
                "views": views,
                "bboxes": bboxes
            }

        dataset = dataset.map(restructure_frame, num_parallel_calls=tf.data.AUTOTUNE)
        return dataset

    def val_process(
        self, dataset: tf.data.Dataset, dataset_config: core.DatasetConfig
    ) -> tf.data.Dataset:
        return self.train_process(dataset, dataset_config)
