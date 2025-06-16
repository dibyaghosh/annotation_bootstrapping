import dataclasses
import itertools
from functools import partial

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from tfds_data import core, decoding
from tfds_data import torch_transforms as transforms


@dataclasses.dataclass
class MultiViewDatasetProcessor(core.DatasetProcessor):
    n_views: int = 2
    transform: transforms.ImageAndBBoxTransform = None

    def train_process(
        self, dataset: tf.data.Dataset, dataset_config: core.DatasetConfig
    ) -> tf.data.Dataset:
        # fmt: off
        def restructure_frame(frame):
            image = frame[dataset_config.image_key]
            outs = [self.transform(image, None) for _ in range(self.n_views)]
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
