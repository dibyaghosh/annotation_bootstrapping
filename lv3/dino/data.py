import tensorflow as tf
import tensorflow_datasets as tfds
from tfds_data import core, decoding
from tfds_data import torch_transforms as transforms
import dataclasses
from functools import partial
import itertools


@dataclasses.dataclass
class DINODatasetProcessor(core.DatasetProcessor):
    global_image_size: int = 224
    local_image_size: int = 96
    n_local_views: int = 8

    global_crops_scale: tuple[float, float] = (0.4, 1.0)
    local_crops_scale: tuple[float, float] = (0.05, 0.4)

    def train_process(
        self, dataset: tf.data.Dataset, dataset_config: core.DatasetConfig
    ) -> tf.data.Dataset:
        # fmt: off
        flip_and_color_jitter = transforms.Compose([ 
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply(
                transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1),
                p=0.8,
            ),
            transforms.RandomApply(
                transforms.ToGrayscale(), p=0.2
            ),
        ])
        # fmt: on
        global_transfo1 = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    self.global_image_size,
                    scale=self.global_crops_scale,
                    interpolation="bicubic",
                ),
                flip_and_color_jitter,
                transforms.GaussianBlur(p=1.0),
            ]
        )
        global_transfo2 = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    self.global_image_size,
                    scale=self.global_crops_scale,
                    interpolation="bicubic",
                ),
                flip_and_color_jitter,
                transforms.GaussianBlur(p=0.1),
                transforms.RandomApply(transforms.Solarize(), p=0.2),
            ]
        )
        local_transfo = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    self.local_image_size,
                    scale=self.local_crops_scale,
                    interpolation="bicubic",
                ),
                flip_and_color_jitter,
                transforms.GaussianBlur(p=0.5),
            ]
        )

        def restructure_frame(frame):
            image = frame[dataset_config.image_key]
            global_outs = [global_transfo1(image, None), global_transfo2(image, None)]
            local_outs = [local_transfo(image, None) for _ in range(self.n_local_views)]
            global_views = tf.stack([image for image, _ in global_outs])
            global_bboxes = tf.stack([bbox for _, bbox in global_outs])
            local_views = tf.stack([image for image, _ in local_outs])
            local_bboxes = tf.stack([bbox for _, bbox in local_outs])
            return {
                "global_views": global_views,
                "global_bboxes": global_bboxes,
                "local_views": local_views,
                "local_bboxes": local_bboxes,
            }

        dataset = dataset.map(restructure_frame, num_parallel_calls=tf.data.AUTOTUNE)
        return dataset

    def val_process(
        self, dataset: tf.data.Dataset, dataset_config: core.DatasetConfig
    ) -> tf.data.Dataset:
        return self.train_process(dataset, dataset_config)
