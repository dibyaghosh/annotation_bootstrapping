import ml_collections
from lv3.serialization import to_mlc_wrapper
from functools import partial


@to_mlc_wrapper
def get_config(dataset_name: str = "cc12m"):
    from lv3.clip import data as clip_data
    from lv3.clip import agent as clip_agent
    from lv3 import models
    from tfds_data import torch_transforms as transforms
    from tfds_data import text
    import tfds_data
    import lv3.datasets
    from lv3.utils import tx_utils

    task = clip_data.CLIPDatasetProcessor(
        transform=transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
        val_transform=transforms.Compose(
            [transforms.Decode(), transforms.Resize(256), transforms.CenterCrop(224)]
        ),
        tokenizer=text.create_tokenizer(
            "c4_en", add_eos=True, add_bos=True, max_len=32
        ),
    )

    model = clip_agent.ContrastiveImageTextModel(
        backbone=models.ViTEncoder(variant="S/16", kwargs={"posemb": "sincos2d"}),
        image_pooling="gap",
        projection_head=clip_agent.ClipHead((256,)),
        text_backbone=models.TextModel(
            variant="S",
            vocab_size=32_768,
            kwargs={"dropout": 0.0},
            autoregressive=True,
        ),
        text_pooling="final",
        text_projection_head=clip_agent.ClipHead((256,)),
        scaling_init=1 / 0.07,
        bias_init=0.0,
    )

    tx_factory = partial(
        tx_utils.default_tx,
        warmup_steps=12_000_000 // 4096,  # ~1epoch on CC12m
        peak_lr=1e-3,
        weight_decay=0.1,
        max_grad_norm=None,
        b2=0.98,
    )

    return {
        "agent": partial(clip_agent.create_learner, model=model, tx_factory=tx_factory),
        "dataset": partial(
            tfds_data.create_datasets,
            dataset_config=lv3.datasets.get_dataset(dataset_name),
            processor=task,
            batch_size=4096,
        ),
    }
