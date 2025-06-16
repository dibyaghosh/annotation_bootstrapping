from functools import partial

import ml_collections
from lv3.serialization import from_mlc, to_mlc_wrapper


@to_mlc_wrapper
def get_config(dataset_name: str = "cc12m"):
    # How to run
    import copy

    import lv3.ab.ab_clip as ab_clip_agent
    import lv3.ab.data
    import lv3.clip
    import lv3.datasets
    import lv3.mae.config
    import lv3.models
    import lv3.simclr
    import tfds_data
    from lv3.clip_ssl import clip_simclr_agent
    from lv3.mae import masked_encoder
    from lv3.utils import tx_utils
    from tfds_data import torch_transforms as transforms

    ############################################################
    # Dataset
    ############################################################
    clip_config = lv3.clip.config.get_config.__wrapped__(dataset_name)
    clip_dataset_kwargs = clip_config["dataset"].keywords

    flip_and_color_jitter = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply(
                transforms.ColorJitter(
                    brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1
                ),
                p=0.8,
            ),
            transforms.RandomApply(transforms.ToGrayscale(), p=0.2),
        ]
    )
    local_transfo = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                224,
                scale=(0.05, 0.5),
                interpolation="bicubic",
            ),
            flip_and_color_jitter,
            transforms.GaussianBlur(p=0.5),
        ]
    )
    ab_task = lv3.ab.data.MultiViewDatasetProcessor(
        n_views=8,
        transform=local_transfo,  # transforms.RandomResizedCrop(192, scale=(0.05, 0.5)),
    )

    ab_dataset_kwargs = {
        "dataset_config": lv3.datasets.get_dataset(dataset_name),
        "processor": ab_task,
        "batch_size": 512,
    }

    dataset = partial(
        lv3.datasets.create_joint_datasets,
        clip=clip_dataset_kwargs,
        ab=ab_dataset_kwargs,
    )

    ############################################################
    # Model
    ############################################################
    clip_model = clip_config["agent"].keywords["model"]

    model = ab_clip_agent.ABCLIPModel(
        backbone=clip_model.backbone,
        # CLIP Specific
        image_pooling=clip_model.image_pooling,
        projection_head=clip_model.projection_head,
        text_backbone=clip_model.text_backbone,
        text_pooling=clip_model.text_pooling,
        text_projection_head=clip_model.text_projection_head,
        scaling_init=clip_model.scaling_init,
        bias_init=clip_model.bias_init,
        # DINO Specific
        ab_projection_head=copy.deepcopy(clip_model.projection_head),
        ab_text_projection_head=copy.deepcopy(clip_model.text_projection_head),
        ab_decoder=ab_clip_agent.ab_utils.ABDecoder(
            variant="S",
            vocab_size=1024,
            kwargs={"dropout": 0.1},
            autoregressive=False,
        ),
    )

    ############################################################
    # Optimizer
    ############################################################

    tx_factory = partial(
        tx_utils.default_tx,
        warmup_steps=12_000_000 // 4096,  # ~1epoch on CC12m
        peak_lr=3e-3,
        weight_decay=0.1,
        max_grad_norm=None,
        b2=0.98,
    )

    ############################################################
    # All together now
    ############################################################

    return {
        "agent": partial(
            ab_clip_agent.create_learner,
            model=model,
            tx_factory=tx_factory,
            loss_ratio=1.0,
            momentum_teacher=0.996,
        ),
        "dataset": dataset,
    }
