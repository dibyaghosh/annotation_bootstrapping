from functools import partial

import ml_collections
from lv3.serialization import from_mlc, to_mlc_wrapper


@to_mlc_wrapper
def get_config(dataset_name: str = "cc12m", ab_dataset_name: str = None):
    # How to run
    import copy

    import lv3.ab.ab_simclr as ab_simclr_agent
    import lv3.ab.data
    import lv3.clip
    import lv3.datasets
    import lv3.mae.config
    import lv3.models
    import lv3.simclr
    import tfds_data
    from lv3.mae import masked_encoder
    from lv3.utils import tx_utils
    from tfds_data import torch_transforms as transforms

    ############################################################
    # Dataset
    ############################################################
    if ab_dataset_name is None:
        ab_dataset_name = dataset_name
    print(f"{dataset_name=} {ab_dataset_name=}")

    base_config = lv3.simclr.get_config.__wrapped__(dataset_name)
    base_dataset_kwargs = base_config["dataset"].keywords
    base_dataset_kwargs["batch_size"] //= 2

    ab_task = lv3.ab.data.MultiViewDatasetProcessor(
        n_views=4,
        transform=transforms.RandomResizedCrop(224, scale=(0.05, 0.5)),
    )
    ab_dataset = lv3.datasets.get_dataset(ab_dataset_name)
    ab_dataset.val_splits = {}

    ab_dataset_kwargs = {
        "dataset_config": ab_dataset,
        "processor": ab_task,
        "batch_size": 4096 // 4,
    }

    dataset = partial(
        lv3.datasets.create_joint_datasets,
        simclr=base_dataset_kwargs,
        ab=ab_dataset_kwargs,
    )

    ############################################################
    # Model
    ############################################################
    base_model = base_config["agent"].keywords["model"]

    model = ab_simclr_agent.ABSimCLRModel(
        backbone=base_model.backbone,
        head=base_model.head,
        ab_annotation_head=copy.deepcopy(base_model.head),
        ab_decoder_head=copy.deepcopy(base_model.head),
        ab_decoder=ab_simclr_agent.ab_utils.ABDecoder(
            variant="S",
            vocab_size=1024,
            kwargs={"dropout": 0.1},
            autoregressive=False,
        ),
    )

    ############################################################
    # Optimizer
    ############################################################

    tx_factory = base_config["agent"].keywords["optimizer"]

    ############################################################
    # All together now
    ############################################################

    return {
        "agent": partial(
            ab_simclr_agent.create_learner,
            model=model,
            tx_factory=tx_factory,
            loss_ratio=1.0,
            momentum_teacher=0.996,
            batch_size=4096,
        ),
        "dataset": dataset,
    }
