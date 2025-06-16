import ml_collections
from lv3 import serialization


@serialization.to_mlc_wrapper
def get_config(dataset_name: str = "i1k"):
    import lv3.simclr.agent as simclr_agent
    import lv3.dino.agent as dino_agent
    import lv3.simclr.data as simclr_data
    import lv3.datasets

    from ml_collections.config_dict import placeholder
    from lv3.models import torch_vit
    import lv3.models
    from functools import partial
    import tfds_data

    encoder = torch_vit.DinoViT("S/16", kwargs={"drop_path_rate": 0.1})
    model = lv3.models.ImageModel(backbone=encoder, head=simclr_agent.SimCLRHead())
    agent = partial(
        simclr_agent.create_learner,
        batch_size=4096,
        model=model,
        temp=0.1,
        optimizer=partial(
            dino_agent.dino_optimizer,
            config=dino_agent.DinoOptimizerConfig(
                freeze_last_layer=None, base_learning_rate=None, learning_rate=1e-3
            ),
        ),
    )

    dataset = lv3.datasets.get_dataset(dataset_name)
    dataset.val_splits = {}

    task = simclr_data.SimCLRDatasetProcessor(n_views=2, image_size=224)
    dataset = partial(
        tfds_data.create_datasets,
        dataset_config=dataset,
        processor=task,
        batch_size=4096,
    )
    return {"agent": agent, "dataset": dataset}
