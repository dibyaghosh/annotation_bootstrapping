import ml_collections
from lv3 import serialization


@serialization.to_mlc_wrapper
def get_config(dataset_name: str = "i1k"):
    import lv3.dino.agent
    import lv3.dino.data
    import lv3.datasets

    dataset = lv3.datasets.get_dataset(dataset_name)
    dataset.val_splits = {}  # No need for val splits for DINO

    return {
        "agent": lv3.dino.agent.get_config(vit_version="torch"),
        "dataset": dataset,
        "task": lv3.dino.data.DINODatasetProcessor(),
    }
