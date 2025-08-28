import random
from _1_dataset.prepare_dataset import unzip_dataset, save_image_patches, prepare_evaluation_set
from pathlib import Path
import yaml
from utils import AttrDict

"""
데이터 세트 준비 스크립트
"""
if __name__ == "__main__":
    with open(
        Path(__file__).parent/"dataset_config.yml", mode="r", encoding="utf8"
    ) as f:
        config = AttrDict(yaml.safe_load(f))
    random.seed(config.seed)

    # 1. unzip dataset
    if config.unzip:
        unzip_dataset(config.dataset)
    unzipped_dir = Path(config.dataset).parent/"unzipped"

    # 2. 학습용 데이터셋 준비
    if config.training:
        train_set = random.sample(
            list((unzipped_dir / "training").rglob("*.[jp][pn]g")), k=config.train_images
        )
        save_image_patches(
            output_dir=Path(config.dataset).parent/"training_and_validation_set",
            split="training",
            select_data=config.select_data,
            jpg_file_list=train_set,
        )

    # 3. 검증용 데이터셋 준비
    if config.validation:
        val_set = random.sample(
            list((unzipped_dir / "validation").rglob("*.[jp][pn]g")), k=config.val_images
        )
        save_image_patches(
            output_dir=Path(config.dataset).parent/"training_and_validation_set",
            split="validation",
            select_data=config.select_data,
            jpg_file_list=val_set,
        )

    # 4. 평가용 데이터셋 준비
    if config.evaluation:
        val_set = random.sample(
            list((unzipped_dir / "validation").rglob("*.json")), k=config.val_images
        )
        eval_set = random.sample(
            list(
                set((unzipped_dir / "validation").rglob("*.json")) - set(val_set)
            ), k=config.eval_images
        )

        prepare_evaluation_set(eval_set)
