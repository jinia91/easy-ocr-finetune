import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from pathlib import Path
from _2_train.train import train
from utils import AttrDict
import yaml

if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    path = Path(__file__).parent/"train_config.yml"
    print(f"설정 파일 로딩 완료 {path}")
    with open(
        path, mode="r", encoding="utf8"
    ) as f:
        config = AttrDict(yaml.safe_load(f))

    train(config)