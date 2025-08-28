from sympy import false

import easyocr
from collections import defaultdict
from _3_evaluation.craft_utilities import load_craft_checkpoint
from _3_evaluation.evaluate import evaluate_using_baseline_model, save_evaluation_result_as_csv, \
    evaluate_using_finetuned_model, print_summary
from utils import AttrDict
import yaml
from pathlib import Path


if __name__ == "__main__":
    path = Path(__file__).parent / "eval_config.yml"
    print(f"설정 파일 로딩 완료 {path}")
    with open(
            path, mode="r", encoding="utf8"
    ) as f:
        config = AttrDict(yaml.safe_load(f))

    craft = load_craft_checkpoint()

    # Baseline
    reader_bl = easyocr.Reader(lang_list=["ko"])
    # Fine-tuned
    reader_ft = easyocr.Reader(
        lang_list=["ko"],
        model_storage_directory="/Users/wonjin-choi/easy_ocr_train/easyocr/model",
        user_network_directory="/Users/wonjin-choi/easy_ocr_train/easyocr/user_network",
        recog_network="finetuned"
    )

    if config.baseline:
        eval_result = evaluate_using_baseline_model(
            dataset_dir=config.eval_set, reader=reader_bl, eval_result=defaultdict(dict), craft=craft
        )
        save_evaluation_result_as_csv(eval_result)
        if config.finetuned:
            eval_result = evaluate_using_finetuned_model(
                dataset_dir=config.eval_set, reader=reader_ft, eval_result=eval_result, craft=craft, cuda=False
            )
            save_evaluation_result_as_csv(eval_result)
    elif config.finetuned:
        eval_result = evaluate_using_finetuned_model(
            dataset_dir=config.eval_set, reader=reader_ft, eval_result=defaultdict(dict), craft=craft, cuda=False
        )
        save_evaluation_result_as_csv(eval_result)

    print_summary()