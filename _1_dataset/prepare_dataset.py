import json
import pandas as pd
from zipfile import ZipFile
from pathlib import Path
from tqdm.auto import tqdm
import re
import shutil
from csv import writer
from _1_dataset.process_images import load_image_as_array, get_image_cropped_by_rectangle, save_image

"""
데이터세트에 따라 코드 수정이 필요함
"""

def _unzip(zip_file, unzip_to):
    with ZipFile(zip_file, mode="r") as zip_obj:
        ls_member = zip_obj.infolist()

        for member in tqdm(ls_member):
            try:
                member.filename = member.filename.encode("cp437").decode(
                    "euc-kr", "ignore",
                )
            except Exception:
                print(member.filename)
                continue

            member.filename = member.filename.lower()
            member.filename = re.sub(
                pattern=r"[0-9.가-힣a-z() ]+원천[0-9.가-힣a-z() ]+",
                repl="images",
                string=member.filename
            )
            member.filename = re.sub(
                pattern=r"[0-9.가-힣a-z() ]+라벨[0-9.가-힣a-z() ]+",
                repl="labels",
                string=member.filename
            )
            zip_obj.extract(member=member, path=unzip_to)


def unzip_dataset(dataset_dir) -> None:
    print("데이터세트 압축 해제중", dataset_dir)
    dataset_dir = Path(dataset_dir)
    for zip_file in tqdm(list(dataset_dir.glob("**/*.zip"))):
        unzip_to = Path(
            str(zip_file).replace(dataset_dir.name, "unzipped").lower()
        ).parent
        unzip_to.mkdir(parents=True, exist_ok=True)

        _unzip(zip_file=zip_file, unzip_to=unzip_to)
    print("데이터세트 압축 해제 완료", dataset_dir)


def parse_json_file(json_path, load_image=False):
    # Resolve image path if requested (supports .png and .jpg)
    img = None
    if load_image:
        png_path = Path(str(json_path).replace(".json", ".png"))
        jpg_path = Path(str(json_path).replace(".json", ".jpg"))
        if png_path.exists():
            img = load_image_as_array(png_path)
        elif jpg_path.exists():
            img = load_image_as_array(jpg_path)

    with open(json_path, mode="r") as f:
        label = json.load(f)

    # Two possible label formats:
    # 1) Old: label["annotations"] each with {"bbox": [x, y, w, h], "text": "..."}
    # 2) New: label["bbox"] list, each item has {"x": [x1,x2,x3,x4], "y": [y1,y2,y3,y4], "data": "..."}
    rows = []
    if "annotations" in label:
        for i in label["annotations"]:
            x, y, w, h = i["bbox"]
            rows.append((x, y, x + w, y + h, i.get("text", "")))
    elif "bbox" in label:
        for i in label["bbox"]:
            xs = i.get("x", [])
            ys = i.get("y", [])
            if not xs or not ys:
                continue
            xmin = min(xs)
            xmax = max(xs)
            ymin = min(ys)
            ymax = max(ys)
            rows.append((xmin, ymin, xmax, ymax, i.get("data", "")))
    else:
        rows = []

    gt_bboxes = pd.DataFrame(rows, columns=["xmin", "ymin", "xmax", "ymax", "text"])
    return img, gt_bboxes


def save_image_patches(output_dir, split, select_data, jpg_file_list):
    print(f"학습용 데이터 쪼개기 작업중...")

    save_dir = Path(output_dir)/split/select_data
    save_dir.mkdir(parents=True, exist_ok=True)

    labels_csv_path = save_dir/"labels.csv"

    df_labels = pd.DataFrame(columns=["filename", "words"])
    df_labels.to_csv(labels_csv_path, index=False)

    for jpg_path in tqdm(jpg_file_list):
        json_path = Path(jpg_path).with_suffix(".json")
        if not json_path.exists():
            continue

        img = load_image_as_array(jpg_path)
        _, gt_bboxes = parse_json_file(json_path, load_image=False)
        for xmin, ymin, xmax, ymax, text in gt_bboxes.values:
            xmin = max(0, xmin)
            ymin = max(0, ymin)

            try:
                patch = get_image_cropped_by_rectangle(
                    img=img, xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax
                )
                fname = Path(f"{json_path.stem}_{xmin}-{ymin}-{xmax}-{ymax}.png")
                save_path = save_dir/"images"/fname
                if not save_path.exists():
                    save_image(img=patch, path=save_path)

                    with open(labels_csv_path, mode="a") as f:
                        writer(f).writerow((fname, text))
                        f.close()
            except Exception:
                print(f"    Failed to save '{fname}'.")

    print(f"완료.", end=" ")


def prepare_evaluation_set(eval_set) -> None:
    print(f"Preparing evaluation set...")

    for json_path in tqdm(eval_set):
        new_json_path = Path(str(json_path).replace("unzipped/validation/", "evaluation_set/"))
        new_json_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src=json_path, dst=new_json_path)

        # Try .png first, then .jpg
        img_png = Path(str(json_path).replace(".json", ".png"))
        img_jpg = Path(str(json_path).replace(".json", ".jpg"))
        src_img = img_png if img_png.exists() else img_jpg
        if src_img.exists():
            new_img_path = Path(str(new_json_path).replace(".json", src_img.suffix))
            new_img_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src=src_img, dst=new_img_path)

    print(f"Completed preparing evaluation set.")
