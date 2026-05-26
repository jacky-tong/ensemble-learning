"""Convert VisDrone COCO JSON annotations to YOLO txt format."""
import json
import os
from pathlib import Path
from tqdm import tqdm

VISDRONE_ROOT = Path("E:/transformer/dataset--visdrone")
OUTPUT_LABELS = Path("E:/university_study/cc/jicheng/data_visdrone/labels")
OUTPUT_YAML = Path("E:/university_study/cc/jicheng/data_visdrone/visdrone.yaml")

# VisDrone classes (0-indexed YOLO format)
CLASSES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]

YAML_CONTENT = """path: {visdrone_root}
train: train2017
val: val2017
test: test2017

names:
  0: pedestrian
  1: people
  2: bicycle
  3: car
  4: van
  5: truck
  6: tricycle
  7: awning-tricycle
  8: bus
  9: motor
"""


def convert_split(split_name):
    """Convert one split from COCO JSON to YOLO txt files."""
    json_path = VISDRONE_ROOT / "annotations" / f"instances_{split_name}.json"
    if not json_path.exists():
        print(f"  Skip: {json_path} not found")
        return

    with open(json_path) as f:
        data = json.load(f)

    # Build image_id -> (width, height, filename) mapping
    img_info = {}
    for img in data["images"]:
        img_info[img["id"]] = {
            "width": img["width"],
            "height": img["height"],
            "file_name": img["file_name"],
        }

    # Group annotations by image_id
    anns_by_image = {}
    for ann in data["annotations"]:
        img_id = ann["image_id"]
        if img_id not in anns_by_image:
            anns_by_image[img_id] = []
        anns_by_image[img_id].append(ann)

    # Create label directory
    lbl_dir = OUTPUT_LABELS / split_name
    lbl_dir.mkdir(parents=True, exist_ok=True)

    converted = 0
    skipped = 0

    for img_id, anns in tqdm(anns_by_image.items(), desc=split_name):
        info = img_info[img_id]
        w, h = info["width"], info["height"]
        stem = Path(info["file_name"]).stem
        lbl_path = lbl_dir / f"{stem}.txt"

        lines = []
        for ann in anns:
            cat_id = ann["category_id"]
            bbox = ann["bbox"]  # COCO: [x, y, w, h] in pixels

            # Convert to YOLO: [class_id, cx, cy, w, h] normalized
            x, y, bw, bh = bbox
            cx = (x + bw / 2) / w
            cy = (y + bh / 2) / h
            nw = bw / w
            nh = bh / h

            # Validate bounds
            if 0 <= cx <= 1 and 0 <= cy <= 1 and 0 < nw <= 1 and 0 < nh <= 1:
                lines.append(f"{cat_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            else:
                skipped += 1

        if lines:
            with open(lbl_path, "w") as f:
                f.write("\n".join(lines))
            converted += 1

    print(f"  {split_name}: {converted} images, {skipped} bad annotations")


def create_yaml():
    OUTPUT_YAML.parent.mkdir(parents=True, exist_ok=True)
    content = YAML_CONTENT.format(
        visdrone_root=str(VISDRONE_ROOT.resolve()).replace("\\", "/")
    )
    with open(OUTPUT_YAML, "w") as f:
        f.write(content)
    print(f"YAML saved: {OUTPUT_YAML}")


if __name__ == "__main__":
    print("VisDrone COCO → YOLO Conversion")
    print(f"Source: {VISDRONE_ROOT}")
    print(f"Labels: {OUTPUT_LABELS}")
    print(f"Classes: {len(CLASSES)}")

    for split in ["train2017", "val2017", "test2017"]:
        convert_split(split)

    create_yaml()

    # Summary
    for split in ["train2017", "val2017", "test2017"]:
        ld = OUTPUT_LABELS / split
        if ld.exists():
            print(f"  {split}: {len(list(ld.glob('*.txt')))} label files")
    print("Done!")
