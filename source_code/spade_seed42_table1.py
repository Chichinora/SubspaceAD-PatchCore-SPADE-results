import argparse
from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score
from table1_metrics import compute_image_aupr, compute_pro_auc
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import wide_resnet50_2, Wide_ResNet50_2_Weights


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".PNG", ".JPG", ".JPEG"}


def image_files(folder):
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix in IMAGE_EXTS
    )


def find_mask(category_root, defect_type, image_path):
    mask_dir = category_root / "ground_truth" / defect_type
    stem = image_path.stem

    candidates = [
        mask_dir / f"{stem}_mask.png",  # MVTec AD
        mask_dir / f"{stem}.png",       # VisA 常見格式
        mask_dir / image_path.name,
    ]

    for path in candidates:
        if path.exists():
            return path

    matches = list(mask_dir.glob(f"{stem}*"))
    if matches:
        return matches[0]

    raise FileNotFoundError(f"找不到標註遮罩：{image_path}")


def collect_test_set(category_root):
    records = []

    for defect_dir in sorted((category_root / "test").iterdir()):
        if not defect_dir.is_dir():
            continue

        defect_type = defect_dir.name
        for image_path in image_files(defect_dir):
            is_anomaly = defect_type != "good"
            mask_path = find_mask(category_root, defect_type, image_path) if is_anomaly else None

            records.append({
                "image_path": image_path,
                "defect_type": defect_type,
                "label": int(is_anomaly),
                "mask_path": mask_path,
            })

    return records


class SPADEFeatureExtractor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        backbone = wide_resnet50_2(
            weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1
        )

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        layer1 = self.layer1(x)
        layer2 = self.layer2(layer1)
        layer3 = self.layer3(layer2)
        layer4 = self.layer4(layer3)
        avgpool = torch.flatten(self.avgpool(layer4), 1)

        return {
            "layer1": layer1,
            "layer2": layer2,
            "layer3": layer3,
            "avgpool": avgpool,
        }


def minimum_patch_distance(query_map, reference_maps, chunk_size=512):
    """
    SPADE 局部特徵比對：
    測試圖中每個位置，尋找 K 張最近正常圖所有位置中的最近特徵。
    """
    _, channels, height, width = query_map.shape

    query_features = (
        query_map.squeeze(0)
        .permute(1, 2, 0)
        .reshape(-1, channels)
    )

    gallery_features = (
        reference_maps
        .permute(0, 2, 3, 1)
        .reshape(-1, channels)
    )

    minimum = torch.full(
        (query_features.shape[0],),
        float("inf"),
        device=query_features.device
    )

    for gallery_chunk in gallery_features.split(chunk_size):
        distances = torch.cdist(query_features, gallery_chunk)
        minimum = torch.minimum(minimum, distances.min(dim=1).values)

    return minimum.reshape(height, width)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category_root", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--demo_relpath", default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    category_root = Path(args.category_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    mask_transform = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.NEAREST),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])

    model = SPADEFeatureExtractor().to(device).eval()

    reference_paths = image_files(category_root / "train" / "good")
    test_records = collect_test_set(category_root)

    if not reference_paths:
        raise RuntimeError("找不到正常參考圖。")
    if not test_records:
        raise RuntimeError("找不到測試圖。")

    effective_k = min(args.top_k, len(reference_paths))
    print(f"類別：{category_root.name}")
    print(f"正常參考圖：{len(reference_paths)} 張")
    print(f"SPADE effective top-k：{effective_k}")
    print(f"測試圖：{len(test_records)} 張")

    # 抽取固定正常參考圖特徵
    reference_features = {
        "layer1": [],
        "layer2": [],
        "layer3": [],
        "avgpool": [],
    }

    with torch.no_grad():
        for path in reference_paths:
            image = Image.open(path).convert("RGB")
            tensor = image_transform(image).unsqueeze(0).to(device)
            features = model(tensor)

            for key in reference_features:
                reference_features[key].append(features[key])

    for key in reference_features:
        reference_features[key] = torch.cat(reference_features[key], dim=0)

    image_labels = []
    image_scores = []
    pixel_masks = []
    pixel_scores = []
    anomaly_masks = []
    anomaly_scores = []

    # PRO 需要所有測試圖的真實遮罩與預測熱圖
    pro_masks = []
    pro_maps = []

    output_rows = []

    for idx, record in enumerate(test_records, start=1):
        image = Image.open(record["image_path"]).convert("RGB")
        tensor = image_transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            test_features = model(tensor)

            global_distances = torch.cdist(
                test_features["avgpool"],
                reference_features["avgpool"]
            ).squeeze(0)

            nearest_indices = torch.topk(
                global_distances,
                k=effective_k,
                largest=False
            ).indices

            image_score = global_distances[nearest_indices].mean().item()

            layer_maps = []
            for layer_name in ["layer1", "layer2", "layer3"]:
                local_map = minimum_patch_distance(
                    test_features[layer_name],
                    reference_features[layer_name][nearest_indices]
                )

                local_map = F.interpolate(
                    local_map.unsqueeze(0).unsqueeze(0),
                    size=(224, 224),
                    mode="bilinear",
                    align_corners=False
                ).squeeze()

                layer_maps.append(local_map)

            score_map = torch.stack(layer_maps).mean(dim=0).cpu().numpy()

        score_map = gaussian_filter(score_map, sigma=4)

        if record["label"] == 1:
            mask = Image.open(record["mask_path"]).convert("L")
            mask_array = mask_transform(mask).squeeze().numpy()
            mask_array = (mask_array > 0.5).astype(np.uint8)
        else:
            mask_array = np.zeros((224, 224), dtype=np.uint8)

        image_labels.append(record["label"])
        image_scores.append(image_score)
        pixel_masks.append(mask_array.ravel())
        pixel_scores.append(score_map.ravel())

        # 保留完整 2D 資料，最後計算 PRO
        pro_masks.append(mask_array)
        pro_maps.append(score_map)

        if record["label"] == 1:
            anomaly_masks.append(mask_array.ravel())
            anomaly_scores.append(score_map.ravel())

        output_rows.append({
            "image_path": str(record["image_path"]),
            "defect_type": record["defect_type"],
            "label": record["label"],
            "image_score": image_score,
        })

        if args.demo_relpath and str(record["image_path"]).endswith(args.demo_relpath):
            original = cv2.cvtColor(
                np.array(Image.open(record["image_path"]).convert("RGB")),
                cv2.COLOR_RGB2BGR
            )
            original = cv2.resize(original, (224, 224))

            heatmap = cv2.applyColorMap(
                cv2.normalize(
                    score_map, None, 0, 255, cv2.NORM_MINMAX
                ).astype(np.uint8),
                cv2.COLORMAP_JET
            )

            cv2.imwrite(str(output_dir / "demo_original.png"), original)
            cv2.imwrite(
                str(output_dir / "demo_mask.png"),
                (mask_array * 255).astype(np.uint8)
            )
            cv2.imwrite(str(output_dir / "demo_heatmap.png"), heatmap)

        if idx % 20 == 0 or idx == len(test_records):
            print(f"已完成 {idx}/{len(test_records)} 張測試圖")

    metrics = {
        "category": category_root.name,
        "num_reference_images": len(reference_paths),
        "effective_top_k": effective_k,
        "num_test_images": len(test_records),
        "instance_auroc": float(roc_auc_score(image_labels, image_scores)),
        "full_pixel_auroc": float(
            roc_auc_score(np.concatenate(pixel_masks), np.concatenate(pixel_scores))
        ),
        "anomaly_pixel_auroc": float(
            roc_auc_score(np.concatenate(anomaly_masks), np.concatenate(anomaly_scores))
        ),
        "image_aupr": float(
            compute_image_aupr(image_labels, image_scores)
        ),
        "pro": float(
            compute_pro_auc(
                np.stack(pro_masks),
                np.stack(pro_maps),
                max_fpr=0.30,
            )
        ),
        "reference_images": [str(path) for path in reference_paths],
    }

    pd.DataFrame(output_rows).to_csv(
        output_dir / "per_image_scores.csv",
        index=False
    )

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("\nSPADE 結果：")
    print(f"instance_auroc: {metrics['instance_auroc']:.6f}")
    print(f"full_pixel_auroc: {metrics['full_pixel_auroc']:.6f}")
    print(f"anomaly_pixel_auroc: {metrics['anomaly_pixel_auroc']:.6f}")
    print(f"image_aupr: {metrics['image_aupr']:.6f}")
    print(f"pro: {metrics['pro']:.6f}")


if __name__ == "__main__":
    main()
