import os
import json
import math
import cv2
import torch
import numpy as np
from PIL import Image
from ultralytics import YOLO


def load_midas():
    midas = torch.hub.load("intel-isl/MiDaS", "DPT_Hybrid")
    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms").dpt_transform
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    midas.to(device).eval()
    return midas, midas_transforms, device


# 2. 깊이 추정 함수
def estimate_depth(midas, midas_transforms, device, img):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    input_batch = midas_transforms(img_rgb).to(device)
    with torch.no_grad():
        prediction = midas(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=img_rgb.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()
    depth_map = prediction.cpu().numpy()
    # 상대 깊이 0~1 정규화 및 반전
    depth_norm = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min())
    depth_norm = 1.0 - depth_norm
    return depth_norm


# 3. 중심 좌표 계산 (bbox: [x, y, w, h])
def get_center(box):
    x, y, w, h = box
    cx = x
    cy = y
    return float(cx), float(cy)


# 4. ego 차량 기준 거리 계산 (픽셀 거리 보정)
def compute_distance(ego_x, ego_y, obj_x, obj_y):
    raw_dist = math.sqrt((obj_x - ego_x) ** 2 + (obj_y - ego_y) ** 2)
    weight = 1 + (obj_y / ego_y) * 0.5
    return raw_dist / weight


# 5. ego 차량 기준 각도 계산 및 위치 추론
def infer_relation_from_ego(ego_x, ego_y, obj_x, obj_y):
    dx = obj_x - ego_x
    dy = obj_y - ego_y
    angle = math.degrees(math.atan2(dy, dx))
    if angle < 0:
        angle += 180

    if 80 <= angle <= 100:
        relation = "front"
    elif 100 < angle <= 140:
        relation = "front_left"
    elif 140 < angle <= 200:
        relation = "left"
    elif 60 <= angle < 80:
        relation = "front_right"
    elif 20 <= angle < 60:
        relation = "right"
    else:
        relation = None  # 뒤쪽 제외

    return relation, dx, dy, angle


# 6-1. depth 기반 위험도 점수
def risk_score_from_depth(depth):
    if depth < 0.2:
        return 2 # danger
    elif depth < 0.5:
        return 1 # caution
    else:
        return 0


# 6-2. distance 기반 위험도 점수
def risk_score_from_distance(distance):
    if distance <= 135.82:
        return 2 # danger
    elif distance <= 173.50:
        return 1 # caution
    else:
        return 0


# 6-3. depth + distance 합산 위험도 판단
def infer_risk_level_combined(depth, distance):
    depth_score = risk_score_from_depth(depth)
    distance_score = risk_score_from_distance(distance)
    combined_score = depth_score + distance_score  # 최대 4점

    if combined_score >= 3:
        return "danger"
    elif combined_score == 2:
        return "caution"
    else:
        return "safe"


# 7. 전체 데이터셋 생성 함수
def generate_ego_relation_dataset(image_folder, models, midas, midas_transforms, device, output_jsonl):
    dataset = []
    for image_name in os.listdir(image_folder):
        if not image_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
        image_path = os.path.join(image_folder, image_name)
        img = cv2.imread(image_path)
        if img is None:
            continue

        image_height, image_width = img.shape[:2]
        ego_x = image_width / 2
        ego_y = image_height  # 하단 중앙

        # 깊이 맵 계산
        depth_map = estimate_depth(midas, midas_transforms, device, img)

        all_detections = []
        for model in models:
            results = model(image_path)
            for r in results:
                for box in r.boxes:
                    label_id = int(box.cls[0])
                    label = r.names[label_id]
                    b = box.xywh[0].tolist()  # [x_center, y_center, w, h]
                    b = [float(v) for v in b]
                    conf = float(box.conf[0])
                    all_detections.append({
                        "label": label,
                        "bbox": b,
                        "confidence": conf
                    })

        for obj in all_detections:
            x, y = get_center(obj["bbox"])

            px = int(np.clip(x, 0, image_width - 1))
            py = int(np.clip(y, 0, image_height - 1))
            depth = depth_map[py, px]
            relation, dx, dy, angle = infer_relation_from_ego(ego_x, ego_y, x, y)
            if relation is None:
                continue

            distance = compute_distance(ego_x, ego_y, x, y)
            risk_level = infer_risk_level_combined(depth, distance)

            relation_item = {
                "image": image_name,
                "object1": "ego",
                "object2": obj["label"],
                "relation": relation,
                "bbox2": obj["bbox"],
                "confidence": obj["confidence"],
                "relative_depth": round(float(depth), 3),
                "distance": round(distance, 2),
                "risk_level": risk_level,
                "angle": round(angle, 2),
                "dx": round(dx, 2),
                "dy": round(dy, 2)
            }
            dataset.append(relation_item)

        print(f"Processed {image_name}: {len(all_detections)} objects detected")

    with open(output_jsonl, "w", encoding="utf-8") as f:
        for item in dataset:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"✅ Dataset saved to {output_jsonl}, total relations: {len(dataset)}")


# === 사용 예시 ===
model1 = YOLO("best67.pt")
model2 = YOLO("best64.pt")
model3 = YOLO("yolov8n.pt")
models = [model1, model2, model3]

midas, midas_transforms, device = load_midas()

generate_ego_relation_dataset(
    r"D:\Road Detection_2025_Yolo_NewRoadSign.v1i.yolov8\train\images",
    models,
    midas,
    midas_transforms,
    device,
    "midas_relation_dataset_CombinedDepthDistance.jsonl"
)
