import cv2
import torch
import math
import numpy as np
from ultralytics import YOLO
from pathlib import Path
from torch import nn

# === 위험도 색상 정의 (BGR) ===
risk_colors = {
    "danger": (0, 0, 255),    # 빨강
    "caution": (0, 255, 255), # 노랑
    "safe": (0, 255, 0),      # 초록
}


# === 모델 정의 ===
class EgoRiskModel(nn.Module):
    def __init__(self, num_risk_levels):
        super().__init__()
        self.risk_classifier = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, num_risk_levels)
        )

    def forward(self, relative_depth, distance):
        spatial_input = torch.cat([relative_depth, distance], dim=1)
        return self.risk_classifier(spatial_input)


def load_risk_model(path="ego_risk_model_spatial_only.pth"):
    checkpoint = torch.load(path, map_location=torch.device("cpu"))
    risk2id = checkpoint["risk2id"]
    id2risk = {v: k for k, v in risk2id.items()}

    model = EgoRiskModel(num_risk_levels=len(risk2id))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, id2risk


# === MiDaS 깊이 모델 ===
def load_midas():
    midas = torch.hub.load("intel-isl/MiDaS", "DPT_Hybrid")
    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms").dpt_transform
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    midas.to(device).eval()
    return midas, midas_transforms, device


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
    depth_norm = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min())
    depth_norm = 1.0 - depth_norm  # 가까운 객체일수록 값이 큼
    return depth_norm


# === 유틸 함수 ===
def get_center(box):
    x, y, w, h = box
    return float(x), float(y)


def compute_distance(ego_x, ego_y, obj_x, obj_y):
    raw_dist = math.sqrt((obj_x - ego_x) ** 2 + (obj_y - ego_y) ** 2)
    weight = 1 + (obj_y / ego_y) * 0.5  # 하단일수록 가중치 증가
    return raw_dist / weight


def draw_risk_box(image, bbox, risk_label, label=""):
    x, y, w, h = bbox
    x_min, y_min = int(x - w / 2), int(y - h / 2)
    x_max, y_max = int(x + w / 2), int(y + h / 2)

    color = risk_colors.get(risk_label, (255, 255, 255))  # fallback white

    # 바운딩 박스
    cv2.rectangle(image, (x_min, y_min), (x_max, y_max), color, thickness=2)

    # 텍스트 정보
    text = f"{label} {risk_label}"
    # if score is not None:
    #     text += f" {score:.2f}"
    (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(image, (x_min, y_min - text_h - baseline - 4), (x_min + text_w, y_min), color, -1)
    cv2.putText(image, text, (x_min, y_min - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)


# === 핵심 추론 및 시각화 함수 ===
def evaluate_on_new_image(image_path, yolo_models, midas, midas_transforms, device, model, id2risk):
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"❌ 이미지 로딩 실패: {image_path}")
        return
    image_height, image_width = img.shape[:2]
    ego_x = image_width / 2
    ego_y = image_height

    # 깊이 추정
    depth_map = estimate_depth(midas, midas_transforms, device, img)

    # YOLO 객체 탐지
    all_detections = []
    for model_yolo in yolo_models:
        results = model_yolo(image_path)
        for r in results:
            for box in r.boxes:
                label_id = int(box.cls[0])
                label = r.names[label_id]
                bbox = box.xywh[0].tolist()
                conf = float(box.conf[0])
                all_detections.append({
                    "label": label,
                    "bbox": bbox,
                    "confidence": conf
                })

    # 각 객체에 대해 위험도 추론
    for obj in all_detections:
        x, y = get_center(obj["bbox"])
        px = int(np.clip(x, 0, image_width - 1))
        py = int(np.clip(y, 0, image_height - 1))
        depth = depth_map[py, px]
        distance = compute_distance(ego_x, ego_y, x, y)

        # 입력 텐서 준비
        depth_tensor = torch.tensor([[depth]], dtype=torch.float32)
        distance_tensor = torch.tensor([[distance / 300.0]], dtype=torch.float32)

        # 모델 추론
        with torch.no_grad():
            output = model(depth_tensor, distance_tensor)
            pred = output.argmax(dim=1).item()
            risk_label = id2risk[pred]

        print(f"🛑 Detected Object: {obj['label']} | Depth: {depth:.3f} | Distance: {distance:.1f} | SPAtial Risk Knowledge:  {risk_label}")
        draw_risk_box(img, obj["bbox"], risk_label, label=obj["label"])

    # 결과 이미지 시각화
    cv2.imshow("Risk Visualization", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# === 실행부 ===
if __name__ == "__main__":
    # 모델 로딩
    model, id2risk = load_risk_model("ego_risk_model_combined.pth")

    # YOLO 모델 로딩
    model1 = YOLO("best67.pt")
    model2 = YOLO("best64.pt")
    model3 = YOLO("yolov8n.pt")
    yolo_models = [model1, model2, model3]

    # 깊이 추정 모델 로딩
    midas, midas_transforms, device = load_midas()

    # 테스트 이미지 경로

    #test_image_path = r"D:\Road Detection_2025_Yolo_NewRoadSign.v1i.yolov8\train\images\0102_light_clear_smooth_08002181_png.rf.1d83fdabb560e29f6292ea7a8fb98c03.jpg"
    test_image_path = r"D:\Road Detection_2025_Yolo_NewRoadSign.v1i.yolov8\train\images\0102_light_clear_smooth_08002443_png_jpg.rf.c90322205d0568d383fa1364440841a2.jpg"
    #test_image_path = r"D:\Road Detection_2025_Yolo_NewRoadSign.v1i.yolov8\train\images\0102_light_clear_smooth_06013852_png.rf.0b3390d426e501fcbaa57af0ccae34da.jpg"  #아저씨

    # 추론 및 시각화 실행
    evaluate_on_new_image(test_image_path, yolo_models, midas, midas_transforms, device, model, id2risk)
