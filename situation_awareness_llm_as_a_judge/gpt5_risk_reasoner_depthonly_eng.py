# === GPT-5 상황추론 유틸 (간단/견고) ===========================================
import json, re, os
from openai import OpenAI

API_KEY = "OPENAI_API_KEY"
client = OpenAI(api_key=API_KEY)

def gpt5_infer_situation(image_meta, objects):
    """
    SDK 버전에 구애 없이 동작하는 최소 버전:
    - json_schema/temperature 미사용
    - 'JSON만' 출력하도록 강제
    - 출력 문자열에서 JSON 객체만 깔끔히 추출 후 파싱
    """
    # system_prompt = (
    #     "You are an autonomous driving safety analyst. Based on the detected objects "
    #     "and their associated risk levels, infer possible driving scenarios and determine "
    #     "the appropriate prioritized response strategies. "
    #     "All evaluations should comply with road traffic regulations and follow conservative judgment. "
    #     "Avoid sudden acceleration, deceleration, or steering. "
    #     "Output strictly in JSON format only (no explanations, no code blocks, no additional text)."
    # )

    system_prompt = (
        "You are an autonomous driving safety analyst. Using detected objects and their risk levels, "
        "infer likely scenarios and produce prioritized response strategies for the ego vehicle. "
        "Follow road traffic regulations, use conservative judgment, and avoid sudden acceleration, "
        "deceleration, or steering unless absolutely necessary. "
        "Return a single JSON object only—no explanations, no code blocks, no extra text."
    )

    schema_hint = {
        "overall_risk_level": "danger | caution | safe",
        "object_possible_scenarios": [
            {
                "risk_situation": "string",
                "risk_rationale": "string",
                "objects_involved": ["string"],
                "time_horizon_sec": 1.0
            }
        ],
        "intrinsic_situation_awareness": [
            {
                "priority": 1,
                "response_strategy": "string",
                "rationale": "string",  # justification for chosen actions and constraints
                "constraints": "string"
            }
        ],
        "object_response_guide": [
            {
                "label": "string",
                "risk": "danger | caution | safe",
                "distance_hint": "string",
                "depth_hint": "string",
                "risk_response_advice": "string"
            }
        ]
    }

    user_payload = {
        "task": "Generate ego-vehicle-centered risk assessment and response strategies",
        "image_meta": image_meta,
        "objects": objects,
        "requirements": [
            "List high-risk scenarios first, ordered by shortest time_horizon_sec.",
            "Recommended actions must be sorted by ascending priority (1 = most urgent).",
            "Provide realistic actions focusing on lane-keeping and ACC (adaptive cruise control) perspectives.",
            "Include object-specific notes (object_notes) for each detected item."
            "Do not propose lane departure unless there is a confirmed blocked lane with safe lateral clearance."
        ],
        "schema": schema_hint,
        "output_rule": "Output only a pure JSON object (no additional text)."
    }

    resp = client.responses.create(
        model="gpt-5",
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)}
        ],
        # temperature, response_format 등 비호환 파라미터 일절 넣지 않음
    )

    # 출력 텍스트 얻기
    text = getattr(resp, "output_text", None)
    if not text:
        text = ""
        for item in getattr(resp, "output", []) or []:
            for c in getattr(item, "content", []) or []:
                if getattr(c, "type", "") in ("output_text", "output_string"):
                    text += getattr(c, "text", "")

    # 문자열에서 JSON 객체만 추출(안전용)
    # 가장 바깥 { ... } 블록을 잡아냄
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError("LLM가 올바른 JSON을 반환하지 않았습니다.\n" + text[:400])
    pure_json = m.group(0)
    return json.loads(pure_json)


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
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, num_risk_levels)
        )

    def forward(self, relative_depth):
        # spatial_input = torch.cat([relative_depth], dim=1)
        return self.risk_classifier(relative_depth)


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
        # distance = compute_distance(ego_x, ego_y, x, y)

        # 입력 텐서 준비
        depth_tensor = torch.tensor([[depth]], dtype=torch.float32)
        # distance_tensor = torch.tensor([[distance / 300.0]], dtype=torch.float32)

        # 모델 추론
        with torch.no_grad():
            output = model(depth_tensor)
            pred = output.argmax(dim=1).item()
            risk_label = id2risk[pred]

        print(f"🛑 Detected Object: {obj['label']} | Depth: {depth:.3f} | SPAtial Risk Knowledge:  {risk_label}")
        draw_risk_box(img, obj["bbox"], risk_label, label=obj["label"])

    # 결과 이미지 시각화
    cv2.imshow("Risk Visualization", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # === (추가) LLM에 전달할 간결 요약 만들기 ===============================
    llm_objects = []
    for obj in all_detections:
        x, y = get_center(obj["bbox"])
        px = int(np.clip(x, 0, image_width - 1))
        py = int(np.clip(y, 0, image_height - 1))
        depth = float(depth_map[py, px])
        distance = compute_distance(ego_x, ego_y, x, y)

        depth_tensor = torch.tensor([[depth]], dtype=torch.float32)
        distance_tensor = torch.tensor([[distance / 300.0]], dtype=torch.float32)
        with torch.no_grad():
            output = model(depth_tensor)
            pred = output.argmax(dim=1).item()
            risk_label = id2risk[pred]

        # 시각화
        draw_risk_box(img, obj["bbox"], risk_label, label=obj["label"])

        # LLM 요약 항목
        llm_objects.append({
            "label": obj["label"],
            "risk": risk_label,
            # "distance_px": round(float(distance), 1),
            "depth_norm": round(float(depth), 3),
            "confidence": round(float(obj["confidence"]), 3),
            "bbox_xywh": [round(float(v), 1) for v in obj["bbox"]]
        })

    # === (추가) GPT-5 상황추론 호출 =========================================
    try:
        image_meta = {"width": int(image_width), "height": int(image_height)}
        analysis = gpt5_infer_situation(image_meta, llm_objects)

        # 콘솔 출력
        import json as _json
        print("\n===== GPT-5 상황/대응 전략(JSON) =====")
        print(_json.dumps(analysis, ensure_ascii=False, indent=2))

        #save_path = "depthOnly_result_truck.json"
        save_path = "depthOnly_result_man.json"
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(analysis, f, ensure_ascii=False, indent=2)

        print(f"\n✅ 결과 JSON 저장 완료: {os.path.abspath(save_path)}")

        # (선택) 화면 오버레이로 핵심만 간단히 띄우기
        try:
            summary = f"[{analysis.get('overall_risk_level','?')}]"
            if analysis.get("object_possible_scenarios"):
                summary += " " + analysis["object_possible_scenarios"][0].get("title","")
            cv2.putText(img, summary[:60], (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 3, cv2.LINE_AA)
            cv2.putText(img, summary[:60], (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 1, cv2.LINE_AA)
        except Exception:
            pass

    except Exception as e:
        print("❌ GPT-5 상황추론 실패:", e)



# === 실행부 ===
if __name__ == "__main__":
    # 모델 로딩
    model, id2risk = load_risk_model(r"C:\Users\SM-PC\PycharmProjects\pythonProject\FirstEgoView_Knowledge_Distance\ego_risk_model_depth_only.pth")

    # YOLO 모델 로딩
    model1 = YOLO("best67.pt")
    model2 = YOLO("best64.pt")
    model3 = YOLO("yolov8n.pt")
    yolo_models = [model1, model2, model3]

    # 깊이 추정 모델 로딩
    midas, midas_transforms, device = load_midas()

    # 테스트 이미지 경로

    #test_image_path = r"D:\Road Detection_2025_Yolo_NewRoadSign.v1i.yolov8\train\images\0102_light_clear_smooth_08002181_png.rf.1d83fdabb560e29f6292ea7a8fb98c03.jpg" # truck
    #test_image_path = r"D:\Road Detection_2025_Yolo_NewRoadSign.v1i.yolov8\train\images\0102_light_clear_smooth_08002443_png_jpg.rf.c90322205d0568d383fa1364440841a2.jpg" #motorcycle
    test_image_path = r"D:\Road Detection_2025_Yolo_NewRoadSign.v1i.yolov8\train\images\0102_light_clear_smooth_06013852_png.rf.0b3390d426e501fcbaa57af0ccae34da.jpg"  #아저씨

    # 추론 및 시각화 실행
    evaluate_on_new_image(test_image_path, yolo_models, midas, midas_transforms, device, model, id2risk)
