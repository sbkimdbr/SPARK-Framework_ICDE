import os, json, re
import cv2
import numpy as np
from ultralytics import YOLO
from typing import List, Dict

# ========== 1) YOLO 감지 ==========
def run_multi_yolo(image_path: str, model_paths: List[str]):
    models = [YOLO(p) for p in model_paths]
    dets = []  # [{label, conf, bbox=[x,y,w,h]}]

    for m in models:
        results = m(image_path)
        for r in results:
            names = r.names
            for b in r.boxes:
                cls = int(b.cls[0])
                label = names[cls]
                xywh = b.xywh[0].tolist()  # [xc,yc,w,h]
                conf = float(b.conf[0])
                dets.append({"label": label, "bbox": xywh, "conf": conf})
    return dets

# ========== 2) NMS(간단 병합) ==========
def iou_xywh(a, b):
    # a,b: [xc,yc,w,h]
    ax1, ay1 = a[0]-a[2]/2, a[1]-a[3]/2
    ax2, ay2 = a[0]+a[2]/2, a[1]+a[3]/2
    bx1, by1 = b[0]-b[2]/2, b[1]-b[3]/2
    bx2, by2 = b[0]+b[2]/2, b[1]+b[3]/2
    inter_x1, inter_y1 = max(ax1,bx1), max(ay1,by1)
    inter_x2, inter_y2 = min(ax2,bx2), min(ay2,by2)
    inter = max(0, inter_x2-inter_x1) * max(0, inter_y2-inter_y1)
    area_a = (ax2-ax1)*(ay2-ay1)
    area_b = (bx2-bx1)*(by2-by1)
    union = area_a + area_b - inter + 1e-6
    return inter/union

def nms_merge(dets: List[Dict], iou_thr=0.5):
    dets = sorted(dets, key=lambda x: x["conf"], reverse=True)
    keep = []
    used = [False]*len(dets)
    for i in range(len(dets)):
        if used[i]:
            continue
        base = dets[i]
        group = [base]
        used[i] = True
        for j in range(i+1, len(dets)):
            if used[j]:
                continue
            if dets[j]["label"] == base["label"] and iou_xywh(dets[i]["bbox"], dets[j]["bbox"]) > iou_thr:
                group.append(dets[j]); used[j] = True
        # 대표(최고 conf)만 남김
        keep.append(max(group, key=lambda x: x["conf"]))
    return keep

# ========== 3) 간단 특징화(방향, 상대크기) ==========
def direction_of(bbox, W, H):
    xc, yc, w, h = bbox
    # 화면 중심 대비 좌우/상하로 방위 단순화
    horiz = "left" if xc < W*0.45 else ("right" if xc > W*0.55 else "front")
    vert  = "near" if yc > H*0.65 else ("mid" if yc > H*0.45 else "far")
    # 전방 위주 표기
    if horiz == "front":
        return f"front-{vert}"
    return f"{horiz}-{vert}"

def relative_size(bbox, W, H):
    # 화면 대비 박스 면적 비율(근접성 힌트)
    _, _, w, h = bbox
    ratio = (w*h)/(W*H+1e-6)
    if ratio > 0.08: return "very-large"
    if ratio > 0.03: return "large"
    if ratio > 0.01: return "medium"
    return "small"

def build_object_list(image_path: str, dets_merged: List[Dict]):
    img = cv2.imread(image_path)
    H, W = img.shape[:2]
    objs = []
    for d in dets_merged:
        dir_hint = direction_of(d["bbox"], W, H)
        size_hint = relative_size(d["bbox"], W, H)
        objs.append({
            "label": d["label"],
            "direction_hint": dir_hint,           # 예: front-near, left-mid
            "size_hint": size_hint,               # 예: large → 더 가까울 가능성
            "bbox_xywh": [round(float(v),1) for v in d["bbox"]],
            "confidence": round(float(d["conf"]),3)
        })
    return {"width": W, "height": H}, objs

# ========== 4) LLM 프롬프트(객체만 사용) ==========
from openai import OpenAI
API_KEY = "OPENAI_API_KEY"
client = OpenAI(api_key=API_KEY)

def infer_scenarios_with_llm(image_meta, objects):
    system_prompt = (
        "You are an autonomous-driving safety analyst.\n"
        "CRITICAL: Use ONLY the provided detected objects (label, direction_hint, size_hint, bbox, confidence). "
        "Assume no map/weather/traffic-light info. Follow road rules and conservative driving. "
        "No lane change unless lane is confirmed blocked and lateral clearance is safe. "
        "Avoid sudden acceleration/deceleration/steering unless collision is imminent. "
        "Output ONE JSON object only."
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
                "rationale": "string",
                "constraints": "string"
            }
        ],
        "object_response_guide": [
            {
                "label": "string",
                "risk": "danger | caution | safe",
                "distance_hint": "string",   # e.g., 'front-near, large bbox'
                "depth_hint": "string",      # 여기선 size/position로 유사 표현
                "risk_response_advice": "string"
            }
        ]
    }

    user_payload = {
        "task": "Infer possible risk scenarios and response strategies from detected objects only.",
        "image_meta": image_meta,
        "objects": objects,
        "requirements": [
            "Use ONLY object labels and simple spatial hints (direction_hint, size_hint, bbox).",
            "List scenarios by ascending time_horizon_sec (shortest first).",
            "Sort response strategies by ascending priority (1 is most urgent).",
            "Focus on lane-keeping and ACC-style smooth control; avoid harsh maneuvers.",
            "Cite object fields in rationale when possible (direction/size).",
            "Do not propose lane departure unless lane is confirmed blocked with safe clearance."
        ],
        "schema": schema_hint,
        "output_rule": "Return ONLY a pure JSON object."
    }

    resp = client.responses.create(
        model="gpt-5",
        input=[
            {"role":"system","content":system_prompt},
            {"role":"user","content": json.dumps(user_payload, ensure_ascii=False)}
        ]
    )
    text = getattr(resp, "output_text", "") or ""
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError("JSON not returned:\n"+text[:400])
    return json.loads(m.group(0))

# ========== 5) 실행 예시 ==========
if __name__ == "__main__":
    # image_path = r"D:\Road Detection_2025_Yolo_NewRoadSign.v1i.yolov8\train\images\0102_light_clear_smooth_08002443_png_jpg.rf.c90322205d0568d383fa1364440841a2.jpg" # motorcycle
    #image_path = r"D:\Road Detection_2025_Yolo_NewRoadSign.v1i.yolov8\train\images\0102_light_clear_smooth_08002181_png.rf.1d83fdabb560e29f6292ea7a8fb98c03.jpg" #truck
    image_path = r"D:\Road Detection_2025_Yolo_NewRoadSign.v1i.yolov8\train\images\0102_light_clear_smooth_06013852_png.rf.0b3390d426e501fcbaa57af0ccae34da.jpg"  # man

    model_paths = ["best67.pt", "best64.pt", "yolov8n.pt"]

    dets = run_multi_yolo(image_path, model_paths)
    dets_merged = nms_merge(dets, iou_thr=0.5)
    image_meta, objects = build_object_list(image_path, dets_merged)

    analysis = infer_scenarios_with_llm(image_meta, objects)

    # === 콘솔 출력 ===
    print(json.dumps(analysis, ensure_ascii=False, indent=2))

    # === JSON 파일 저장 ===
    save_path = "none_spark_result_man.json"
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(analysis, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 결과 JSON 저장 완료: {os.path.abspath(save_path)}")