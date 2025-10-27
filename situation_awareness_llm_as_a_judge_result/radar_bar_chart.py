# import json, numpy as np, matplotlib.pyplot as plt
#
# # === 1) JSON 로드 ===
# with open("compared_result_4way_truck.json", "r", encoding="utf-8") as f:
#     result = json.load(f)
#
# leaderboard = result["leaderboard"]
#
# metrics_order = [
#     "faithfulness", "specificity", "causality", "completeness",
#     "actionability", "clarity", "consistency", "uncertainty"
# ]
#
# # === 2) 데이터 구성 ===
# data = {row["model"]: [row["avg_metrics"][m] for m in metrics_order] for row in leaderboard}
#
# angles = np.linspace(0, 2 * np.pi, len(metrics_order), endpoint=False)
# angles = np.concatenate([angles, [angles[0]]])  # 닫기용
#
# # === 3) 시각화 설정 ===
# plt.figure(figsize=(7,7))
# ax = plt.subplot(111, polar=True)
# plt.title("Evaluation Results by Criterion for Scene A)", size=14, pad=20)
#
# highlight_model = "spark"
#
# # 색상 팔레트 (spark 강조, 나머지 선명하게)
# color_map = {
#     "spark": "#e63946",         # 강렬한 빨강
#     "depth_only": "#457b9d",    # 진한 파랑
#     "none_spark": "#2a9d8f",    # 청록색
#     "distance_only": "#f4a261", # 주황색
# }
#
# # === 4) 모델별 플롯 ===
# for model, values in data.items():
#     values = np.concatenate([values, [values[0]]])
#     color = color_map.get(model, "gray")
#
#     if model == highlight_model:
#         ax.plot(angles, values, color=color, linewidth=2.8, label=model, zorder=5)
#         ax.fill(angles, values, color=color, alpha=0.20, zorder=4)
#     else:
#         ax.plot(angles, values, color=color, linewidth=1.8, label=model, alpha=0.85, zorder=3)
#         ax.fill(angles, values, color=color, alpha=0.12, zorder=2)
#
# # === 5) 축 및 라벨 커스터마이징 ===
# ax.set_ylim(0, 5)
# ax.set_yticks(range(1, 6))
# ax.set_yticklabels(map(str, range(1, 6)), fontsize=9)
#
# # 항목 이름을 원 밖에 표시
# for label, angle in zip(metrics_order, angles[:-1]):
#     x = np.cos(angle)
#     y = np.sin(angle)
#     ha = "center"
#     va = "center"
#     if -0.01 < angle < np.pi/2 or 1.5*np.pi < angle < 2*np.pi:
#         ha = "left"
#     elif np.pi/2 < angle < 1.5*np.pi:
#         ha = "right"
#     ax.text(angle, 5.35, label, size=10.5, horizontalalignment=ha, verticalalignment=va)
#
# # 내부 라벨 제거 (중복 방지)
# ax.set_xticklabels([])
#
# # 범례
# #ax.legend(
# #     loc='lower center',
# #     bbox_to_anchor=(0.5, 1.15),  # 위쪽 중앙
# #     ncol=4                       # 항목이 많으면 가로로 나열
# # )
# # plt.tight_layout()
#
#
# plt.tight_layout()
# plt.savefig(r"C:\Users\SM-PC\PycharmProjects\pythonProject\2026_CVPR\outputs\truck_radar_chart.png",dpi=300)
# plt.show()


import json, numpy as np, matplotlib.pyplot as plt

# === 1) JSON 로드 ===
with open("compared_result_4way_truck.json", "r", encoding="utf-8") as f:
    result = json.load(f)

leaderboard = result["leaderboard"]
metrics_order = [
    "faithfulness","specificity","causality","completeness",
    "actionability","clarity","consistency","uncertainty"
]

# === 2) 데이터 구성 ===
data = {row["model"]: [row["avg_metrics"][m] for m in metrics_order] for row in leaderboard}
angles = np.linspace(0, 2*np.pi, len(metrics_order), endpoint=False)
angles = np.concatenate([angles, [angles[0]]])

# === 3) 시각화 설정 ===
fig = plt.figure(figsize=(7,7), constrained_layout=False)
plt.rcParams['font.family'] = 'Times New Roman'  # 학술지 폰트
ax = plt.subplot(111, polar=True)

highlight_model = "spark"
color_map = {"spark":"#e63946","depth_only":"#457b9d","none_spark":"#2a9d8f","distance_only":"#f4a261"}

# --- 모델별 플롯 ---
for model, values in data.items():
    values = np.concatenate([values, [values[0]]])
    color = color_map.get(model, "gray")
    lw, a = (2.8, 0.20) if model == highlight_model else (1.8, 0.12)
    ax.plot(angles, values, color=color, linewidth=lw, label=model, zorder=5)
    ax.fill(angles, values, color=color, alpha=a, zorder=4)

# --- 축/눈금 글자 키우기(그래프 크기 고정) ---
ax.set_ylim(0, 5)                             # 바깥 원 = 5
ax.set_yticks([1, 2, 3, 4, 5])
ax.set_yticklabels(['1','2','3','4','5'], fontsize=11)

# 축(그래프) 위치 고정: 텍스트 커져도 축 면적 유지
ax.set_position([0.08, 0.08, 0.84, 0.84])

# --- 항목 라벨을 '원 밖'에 크게 배치 ---
texts = []
r_label = 5.2   # 5보다 아주 약간 바깥
for label, angle in zip(metrics_order, angles[:-1]):
    # 각도에 따른 정렬
    if -0.01 < angle < np.pi/2 or 1.5*np.pi < angle < 2*np.pi:
        ha = "left"
    elif np.pi/2 < angle < 1.5*np.pi:
        ha = "right"
    else:
        ha = "center"
    t = ax.text(angle, r_label, label,
                size=17, ha=ha, va="center",
                clip_on=False)  # ← 축 밖으로 나가도 자르지 않음
    texts.append(t)


ax.set_xticklabels([])

# --- 범례 글씨만 키우기(오버레이, 레이아웃 간섭 X) ---
leg = fig.legend(
    loc='upper center',
    bbox_to_anchor=(0.5, 1.05),
    bbox_transform=fig.transFigure,
    ncol=4, frameon=False, fontsize=15
)

for lh in leg.legend_handles:
    try:
        lh.set_linewidth(4.5)   # ← 막대기 굵기
    except Exception:
        pass

# === 저장 ===
# tight를 쓰되, 범례/텍스트를 bbox에 포함시켜 '잘림 없이' 저장
fig.savefig(
    r"C:\Users\SM-PC\PycharmProjects\pythonProject\2026_CVPR\outputs\truck_radar_chart.png",
    dpi=300,
    bbox_inches='tight',
    pad_inches=0.17,
    bbox_extra_artists=[leg, *texts]
)
plt.show()
