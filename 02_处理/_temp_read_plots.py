# -*- coding: utf-8 -*-
"""临时：直连 DashScope 用 qwen-vl-max 读 B0 的三模态可视化图。"""
import base64, json, urllib.request, sys

URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
API_KEY = "sk-ws-H.ELDEDPD.9LbV.MEUCIBj6NlVLEVjk35WIyONkqIw-LcSJqk_D7t4YYXMksT3EAiEAuClhmh4KbL09r8SSP-H11DZFMS79t__gL6lfEGqw1yI"
MODEL = "qwen-vl-max"

images = [
    ("图1 sanity.png（三模态同步叠加）", "C:/Users/26052/Desktop/SeeMe/唯理腕带_ForceBand迁移工作流/02_处理/data/sync_check/b_stage_s00_sanity.png"),
    ("图2 force_prediction.png（zero-shot 预测力 vs 真实FSR）", "C:/Users/26052/Desktop/SeeMe/唯理腕带_ForceBand迁移工作流/03_推理/results/b_stage_s00/force_prediction.png"),
]


def to_data_url(path):
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    return f"data:image/png;base64,{b64}"


content = []
for label, path in images:
    content.append({"type": "text", "text": f"【{label}】如下："})
    content.append({"type": "image_url", "image_url": {"url": to_data_url(path)}})

content.append({"type": "text", "text": """这是腕带 EMG/IMU/FSR 三模态数据的可视化图。请仔细看图，逐项回答：

1. 图1 里有几条子图/曲线？分别标注了什么（EMG / IMU / FSR / force 等）？横轴是时间（秒）吗？时间跨度大概多少秒？
2. 图1 中 FSR（力）曲线：有没有清晰的一段段「按压-保持-释放」的方波/脉冲？峰值大概在什么量级？有没有明显的一直为 0 的坏通道？
3. 图1 中 EMG 曲线：按压时段是否有明显的幅度增大（激活）？静息段是否接近 0？
4. 图1 中 IMU 曲线：有没有动态变化（按压瞬间的尖峰）？
5. 图1 中三条流（EMG/IMU/FSR）在时间上看起来是否对齐（按压事件同时出现在三条流上）？
6. 图2 中预测力曲线（pred）和真实 FSR 曲线（FSR/GT）：两者的波形形状是否相似？峰值位置是否大致对应？还是看起来完全不像/无关联？
7. 用一句话总结：这两张图看起来是「数据正常、三模态工作」还是「有明显异常」？

请用中文，尽量具体描述你看到的东西，不要臆测。""".encode("utf-8").decode("utf-8")})

payload = {
    "model": MODEL,
    "messages": [{"role": "user", "content": content}],
    "temperature": 0.1,
}

req = urllib.request.Request(URL, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), method="POST")
req.add_header("Content-Type", "application/json")
req.add_header("Authorization", f"Bearer {API_KEY}")

print("正在调用 qwen-vl-max 读图 ...", flush=True)
try:
    with urllib.request.urlopen(req, timeout=300) as resp:
        result = json.loads(resp.read().decode("utf-8"))
except urllib.error.HTTPError as e:
    print("HTTP 错误:", e.code, flush=True)
    print(e.read().decode("utf-8", errors="replace"), flush=True)
    sys.exit(1)
except Exception as e:
    print("请求异常:", repr(e), flush=True)
    sys.exit(1)

try:
    msg = result["choices"][0]["message"]["content"]
    print("===== 千问 VL 读图结果 =====\n")
    print(msg)
except Exception as e:
    print("解析失败:", repr(e), flush=True)
    print(json.dumps(result, ensure_ascii=False, indent=2)[:4000], flush=True)
