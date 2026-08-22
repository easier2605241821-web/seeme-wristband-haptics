# -*- coding: utf-8 -*-
"""读 zero-shot 推理生成的曲线图，输出文字描述。"""
import base64, json, urllib.request, sys

PROXY = "http://127.0.0.1:18908/v1/chat/completions"
API_KEY = "sk-ws-H.ELDEDPD.9LbV.MEUCIBj6NlVLEVjk35WIyONkqIw-LcSJqk_D7t4YYXMksT3EAiEAuClhmh4KbL09r8SSP-H11DZFMS79t__gL6lfEGqw1yI"
MODEL = "qwen-vl-max"

base = "C:/Users/26052/Desktop/SeeMe/唯理腕带_ForceBand迁移工作流/03_推理/results"
images = [
    ("动作150s-五指力曲线", f"{base}/action_test_150s/force_prediction.png"),
    ("动作150s-EMG包络vs预测力", f"{base}/action_test_150s/emg_envelope_vs_force.png"),
    ("静息60s-五指力曲线", f"{base}/static_test_060s/force_prediction.png"),
    ("静息60s-EMG包络vs预测力", f"{base}/static_test_060s/emg_envelope_vs_force.png"),
]

def to_data_url(path):
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    return f"data:image/png;base64,{b64}"

content = []
for label, path in images:
    content.append({"type": "text", "text": f"【{label}】如下："})
    content.append({"type": "image_url", "image_url": {"url": to_data_url(path)}})

content.append({"type": "text", "text": """这些是 EMG 腕带 → 五指力预测模型的 zero-shot 推理结果曲线图。
请逐张图回答：
1. 每张图的横轴、纵轴是什么？纵轴数值范围大致多少？
2. 每条曲线的形状：是相对平坦、还是明显起伏？起伏的大致幅度和出现的时段？
3. 静息60s图 vs 动作150s图：哪张曲线更平坦？哪张起伏更大？
4. 动作150s的「EMG包络 vs 预测力」两张上下子图里，上面EMG包络在哪些时段有明显尖峰？下面预测力曲线是否跟这些尖峰同步起伏，还是相反（EMG涨时力跌）？
5. 如实描述，不要脑补数值。用中文回答。""".encode("utf-8").decode("utf-8")})

payload = {"model": MODEL, "messages": [{"role": "user", "content": content}], "temperature": 0.1}
req = urllib.request.Request(PROXY, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), method="POST")
req.add_header("Content-Type", "application/json")
req.add_header("Authorization", f"Bearer {API_KEY}")
print("调用 qwen-vl-max 读图 ...", flush=True)
with urllib.request.urlopen(req, timeout=300) as resp:
    result = json.loads(resp.read().decode("utf-8"))
msg = result["choices"][0]["message"]["content"]
print("===== 千问 VL 读图结果 =====\n")
print(msg)
