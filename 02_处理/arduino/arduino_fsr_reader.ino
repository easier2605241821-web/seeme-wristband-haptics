/*
 * arduino_fsr_reader.ino
 * 5 通道 FSR 力传感器读取 → 串口输出
 *
 * 接线：
 *   FSR 传感器 — 分压电路：
 *     VCC(5V) ── FSR ──┬── A0（模拟输入）
 *                       │
 *                       ├── 10kΩ 电阻 ── GND
 *
 *   每个手指一个 FSR，共 5 路：
 *     A0 = 拇指 (thumb)
 *     A1 = 食指 (index)
 *     A2 = 中指 (middle)
 *     A3 = 无名指 (ring)
 *     A4 = 小指 (pinky)
 *
 * 输出格式（115200 波特率）：
 *    196,45,23,10,8
 *    （5 个 0-1023 的 ADC 原始值，逗号分隔，每行一个采样）
 *
 * 标定后由 Python convert_to_forceband.py 用 fsr_calibration.txt 转牛顿。
 */

const int FSRS[5] = {A0, A1, A2, A3, A4};
const char* FINGER_NAMES[5] = {"thumb", "index", "middle", "ring", "pinky"};
const int BAUD = 115200;

// 简易低通滤波参数（α 越大越平滑但延迟越大）
const float ALPHA = 0.2;
float smoothed[5] = {0, 0, 0, 0, 0};
bool initialized = false;

void setup() {
  Serial.begin(BAUD);
  // 等待串口稳定
  delay(500);

  // 用第一帧初始化平滑值
  for (int i = 0; i < 5; i++) {
    smoothed[i] = (float)analogRead(FSRS[i]);
  }
  initialized = true;
}

void loop() {
  // 读取 5 个 FSR
  for (int i = 0; i < 5; i++) {
    float raw = (float)analogRead(FSRS[i]);
    if (initialized) {
      smoothed[i] = ALPHA * raw + (1.0 - ALPHA) * smoothed[i];
    } else {
      smoothed[i] = raw;
    }
  }

  // 输出
  Serial.print((int)smoothed[0]);
  for (int i = 1; i < 5; i++) {
    Serial.print(",");
    Serial.print((int)smoothed[i]);
  }
  Serial.println();

  // ~100Hz 采样率（Arduino ADC 实际约 100-200Hz）
  delay(8);
}
