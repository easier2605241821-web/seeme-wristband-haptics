// ForceBand_FSR_8ch_scan.ino
// FSR 力敏电阻模拟读取 - 8 通道扫描版（A0-A7）
// 用途：先实测确认蓝色调理板输出接到哪些模拟口，再定 5 通道正式版
// 输出：t_ms,v0,v1,v2,v3,v4,v5,v6,v7  @ 115200 baud, ~100Hz
const int FSR_PINS[8] = {A0, A1, A2, A3, A4, A5, A6, A7};
unsigned long t0;

void setup() {
  Serial.begin(115200);
  t0 = millis();
  delay(200);                    // 让调理板/分压稳定
  Serial.println("# FSR 8ch scan 100Hz A0-A7");
}

void loop() {
  Serial.print(millis() - t0);
  for (int i = 0; i < 8; i++) {
    Serial.print(',');
    Serial.print(analogRead(FSR_PINS[i]));
  }
  Serial.println();
  delay(10);                     // ~100Hz
}
