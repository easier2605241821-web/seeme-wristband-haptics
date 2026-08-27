# SeeMe Wristband Haptics

这个仓库管理 SeeMe 腕带力反馈相关的源码、脚本、固件和实验说明。它不是 `C:\Users\26052\Desktop\SeeMe` 整个工作台的镜像；根目录里还有研究资料、交付包、临时分析文件和采集数据，那些不适合全部进入 Git。

## 当前主线

当前可用演示主线是 `cosmetics_remind.py` 的规则阈值版 Balance 路演方案：

- 腕带串口读取 EMG + IMU；
- 启动时做 3 秒静息标定；
- EMG 用 ratio / EMA / 多通道融合判断捏压力度；
- IMU 用动态加速度阈值判断打粉冲击；
- Nano 接收 0/1/2/3 档命令，输出触觉反馈；
- 当前自训模型不是这个路演入口的依赖。

## 目录

- `01_采集/`：腕带/FSR/IMU 采集脚本、路演运行脚本、Nano 固件源码和 hex。
- `02_处理/`：数据转换、质量检查、Level2 标签和训练前处理脚本。
- `03_推理/`：离线/实时推理脚本，以及可部署的小模型文件。
- `04_微调/`：ForceBand 迁移微调代码、配置和 split 文件。
- 根目录 `*.md`：阶段报告、验证记录和路线说明。

## Git 管理边界

应该进 Git：

- `.py/.bat/.ps1/.c/.ino/.md/.json/.yml/.toml` 等源码、配置和小文档；
- `03_推理/models/` 里体积较小、运行会直接用到的部署模型；
- `firmware_closed_loop.hex` 这类方便直接烧录的固件镜像。

不应该进 Git：

- 采集数据、训练数据、运行日志、CSV、baseline；
- `04_微调/checkpoints/`、`lightning_logs/`、`results/`；
- 虚拟环境、第三方依赖包、驱动、PDF/Word/Excel/图片成品；
- 临时排查脚本和 `_temp*` 工作目录。

更详细的文件边界见 `docs/GIT管理与文件边界.md`。

## 常用命令

```powershell
git status
git add 01_采集/arduino/fsr_baremetal/cosmetics_remind.py
git commit -m "Tune Balance roadshow thresholds"
git push
```

第一次连接 GitHub 后：

```powershell
git remote add origin https://github.com/easier2605241821-web/seeme-wristband-haptics.git
git push -u origin level2-collector --tags
```
