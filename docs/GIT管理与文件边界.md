# Git 管理与文件边界

这份说明回答一个核心问题：`C:\Users\26052\Desktop\SeeMe` 里哪些文件应该放进 `seeme-wristband-haptics` 做版本管理，哪些只适合保留在本地或交付包里。

## 结论

不要把 `SeeMe` 根目录整体变成 Git 仓库。它是工作台，里面混合了源码、研究资料、交付包、临时文件、模型权重、采集数据和文档成品。

应该把已有的 `唯理腕带_ForceBand迁移工作流` 作为主代码仓库，并连接到 GitHub 仓库：

```txt
https://github.com/easier2605241821-web/seeme-wristband-haptics.git
```

这个目录已经有 Git 历史、分支和标签，能保留 Level2、roadshow、采集、处理、推理、微调的演进过程。

## 应该进入本仓库

这些文件经常会改，或者需要别人能复现你的逻辑，所以应该进 Git：

- `01_采集/*.py`：采集、校准、同步、手指映射验证脚本。
- `01_采集/*.md`：采集 protocol、动作提示、实验说明。
- `01_采集/arduino/**/*.c`、`*.ino`、`*.hex`：Nano/FSR 固件源码和当前可烧录镜像。
- `01_采集/arduino/fsr_baremetal/*.py`：路演运行、EMG 诊断、固件验证、闭环测试脚本。
- `01_采集/arduino/fsr_baremetal/*.bat`、`*.ps1`：Windows 启动入口。
- `02_处理/*.py`、`02_处理/*.md`：数据处理、质量检查、标签生成、训练前处理、实验报告。
- `03_推理/*.py`、`03_推理/*.bat`：推理和实时提醒入口。
- `03_推理/models/*.json`、小型 `.joblib`：实时推理会直接加载的轻量部署模型。
- `04_微调/*.py`、`*.bat`、`*.yml`、`*.toml`、`requirements.txt`：微调训练代码和环境配置。
- `04_微调/emg2force/`、`04_微调/scripts/`：迁移训练源码。
- 根目录阶段说明和验证报告 `.md`。

## 不应该进入本仓库

这些文件会让仓库变大、变乱，或者只对某台电脑有效：

- `01_采集/data/`、`02_处理/data/`：原始采集数据和转换后数据。
- `01_采集/arduino/fsr_baremetal/data/`：路演 CSV、events、baseline 日志。
- `04_微调/checkpoints/`：大模型权重。
- `04_微调/lightning_logs/`、`04_微调/results/`：训练日志和评估图片/CSV。
- `__pycache__/`、`.venv/`、`venv/`：运行环境缓存。
- `.elf`：Arduino 编译中间产物；要烧录保留 `.hex` 即可。
- `.zip/.rar/.exe/.dll/.whl`：驱动、工具包、安装包。
- `.docx/.xlsx/.pdf/.png/.jpg/.jpeg`：报告成品、截图、图片资料。
- `C:\Users\26052\Desktop\SeeMe\SeeMe_腕带力反馈运行烧录包_20260826`：交付包，不是源码仓库。

## SeeMe 根目录下的建议归类

建议进入这个 haptics 仓库：

- `唯理腕带_ForceBand迁移工作流`

建议单独归档或单独建仓库：

- `ForceBand`：上游复现代码、checkpoint、demo 数据混在一起，适合作为外部依赖或独立研究仓库。
- `EMG力预测工具包`：包含模型权重和数据，若继续开发可另建模型实验仓库。
- `app(1)`：像是单独的前后端 demo，若后续产品化应独立建仓。
- `physical_ai_research_ledger_skill_v0.1`、`research_ledger`：研究知识库或个人 skill，适合单独知识库仓库。

不建议进入代码 Git：

- `SeeMe_腕带力反馈运行烧录包_20260826`、`SeeMe_第一阶段交付包_完整版_20260814`、`第一阶段交付包8月14`：交付/发布产物。
- `ForceBand_学习资料`、`行业研究资料`、`核心论文`、会议纪要、CEO 沟通文档：资料库，不是运行代码。
- `_temp*`、`_pdf_images`、`_paper_texts`：临时分析和提取产物。

## 协作建议

- `main` 或当前主工作分支保持可运行。
- 每次调参数、修串口、改日志字段，都做小提交。
- 每次现场验证效果好的版本，打一个 tag，例如 `roadshow-balance-20260826`。
- 交付别人使用时，从 Git 中取源码，再复制驱动、说明书、avrdude 等大文件生成发布包。
