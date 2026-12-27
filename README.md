# micro-asr

开源、低资源、可嵌入的中文普通话 ASR 项目，采用 Apache-2.0。项目目标是
让训练可以在低配置 GPU、CPU 或云端 CI 上启动，并让同一套小型模型可以部署到
ESP32-S3 N16R8/N32R8 等开发板。

> 当前版本是可复现的工程骨架和端到端 smoke pipeline。仓库没有提交训练好的
> 中文权重，也没有把 14.5 GiB AISHELL-1 下载到仓库；需要真实识别准确率时，
> 请按数据集许可下载并训练。

## 当前实现

- 16 kHz、16-bit、mono PCM 输入。
- 40-bin log-mel 前端（25 ms 窗、10 ms hop）。
- 小型 stride-2 CNN + 单向 GRU + 字符 CTC，默认约 0.6M 参数，适合低内存训练。
- PyTorch 训练脚本，支持 CPU、CUDA、少量 batch 和 `--max-steps`。
- 确定性的中文标点后处理；模型训练后可替换为轻量标点头。
- int8 权重导出和纯 C++ ESP-IDF 组件，推理端不依赖 Python、ONNX Runtime 或网络。
- ESP32-S3 I2S 录音示例，目标配置为 N16R8/N32R8。
- 项目内的算法生成合成数据集用于 CI smoke test，明确不代表语音识别能力。
- 端到端可复现实验记录见 `docs/experiment-synthetic.md`：合成家居指令上训练 22k 参数
  模型，验证「训练 → 解码 → int8 导出 → C++ 推理」链路数值一致。

## 快速开始

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e '.[train]'

python tools/generate_toy_dataset.py
python -m micro_asr.train \
  --manifest data/synthetic/manifest.jsonl \
  --vocab artifacts/vocab.txt \
  --checkpoint checkpoints/toy.pt \
  --epochs 1 --batch-size 2 --max-steps 5 --device cpu
python tools/export_esp32.py checkpoints/toy.pt artifacts/model.bin
python tools/model_to_c_array.py artifacts/model.bin artifacts/vocab.txt artifacts/c_array
```

合成样本是正弦音，不是人声。它只用于验证数据读取、训练循环和导出流程。

训练完成后可以使用命令行解码：

```bash
micro-asr-decode checkpoints/aishell.pt recording.wav
```

## GitHub Actions

`.github/workflows/ci.yml` 运行 Python 测试并在主机上编译 ESP-IDF C++ 源码。
`.github/workflows/train-demo.yml` 可手动触发低成本 CPU smoke training，生成合成
数据、训练有限步数并上传 ESP32 导出资源。真实 AISHELL 训练可以复用同一命令，
再按 runner 的磁盘预算决定是否下载数据。

## AISHELL-1

AISHELL-1 是公开的普通话语料，OpenSLR 页面标注为 Apache License 2.0，完整压缩包
约 14.5 GiB。项目提供带磁盘空间保护的准备脚本：

```bash
python -m micro_asr.prepare --dataset aishell --root data/aishell
python -m micro_asr.train \
  --manifest data/aishell/aishell_manifest.jsonl \
  --vocab data/aishell/vocab.txt \
  --checkpoint checkpoints/aishell.pt \
  --batch-size 2 --device cpu
```

脚本会下载、解压并生成 JSONL manifest。使用 AISHELL 前请再次核对数据提供方的
学术用途限制以及你的使用场景；代码仓库的 Apache-2.0 不会改变第三方数据集条款。

## ESP-IDF

先训练一个检查点，再执行：

```bash
python tools/export_esp32.py checkpoints/aishell.pt artifacts/model.bin
python tools/model_to_c_array.py artifacts/model.bin artifacts/vocab.txt \
  examples/esp32s3_microphone/main/generated
idf.py -C examples/esp32s3_microphone set-target esp32s3
idf.py -C examples/esp32s3_microphone build
```

将生成的头文件加入示例组件后，按照
`components/micro_asr/README.md` 调用 `micro_asr_create` 和
`micro_asr_transcribe`。示例使用 ESP-IDF 5.x 的标准 I2S RX API，录音和模型推理
按语音片段运行，建议增加 VAD 或停顿检测后再提交 PCM。

## 研究方向

首版选择字符 CTC 是为了在低配置训练和 MCU 推理之间保持简单接口。后续可以在
保持导出协议兼容的前提下加入：

1. 逐通道 int8、动态激活量化和量化感知训练；
2. 80 ms 帧堆叠、chunk CTC 和流式状态缓存；
3. 字符 CTC 与小型中文语言模型的 prefix beam search；
4. 共享编码器的声学转写和中文标点 slot tagging；
5. AISHELL、FLEURS、THCHS-30 的统一 CER 评测和噪声增强。

这些方向参考了公开的 CTC、流式标点、轻量 CNN/RNN 标点模型及 ESP32-S3 端侧
量化研究。任何新模型都需要在真实普通话测试集和目标开发板上分别报告准确率、
模型大小、峰值内存和实时率。

## 目录

```text
src/micro_asr/                 Python frontend, dataset, model, trainer
components/micro_asr/          ESP-IDF pure C++ inference component
examples/esp32s3_microphone/  ESP32-S3 I2S integration skeleton
tools/                         toy data, command data, checkpoint export, C array export, evaluation
data/synthetic/                open algorithmic smoke dataset description
docs/experiment-synthetic.md   reproducible synthetic command experiment
```

## 许可

代码和文档采用 Apache License 2.0，详见 `LICENSE` 和 `NOTICE`。第三方数据集、
预训练权重及其附带资源的许可独立于本项目。
