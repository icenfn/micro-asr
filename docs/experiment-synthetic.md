# 合成普通话指令实验（端到端流程验证）

本文记录一次在本机 CPU 上完成的端到端小模型实验。它验证了「训练 → 解码 →
int8 导出 → 纯 C++ 推理」整条链路数值一致，并明确标注合成语音的能力边界。
**它不代表真实普通话识别能力**，真实准确率仍须用 AISHELL-1 等真人语料另行评测。

## 数据

用 eSpeak NG 1.51 的 `cmn-latn-pinyin` 语音离线合成 2 动词 × 4 房间 × 4 设备的
家居指令（如「打开客厅的灯」）。划分遵循「按文本语义划分、不按波形划分」：

| 切分 | 短语数 | 语音/速度/音高 | 说明 |
| --- | --- | --- | --- |
| train | 24 | 1 语音 × 5 组 (speed, pitch) | 120 段 |
| dev | 24 | 1 语音 × 1 组 | 24 段 |
| test | 8 | 1 语音 × 3 组 | 24 段，4 个 (房间,设备) 组合在训练/开发中从未出现 |
| test_voice | 8 | `+f3` 变声 × 3 组 | 24 段，与 test 同文本、换共振峰，检验跨语音泛化 |

生成器 `tools/generate_commands.py` 全量离线可复现（含清单与 `voice/speed/pitch`
元数据）；生成的 `data/commands/` 已加入 `.gitignore`。

## 训练

```bash
python -m micro_asr.train \
  --manifest data/commands/train.jsonl \
  --vocab artifacts/commands/vocab.txt \
  --checkpoint artifacts/commands/alt.pt \
  --channels 32 --hidden 48 --epochs 100 --lr 0.003 \
  --batch-size 8 --device cpu --cache-features --seed 42
```

- 参数量 22,324，词表 20（19 个汉字 + `<blank>`）。
- 单线程 CPU（`OMP_NUM_THREADS=1`）训练 100 轮约 70 s，进程峰值内存约 319 MiB。
- 最终训练损失 0.0138。

## 结果（seed 42，词级字符错误率 CER）

| 集合 | 精确匹配 | CER | 说明 |
| --- | --- | --- | --- |
| train | 120/120 | 0.0% | 见惯的短语与音高 |
| dev | 24/24 | 0.0% | 见惯短语、未见音高 |
| test | 24/24 | 0.0% | **未见过的 (房间,设备) 组合**，能正确识别 |
| test_voice | 0/24 | 81.5% | 换共振峰后基本失效 |

### Python fp32 与 C++ int8 一致性

`tools/evaluate.py --sdk-dir` 用 `ctypes` 调用主机编译的 `libmicro_asr.so`，
对同一 PCM 逐句比对：

- dev、test：24/24 句逐字一致，双方 CER 均为 0.0%。
- test_voice：23/24 一致，仅 1 句因 softmax 接近打平而在 int8 下取到相邻字符。

导出模型 `model.bin` 为 23,552 字节（int8 权重 + fp32 偏置），fp32 检查点约 92.7 KB。

## 结论与边界

1. 训练、解码、导出、C++ 推理四段数值链路一致（含帧边界、GRU 候选门、输出缓冲）。
2. 模型能泛化到**未见过的短语组合**（0% CER），符合预期。
3. 模型**无法跨语音泛化**（81.5% CER）——这是单语音合成数据的必然限制，也再次
   说明「正弦音/合成音只能验证流程、不能代表真人识别」。
4. seed 7 在相同配置下 dev CER 约 9.3%（train CER 7.4%），说明极小数集上收敛存在
   随机性；实验文档以 seed 42 作为可复现基准。

## 复现命令

```bash
# 需要本机 espeak-ng（Debian: apt-get install espeak-ng）
python tools/generate_commands.py
python -m micro_asr.train --manifest data/commands/train.jsonl \
  --vocab artifacts/commands/vocab.txt --checkpoint artifacts/commands/alt.pt \
  --channels 32 --hidden 48 --epochs 100 --lr 0.003 --batch-size 8 \
  --device cpu --cache-features --seed 42
python tools/evaluate.py artifacts/commands/alt.pt data/commands/test.jsonl

# 导出并核对 C++ int8 推理
python tools/export_esp32.py artifacts/commands/alt.pt artifacts/commands/model.bin \
  --vocab artifacts/commands/vocab.txt
g++ -std=c++17 -O2 -I components/micro_asr/include -fPIC -shared \
  components/micro_asr/src/micro_asr.cpp -o artifacts/commands/libmicro_asr.so
python tools/evaluate.py artifacts/commands/alt.pt data/commands/test.jsonl \
  --sdk-dir artifacts/commands
```

下一步：用 AISHELL-1 或 THCHS-30 等真人语料跑同一套命令，报告真实 CER、模型大小、
峰值内存与实时率。
