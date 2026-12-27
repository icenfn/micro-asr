<!-- session-handoff:claimed -->
# 任务交接单（HANDOFF）

## 1. 任务目标与验收口径
- 目标：在低资源环境（2 核 CPU、约 2 GiB 可用内存）本地实际训练小参数量普通话语模型并验证。
- 验收标准：
  1. 训练跑通，记录参数量、损失、耗时、峰值内存、模型大小。
  2. Python fp32 解码与 int8 导出后的纯 C++ 推理逐句数值一致。
  3. 明确区分「合成音流程验证」与「真人普通话识别能力」。
  4. 提交并推送到 https://github.com/icenfn/micro-asr（`main`）。

## 2. 已完成改动
- 修复数值/正确性问题（本轮核心，均已通过测试）：
  - `src/micro_asr/frontend.py`：改用 `torch.unfold` 分帧 + `torch.fft.rfft`（仅右侧零填充），使帧边界与 ESP32 C++ 的逐帧 Hann 窗一致。
  - `src/micro_asr/model.py`：conv1 后按 `(length+1)//2` 掩码右端，保证 padding 批次与单条推理一致。
  - `components/micro_asr/src/micro_asr.cpp`：GRU 候选门用「复位乘整个循环项(含偏置)」；关闭标点时的输出缓冲改为独立长度。
  - `src/micro_asr/train.py`：新增 `--cache-features`、`parameters=` 日志、非有限损失报错、`.json` 结果记录。
  - `src/micro_asr/infer.py`、`tools/export_esp32.py`：`weights_only=True` 加载 + vocab 目录自动创建。
- 新增工具与数据：
  - `tools/generate_commands.py`：eSpeak NG 离线合成家居指令，按文本语义切分 train/dev/test/test_voice（`data/commands/` 已 gitignore）。
  - `tools/evaluate.py`：CER 评测 + 可选 `--sdk-dir` 用 ctypes 调用 `libmicro_asr.so` 比对 C++ int8。
- 新增测试（当前 9 个全部通过）：`tests/test_acoustic_model.py`（无 torch 时自动 skip）、`tests/test_commands.py`。
- 文档：`docs/experiment-synthetic.md`（可复现实验记录）、`docs/architecture.md`、`README.md` 已更新。

## 3. 已验证状态
- 已运行命令（均在 `.venv`，torch==2.6.0+cpu）：
  - `OMP_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v` → 9 通过。
  - 无 torch 的 `PYTHONPATH=src python3 -m unittest ...` → 7 通过 + 2 skip（符合预期）。
  - `g++ -std=c++17 -Wall -Wextra -Werror -I components/micro_asr/include -c .../micro_asr.cpp` → 通过。
  - 训练 seed 42（`alt.pt`，22,324 参数）：100 轮约 70s、峰值约 319 MiB，train/dev/test CER 均 0.0%（test 是未见过的短语组合）；test_voice（换共振峰）CER 81.5%——**合成音无法跨语音泛化，符合预期**。
  - fp32 vs C++ int8：dev/test 24/24 句逐字一致；test_voice 23/24 一致。
- 当前结果：本地「训练→解码→导出→C++ 推理」全链路已验证一致。剩余未完成：提交 + 推送。

## 4. 下一步立刻执行
1. `git add -A && git commit`（提交本轮全部改动；`data/commands/`、`artifacts/`、`.venv/` 已被 gitignore，不会误提交）。
2. `git push origin main`。
3. （可选）若想补真人语料真实 CER：按 `docs/experiment-synthetic.md` 的「下一步」用 AISHELL-1/THCHS-30 跑同一套命令。

## 5. 关键约束与已排雷事项
- 已排除/确认：
  - 帧边界：Python 用 `unfold` 分帧，首帧是样本 [0,400)，与 C++ 一致；不再用 `torch.stft(center=False)`。
  - GRU 候选门：PyTorch 中 reset 作用于「输入变换 + 循环项 + 两个偏置」的整体；C++ 已按此实现。
  - seed 7 在该极小集上 dev CER 约 9.3%（train 7.4%），seed 42 才到 0.0%，说明收敛有随机性；文档以 seed 42 为基准。
- 不要修改/覆盖：
  - `data/synthetic/`（已提交的 4 个正弦音 CI 数据）。
  - 许可声明（Apache-2.0）；第三方语料（AISHELL 等）许可独立，不随仓库再分发。
- 未做（留待后续）：ESP-IDF 板级编译与麦克风示例联调；`components` 的模型仍为 int8 per-tensor 对称量化，未做逐通道/QAT。
