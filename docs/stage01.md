# 阶段 01 · A 组基线评测复现

**2026-12-23 状态**　单卡 PPU-ZW810E 完成冒烟、预跑和正式试验，S/M 各三轮全部通过。Mac 从逐 Token 原始日志重算了表格与图表。[实测目录](../results/stage01/)

## 固定版本

| 组件 | 版本 |
| --- | --- |
| nano-vLLM | `bb823b3e06983d71485a8e1f23715ebd87d98ef8`，0.2.0，MIT |
| Qwen/Qwen3-0.6B | `c1899de289a04d12100db370d81485cdf75e47ca`，Apache 2.0 |
| CPU 环境 | macOS arm64，Python 3.12.14，pytest 8.4.2，tokenizers 0.22.1，Matplotlib 3.10.7 |
| 实测硬件与环境 | PPU-ZW810E，96 GiB，BF16，Linux x86-64，Python 3.12.3 |
| 实测兼容栈 | `torch 2.13.0+v0.1.0.ppu2.2.0`，`triton 3.7.0+v0.1.0.ppu2.2.0`，`flash-attn 2.7.4.post1+v0.2.0.ppu2.2.0` |

适配层使用上游模型执行、分块 prefill、decode 调度和 KV 块管理。实验代码负责负载、回放、观测、核对和统计。依赖从指定 SHA 安装，启动时核对安装来源。模型文件以固定 revision 下载，并校验权重、tokenizer 和两份配置。[上游提交](https://github.com/GeeeekExplorer/nano-vllm/commit/bb823b3e06983d71485a8e1f23715ebd87d98ef8) · [依赖声明](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/pyproject.toml) · [MIT 许可](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/LICENSE) · [模型快照](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)

## 1. CPU 测试与生成负载

在 FlowInfer 根目录执行。生成负载只需要 tokenizer，默认按配置中的 revision 下载，也接受已下载的 `tokenizer.json` 路径。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m benchmarks.workload --config configs/stage01.json --out workloads/stage01
```

本地测试跑通 17 项，覆盖固定种子、场景配对、同时到达、空闲后继续、开放式入队、单 token、分块 prefill、失败、超时、重复结束、输出总量、KV 块释放、图表重算和子进程 JSON 入口。另在 CPU 加载固定提交的真实 `LLMEngine.step`、`Scheduler` 和 `BlockManager`，用合成执行器核对 S/M 全部序列的 token 归属、长度和缓存块回收。

本地使用校验通过的 Qwen tokenizer 生成两次轨迹，逐字节相同。生成命令加了 `--tokenizer /path/to/tokenizer.json`。初始配置的轨迹校验值如下。

| 文件 | 请求数 | SHA-256 |
| --- | ---: | --- |
| `workloads/stage01/S.json` | 16 | `30d04202fd193a60a48bacaa3d0dce3083f14856d57b8a364f8f2f84f2be8c4d` |
| `workloads/stage01/M.json` | 17 | `b29976a900833688d98304582c9f867bf940af72106cb0e8a971366dcf45e296` |

种子 42 生成不同前缀的词序列，经 tokenizer 编码后截取指定长度。两组复用 16 条短请求的 ID、输入 token、到达偏移和输出上限。短请求在 0 ms 到达，输入 128 token，输出 64 token。M 组多一条输入 2048 token、输出 64 token 的长请求，预跑从 50 ms 开始。步级 token 预算设为 1024，最大批并发 32，有效上下文预期 4096，KV 块大小 256。温度 0.7，正式压测忽略 EOS，冒烟的自然语言请求按 EOS 结束。

## 2. 实测环境、版本核对和单卡安装

实测复用了 PPU 实例已配置的兼容栈。环境日志中的 `torch.version.cuda` 为 `13.0`，兼容接口报告驱动为 `1.5.1-1d747a`。实测还使用 Transformers 4.57.1、tokenizers 0.22.1、xxhash 3.5.0、NumPy 2.2.6。实测代跑补齐了 `replay.py` 的 `import json`，现已同步到源码中。启动器在代跑时放宽两项 NVIDIA 版本断言及复用环境下的全局 `pip check`。本地代码的 `benchmarks/*.py` 指纹 `0ce6afbd2e3b106016394d63c06389a1f0b885fca05cc4f4144d3ff015b67da9` 与回传记录一致。[实测清单](../results/stage01/manifest.json) · [设备日志](../results/stage01/run-01-S.json)

在已配置相同 PPU 兼容栈的实例上，保留该栈并直接运行以下冒烟与第 3 节的评测命令。用固定 revision 下载模型，或将 `MODEL_DIR` 指向同一套校验通过的文件。

```bash
export MODEL_DIR="$HOME/models/Qwen3-0.6B-c1899de"
python -m benchmarks.replay --config configs/stage01.json --model "$MODEL_DIR" \
  --smoke --out runs/stage01-smoke
```

在 NVIDIA Linux x86-64 实例上可用以下安装命令，需支持 CUDA 12.8 和 BF16。该安装路径仍待 NVIDIA 卡验证。固定上游的单卡进程会使用本机 NCCL 端口 2333。FlashAttention wheel 对应 CPython 3.12、CUDA 12、PyTorch 2.8 和 C++11 ABI。[PyTorch CUDA 12.8 安装说明](https://pytorch.org/get-started/previous-versions/#v280) · [FlashAttention v2.8.3 wheel](https://github.com/Dao-AILab/flash-attention/releases/expanded_assets/v2.8.3)

```bash
nvidia-smi
python3.12 -V
python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu128
python -c 'import torch; assert torch.compiled_with_cxx11_abi(); print(torch.__version__, torch.version.cuda)'
python -m pip install 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
python -m pip install -r requirements-gpu.txt
python -m pip check
python -m pytest -q

export CUDA_VISIBLE_DEVICES=0
export MODEL_DIR="$HOME/models/Qwen3-0.6B-c1899de"
hf download Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir "$MODEL_DIR"

python -m benchmarks.replay --config configs/stage01.json --model "$MODEL_DIR" \
  --smoke --out runs/stage01-smoke
```

确认单条 chat 请求返回可读文本，再确认长短两条同时入队时，固定输入和种子下有、无观测的逐条 token ID、输出长度及完成集合一致，空闲块数恢复。相关结果在 `runs/stage01-smoke/`，其中 `smoke-checks.json` 记录固定批次比对和自然语言输出片段。正式 S/M 的批次成员不同，采样序列可能不同。

## 3. 预跑、冻结配置和正式运行

```bash
python -m benchmarks.workload --config configs/stage01.json \
  --tokenizer "$MODEL_DIR/tokenizer.json" --out workloads/stage01
python -m benchmarks.replay --config configs/stage01.json --model "$MODEL_DIR" \
  --workloads workloads/stage01 --pilot --out runs/stage01-pilot
python -m benchmarks.analyze --input runs/stage01-pilot
```

从预跑 S 的 `latest_short_first_token_ms` 和 `earliest_short_finish_ms` 之间选择插入偏移。查看 M 的 `mixed-timeline.png`、`short_overlapping_long_prefill` 和入队迟滞。若没有重叠，调整 `configs/stage01.json` 的长请求到达偏移，必要时同步延长两组的短请求输出上限。重新生成轨迹和预跑，记录调整原因后冻结配置。

正式运行前记录 FlowInfer 测试提交号。若使用工作树变更，保留完整源码快照或可重放补丁，包含新增文件。每轮从独立进程启动，使用相同预热请求和种子。S/M 各三次，轮次顺序为 S/M、M/S、S/M。正式计时从预热结束后开始，进程记录主机环境、实际 KV 总块数和 PyTorch 显存峰值。用隔离的 GPU 确保各轮可比，核对 `analysis.json` 的环境一致性。每次执行指定一个新输出目录，保留失败或超时轮次。

```bash
python -m benchmarks.replay --config configs/stage01.json --model "$MODEL_DIR" \
  --workloads workloads/stage01 --out runs/stage01-formal
python -m benchmarks.analyze --input runs/stage01-formal
```

第一轮预跑确认 16/16 短请求在相邻输出间隔内遇到长预填充，保留长请求 50 ms 和短请求输出上限 64 的配置。正式轮次的产物已归档到 `results/stage01/`。在 Mac 的 FlowInfer 根目录可重算到新目录。

```bash
python -m benchmarks.analyze --input results/stage01 --out runs/stage01-recalculated
```

## 4. 观测点与计算口径

- 单调时钟与计划到达偏移共享同一个轮次起点。每次调用引擎前提交所有已到达请求。实际入队时刻与计划的差值是回放迟滞。
- `add_request` 后从等待队列读取真实 `seq_id`。`postprocess` 原方法执行一次，完成 token 计数增加时记下该 token。末尾 token 与整条完成序列一起核对。一个步内生成的所有 token 用同一个主机时间戳，计时区间内缓冲日志，无额外 CUDA 全局同步。
- TTFT 是首个 token 相对计划到达的延迟。ITL 是同一请求相邻 token 的间隔。短请求最大停顿先按请求取最大 ITL，再在每轮报告中位数和最大值。只有一个输出时 ITL 缺测。
- 整轮吞吐是成功请求的总输出 token 数除以首个计划到达到最后成功完成的时间。失败、超时、未入队请求分别保留。默认回放期限 60 秒，在步间检查，外层另设包含加载与清理的进程超时。
- KV 块占用为 `1 - 空闲块 / 总块`，每步保存释放前后两次计数。上游已释放但可复用的前缀块会回到空闲队列。CUDA 分配和保留显存均单独保存为字节，包含已分配的缓存池。
- `analysis/per-run.csv` 保留所有轮次，`summary.csv` 按场景给出通过轮次的中位数、范围及样本数。`maximum-pauses.png` 以重复编号和短请求 ID 配对。`mixed-timeline.png` 固定选第一轮成功的 M，阴影对应包含长请求的 prefill 步。`short_overlapping_long_prefill` 统计该区间与相邻输出间隔相交的短请求数。
- M 额外处理一个请求。解读结果时同时报告额外工作量、实际重叠、回放迟滞、缓存一致性和失败情况。

## 5. 实测记录

六轮共完成 99 条请求和 6,336 个输出 token。每轮都恢复到 2,754 个空闲 KV 块。开放式回放在引擎步之间入队，长请求计划在 50 ms 到达，实际到达队列在 277.86–289.75 ms，迟滞为 227.86–239.75 ms。它的两个 prefill 步均落在 16 条短请求的第一、第二个 token 之间。三轮中每轮 16 个配对都有更长的最大 ITL。相同批次的冒烟对照中，打开和关闭观测得到的输出 token ID 逐条一致。[冒烟记录](../results/stage01/smoke/smoke-checks.json) · [逐轮汇总](../results/stage01/analysis/per-run.csv) · [配对图](../results/stage01/analysis/maximum-pauses.png) · [混合时间线](../results/stage01/analysis/mixed-timeline.png)
