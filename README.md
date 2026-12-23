# FlowInfer

基于动态请求调度与显存管理的轻量级大语言模型推理引擎设计与实现

**当前阶段 · A 组基线评测。** 单卡 PPU-ZW810E 完成 S/M 各三轮。每轮先对 16 条短请求的最大生成间隔取中位数，再汇总三轮，其中位数从 S 的 27.64 ms 增至 M 的 113.37 ms。长请求的预填充落在短请求的第一、第二个输出 token 之间。[阶段 01 数据与图表](results/stage01/analysis/)

## 快速复现

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m benchmarks.workload --config configs/stage01.json --out workloads/stage01
```

CPU 环境可运行测试、生成轨迹和从原始日志重算表图。负载生成只下载固定模型版本的 tokenizer。单卡安装、冒烟、预跑、正式测量与分析命令见 [阶段 01 复现说明](docs/stage01.md)。

## 研究问题

多人共享一张 GPU 时，新到达的长提示词可能拖慢正在生成的回答。若已有请求的 KV Cache 持续增长，接收过多新请求还可能引发抢占和重复计算。FlowInfer 计划验证两个问题。

1. 在长短请求混合到达时，限制连续预填充（prefill）的轮数并动态调整每轮预算，能否减少生成停顿？首字等待时间会增加多少？
2. 在相同的 KV 缓存池容量下，为即将跨块的活跃请求预留空间，能否减少抢占和重算？吞吐量会损失多少？

## 实现范围

阶段 01 复用上游的模型执行、默认调度、分页缓存和注意力实现，新增请求轨迹、开放式回放、逐 token 观测、统计和测试。实测使用单卡 PPU 兼容栈和 BF16。动态调度与准入控制安排在后续阶段。[nano-vLLM 固定提交](https://github.com/GeeeekExplorer/nano-vllm/commit/bb823b3e06983d71485a8e1f23715ebd87d98ef8) · [MIT 许可](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/LICENSE) · [Qwen3-0.6B 固定版本](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)

## 实验设计

| 组别 | 预填充与解码调度 | 新请求准入 |
| --- | --- | --- |
| A | 上游默认 | 上游默认 |
| B | 动态调度 | 上游默认 |
| C | 上游默认 | 动态预留 |
| D | 动态调度 | 动态预留 |

使用同一份带到达时间的请求记录，比较首 Token 延迟（TTFT）、相邻输出 Token 间隔（ITL）、输出吞吐量、抢占次数及重算 Token 数。保留原始数据，报告改善、退化与适用条件。

具体实验约定和交付清单见 [开发计划](PLAN.md)。
