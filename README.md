# SpecLab · 投机解码实验台

## 这是什么

SpecLab 是一个基于 mini-vLLM 的投机解码实验台。它用同一组提示词和采样参数，对比自回归解码（AR）与标准投机、动态投机、N-gram 投机和树状投机。

- **标准投机**使用固定的草稿长度上限，由目标模型批量验证候选。
- **动态投机**根据上一轮的接受情况调整草稿长度。
- **N-gram 投机**从提示词中的重复片段查找候选，无需草稿模型。
- **树状投机**打包两条候选路径，由目标模型一次验证。

[SpecLab.html](SpecLab.html) 提供实验配置、结果对比、CSV 导出和 JSON 记录导入导出。[data/prompts.jsonl](data/prompts.jsonl) 包含 30 条提示词，问答、代码补全和摘要各 10 条，也可以在页面输入自定义提示词。后端基于 mini-vLLM，随附上游的 [MIT 许可证](LICENSE)。

## 怎么安装

只看演示时，用浏览器打开 `SpecLab.html` 即可。运行推理服务需要 Python 3.11 或更高版本。以下命令以 Python 3.11 为例，在项目根目录执行。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

使用 NVIDIA CUDA 或 AMD ROCm 时，先在虚拟环境中安装与硬件和驱动匹配的 PyTorch 2.6 或更高版本，再执行 `python -m pip install -r requirements.txt`。本项目在两种环境中均使用 `--device cuda` 选择 GPU。模型未缓存时会从 Hugging Face 下载，也可以通过模型参数指定本地模型目录。[PyTorch 安装说明](https://pytorch.org/get-started/locally/)

## 怎么跑

### 查看演示

打开 `SpecLab.html`，保持「前端演示」模式，选择「新建实验」→「开始实验」，即可查看模拟指标和导出结果。

### 运行完整评测

在项目根目录启动后端。以下示例使用 Qwen3-14B 作为目标模型，Qwen3-0.6B 作为草稿模型，需为两套权重和 KV 缓存预留 GPU 内存。

```bash
source .venv/bin/activate
PYTHONPATH=mini-vllm/src python -m mini_vllm.cli serve \
  --model Qwen/Qwen3-14B \
  --draft-model Qwen/Qwen3-0.6B \
  --device cuda --dtype float16 \
  --speclab-prompts data/prompts.jsonl \
  --speclab-origins http://127.0.0.1:8080
```

另开一个终端，在项目根目录启动静态文件服务。

```bash
python3 -m http.server 8080 --bind 127.0.0.1
```

1. 打开 [SpecLab 工作台](http://127.0.0.1:8080/SpecLab.html)，进入「模型与服务」→「配置服务」。
2. 选择「真实服务 · Benchmark API」，填入服务根地址 `http://127.0.0.1:8000`，保存后点击「测试连接」。
3. 回到「实验概览」，选择方法和样本集。首次可在「高级配置」中将样本数降到 1，再点击「运行实验」。评测会自动包含 AR 基线。

### 用 CPU 检查接口

下例用小模型运行 AR 和 N-gram。先启动服务，再在另一个终端发送请求。

```bash
source .venv/bin/activate
PYTHONPATH=mini-vllm/src python -m mini_vllm.cli serve \
  --model sshleifer/tiny-gpt2 --device cpu --port 8001
```

```bash
curl --fail-with-body http://127.0.0.1:8001/benchmark \
  -H 'Content-Type: application/json' \
  -d '{
    "target_model": "sshleifer/tiny-gpt2",
    "methods": ["ngram"],
    "config": {
      "dataset": "custom", "prompt": "The quick brown fox. The quick brown fox",
      "gamma": 4, "maxTokens": 16, "temperature": 0,
      "samples": 1, "seed": 42, "topP": 1
    }
  }'
```

## 效果如何

工作台展示生成吞吐量、相对 AR 的吞吐加速比、首词元延迟（TTFT）和草稿接受率。服务端的吞吐量按生成词元总数除以生成过程的总耗时计算，包含预填充。TTFT 是各样本产生首个词元所需时间的均值。草稿接受率按接受词元数除以提议词元数计算，树状方法的两条分支都计入分母。

下表是**模拟数据**，用于说明如何阅读对照结果。

| 方法 | 吞吐量（tok/s） | 相对 AR | TTFT（ms） | 草稿接受率 |
| --- | ---: | ---: | ---: | ---: |
| 自回归（AR） | 30.0 | 1.00× | 120 | — |
| 标准投机 | 42.0 | 1.40× | 145 | 65% |
| 动态投机 | 48.0 | 1.60× | 148 | 72% |
| N-gram 投机 | 33.0 | 1.10× | 125 | 35% |
| 树状投机 | 39.0 | 1.30× | 170 | 40% |

例如，动态投机的模拟吞吐量为 AR 的 1.60 倍，首词元延迟同时增加了 28 ms。实际收益取决于模型、任务、输出长度和设备。

## 已知问题

- 网页固定请求 Qwen3-14B 和 Qwen3-0.6B。使用其他模型时，请直接调用 `POST /benchmark` 并传入服务实际加载的模型名。
- 标准、动态和树状投机要求目标模型与草稿模型使用兼容的词表和词元编号。树状验证仅支持使用完整 SDPA 或 eager 注意力的 Qwen3 与 GPT-2。
- 单次评测以 Batch size 1 运行，服务同一时间只接受一个 SpecLab 评测。网页在 120 秒后中止请求。样本多或生成较长时，可以减少样本数和生成上限，或直接调用 API。
- 后端每次请求只测一个生成上限，跨长度比较需要逐次请求。内置样本集在样本数超过题目数时会循环取样。
- 网页结果导出未包含设备和精度。复测时可另外记录 `GET /v1/models` 返回的模型、设备和精度。
