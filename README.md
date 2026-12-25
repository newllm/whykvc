# whykvc

<!-- course-stats --> 共 40 章 · 319 个探索小节 · 452 个术语

另有独立的数学与算法学习路径，共 120 章、600 个探索小节。

用一个仓库讲清 **LLM 推理与训练**：3 份最小可运行的 KV cache 示例、38 份纯 Python 仿真、1 个零依赖交互式学习页，外加 Docker / macOS 跑真实 LLM 的实操。

每个结论都有可执行代码和断言；不需要 LLM 权重，clone 下来就能跑。

- **开始学习**：[在线交互页（前测 + 学习路线图）](https://newllm.github.io/whykvc/web/#think) · [本地打开](web/index.html#think)（双击即可，离线可用）
- **分章入口（在线）**：[认识 GPU](https://newllm.github.io/whykvc/web/#gpu) · [认识 LLM](https://newllm.github.io/whykvc/web/#transformer) · [认识 KVCache](https://newllm.github.io/whykvc/web/#kv) · [推理网络](https://newllm.github.io/whykvc/web/#net) · [LLM 优化](https://newllm.github.io/whykvc/web/#opt) · [LLM 评测](https://newllm.github.io/whykvc/web/#eval) · [名词表](https://newllm.github.io/whykvc/web/#glossary) · [数学与算法](https://newllm.github.io/whykvc/web/#math) · [学习反馈](https://newllm.github.io/whykvc/web/#feedback)

[![whykvc 交互式学习页：KV cache 探索页](docs/images/reader.png)](https://newllm.github.io/whykvc/web/#kv/explore)

## 为什么需要 KV Cache

自回归生成时，第 `t` 个 token 的 attention 需要前 `t-1` 个 token 的 K/V。不缓存，每生成一个 token 都要把整段前缀的 K/V 重算一遍，总计算量随生成长度平方增长；缓存后每步只算新 token，总计算量线性增长。

再往上一层：多个请求常常共享同一段 prompt 前缀。每个请求都重新 prefill 这段前缀，同样的计算就会重复很多次——这是 prefix cache 要消除的浪费；在独显推理中，PagedAttention 把 GPU 显存里的 KV 切成固定大小的块，用块表定位。引擎可以在 CPU 侧维护块号。要把实际的 K/V 缓存在主机内存中，还需另行配置 KV 卸载。

## 快速开始

环境：Python 3.10+。只有 `kv_cache.py` / `paged_attention.py` / `train_tiny.py` 需要 PyTorch，其余全部纯标准库。

```bash
# KV cache 三章（可运行、带断言）
python3 example/kv_cache.py              # 需要 torch；KVCACHE_DEVICE=cpu|cuda|mps 可选
python3 example/prefix_cache_demo.py     # 零依赖：块池 / 哈希 / 引用计数 / LRU
python3 example/paged_attention.py       # 需要 torch：block table + gather
python3 example/train_tiny.py           # 需要 torch：最小训练循环 + 显存账本

# 纯 Python 仿真（零依赖，适合先看结论）
python3 example/train_sim.py             # 训练显存账本
python3 example/net_sim.py               # 推理网络总览：ring / PD
python3 example/nccl_sim.py              # NCCL：ring/tree / α-β / 拓扑
python3 example/cuda_sim.py              # CUDA：occupancy / coalescing / roofline / graph
python3 example/gpu_sim.py               # CPU vs GPU / L1-L2 / 量级对照
python3 example/npu_sim.py               # GPU / NPU / 国产算力：roofline 与选型
python3 example/transformer_sim.py       # Transformer：注意力 N²、KV、缩放账本
python3 example/structure_sim.py         # LLM 结构：参数 / 激活 / KV 账本
python3 example/ecn_sim.py               # ECN/DCQCN/PFC：标记、降速、pause
python3 example/opt_sim.py               # 优化：FlashAttention / 量化 / 投机解码
python3 example/vllm_sim.py              # 公共整块与物理占用
python3 example/sglang_sim.py            # 前缀匹配与剩余预填充
python3 example/llamacpp_sim.py          # 每槽上下文与 KV 总量
python3 example/engine_sim.py            # 推理引擎：静态 vs 连续批处理 / paged 块 / KV offload
python3 example/eval_sim.py              # 评测：pass@k / 置信区间 / 成本账本
python3 example/lmcache_sim.py           # LMCache：KV 分层存储 / 复用回本账本
python3 example/mooncake_sim.py          # Mooncake：P/D 配比 / 命中率 / 传输账本
python3 example/hicache_sim.py           # SGLang HiCache：直接复用、主存恢复、Mooncake 取回与重算
python3 example/kveval_sim.py            # KV 系统评估：host memory / PCIe / 网络 → TTFT、tokens/s 与回本
```

交互式学习页（离线可用）：

```bash
# 方式一：直接双击 web/index.html
# 方式二：起静态服务
python3 -m http.server 8000
# http://127.0.0.1:8000/web/index.html

# 改了示例 / 文档 / web/tools/*.json 后重新生成页面数据
python3 web/tools/build.py
```

## 学习地图

打开 [离线阅读器](web/index.html#think)，在前测页展开「专业专题」，或从「课程 → 专业专题」进入。原有五阶段主线共 22 章，另有 18 个独立选修专题。主线评测结束后直接进入反馈。

- **学习工具**支持继续阅读、全站搜索、错题回看、收藏、分节笔记与专注阅读。换设备前可导出本地 JSON，在另一台设备导入。Markdown 报告包括成绩、反思、笔记和实验。
- **角色路线与案例**提供 7 条路径和 12 个可调参数案例。先写假设，再比较调整前后的指标。
- **实验室**把模型、精度、设备、并行、请求、KV 分层与成本放在一起估算，可比较 A/B 方案。显存计算器另有参数链接，分享时不带答题或笔记。
- **专业专题**可以从 [算力基础设施](web/index.html#infra/think)、[推理调度](web/index.html#schedule/think)、[分布式 KV](web/index.html#kvstore/think)、[多模态](web/index.html#vision/think) 或 [微调](web/index.html#finetune/think) 开始。名词表默认显示主线，点「包含专业专题」可搜索全部 452 个术语。

在[推理引擎总览](web/index.html#engine/6)对比 vLLM、SGLang 和 llama.cpp，再到 [HiCache 实验](web/index.html#hicache/5)改变 Mooncake Store 的有效带宽，判断何时值得取回历史 KV。

三款引擎可单独学习，每章有独立实验、测验和进度。

- [vLLM](web/index.html#vllm/think) · 用物理块数验证公共前缀节省了多少 KV。
- [SGLang](web/index.html#sglang/think) · 从前缀树分叉和副本状态解释多轮命中。
- [llama.cpp](web/index.html#llamacpp/think) · 调整总上下文与槽位数，给输入和输出留足空间。
- [数学与算法](web/index.html#math) · 12 组、120 章。可从[向量点积](web/index.html#algo-dot/think)开始，也可直接做 [RoPE 实验](web/index.html#algo-rope/3)或学习[注意力](web/index.html#algo-attention/think)。每章含 3 道预测题、5 个探索小节和 4 道轮换测验题。
- [下载全部算法章节](web/data/math-chapters.zip) · 解压后打开 README.md 按主题选读。每章的 Python 代码可以单独运行，也可以在仓库根目录执行 `python3 example/math_sim.py rope`。
- [名词表](web/index.html#glossary) · 从顶栏直接查术语并返回对应章节。

在「工具 → 显存计算器」中选择 [DeepSeek-V4.1-Flash-1017](web/index.html#calc?presetId=deepseek-v4.1-flash-1017)，可比较 H100、H200、B200 的显存余量，切换独立副本、预填充与解码分离、跨机专家并行，查看 vLLM 和 SGLang 的部署建议以及链路预算。

详见[使用说明](web/README.md#我的学习)、[实验口径](web/DESIGN.md#学习工具与实验边界)、[数学与算法设计](web/DESIGN.md#数学与算法)和[验收报告](docs/IMPLEMENTATION.md)。

「课程」菜单分 5 个主线分组 + 前测/后测，共 22 个主线章节和 18 个选修专题（另有显存计算器、名词表和单独统计的数学与算法学习路径）。每章都按「**猜猜看 → 探索阅读 → 我问你答**」推进：先猜，再用代码/仿真验证，最后用自己的话总结。

| 入口 | 章节 | 核心问题 | 配套 |
| --- | --- | --- | --- |
| 认识 GPU | GPU / NPU 与国产算力 / CUDA 执行模型 | CPU 与 GPU 怎么分工、GPU/NPU/ASIC 差异、国产卡与软件栈、decode 为什么 memory-bound | `gpu_sim.py`、`npu_sim.py`、`cuda_sim.py` |
| 认识 LLM | Transformer 与 LLM / LLM 结构 / LLM 训练 / 推理引擎总览 / vLLM / SGLang / llama.cpp | 自注意力、缩放定律、为什么 LLM 胜出；参数/层/运行时；一次训练 step 的账；推理引擎的调度、KV 管理与 host 二级层 | `transformer_sim.py`、`structure_sim.py`、`train_sim.py`、`train_tiny.py`、`engine_sim.py`、`vllm_sim.py`、`sglang_sim.py`、`llamacpp_sim.py` |
| 认识 KVCache | 单请求 / Prefix / PagedAttention / LMCache / Mooncake / HiCache / KV 系统评估 | 为什么缓存、块怎么共享、逻辑位置怎么映射到物理块；KV cache 作为管理层怎么分层复用，KVCache-centric 的传输/存储/调度怎么做；host memory、网络 200G/400G 与 PCIe 5/6 如何影响 TTFT 与 tokens/s，回本带宽/TCO 与何时不再值得，怎么评估 | `kv_cache.py`、`prefix_cache_demo.py`、`paged_attention.py`、`lmcache_sim.py`、`mooncake_sim.py`、`hicache_sim.py`、`kveval_sim.py` |
| 推理网络 | 总览 / NCCL / ECN + DCQCN | TP/EP 怎么通信、ring/tree、RoCE 怎么做到无损 | `net_sim.py`、`nccl_sim.py`、`ecn_sim.py` |
| LLM 优化 | 优化地图（FlashAttention / 量化 / 投机解码 / 调度 / 选型） | 先找瓶颈，再选 2–3 个高杠杆技术 | `opt_sim.py` |
| LLM 评测 | pass@k / 置信区间 / BigCodeBench / SWE-bench / ClassEval / harness | 怎么测代码模型：能力、统计与成本 | `eval_sim.py` |
| 显存计算器 | 估算显存，比较一次性加载和多轮续聊的首字等待与出字速度 | 从「工具」进入，不进三段式 | `anatomy.json`、`deepseek.json` |
| 数学与算法 | 按主题检索原理和算例，进入独立章节做实验 | 温度和 Top-p 怎样改变生成结果？ | `math.json`、`math_sim.py`、`math.js` |
| 名词表 | 工具页：22 章 308 词专有名词/缩写（含 LMCache / Mooncake / HiCache / KV 系统评估 四组），按阅读顺序分组、可跨章搜索 | 从顶栏「名词表」进入，不进三段式 | `glossary.json` |

- 核心路径（约 3 小时）：LLM 结构 → 单请求 KV cache → Prefix cache → PagedAttention → 显存计算器；完整路线图 5 阶段 / 22 章，GPU / NPU / CUDA / 训练 / 推理引擎 / 网络 / 优化 / 评测 / LMCache / Mooncake / HiCache / KV 系统评估 为进阶选修（共 15 章）。
- 前测 10 题：提交前不显示对错；学完做后测，得到按概念对照、学习完成度与错题回看。
- 每章「我问你答」按「前后对照 → 易错红线 → 归因 → 一句话总结 → 快问快答 → 开放思考 → 参考总结」组织，答案与参考默认折叠；**所有回答都可跳过，完成本章不校验任何一项**。学习反馈页汇总章节测验得分；「导出 Markdown」会把已填写的总结/反思/归因/测验/开放思考与整章内容写成一个 `.md` 文件。
- 探索阅读里点代码文件名、页尾「代码：」或「讲解：」链接弹出**阅读框**：代码模式给整份源码 + 原行号，KV 小节自动高亮并定位到本节，可切换「只看本节 / 显示全文」；Markdown 模式给整份 `*_READING.md`（渲染后的标题/表格/代码），按当前小节定位并标「当前小节」，顶部下拉可跳小节。Esc、✕ 或点遮罩关闭。
- 移动端（≤980px）代码 pane 默认折叠为「展开代码」抽屉，不占正文空间。
- 路由：`#think`、`#gpu`、`#kv`、`#lmcache`、`#mooncake`、`#kveval`、`#net`、`#anatomy`、`#train`、`#opt`、`#eval`、`#glossary`、`#math`、`#math/<id>`、`#feedback`；章节内可深链到步骤/小节，如 `#cuda/3`、`#ecn/7`、`#lmcache/6`、`#kveval/9`。
- LMCache / Mooncake / HiCache / KV 系统评估是文档型三段式章节（9 / 9 / 8 / 11 节教程 + 仿真 + 交互），数据源是 `web/tools/lmcache.json` / `mooncake.json` / `hicache.json` / `kveval.json`，来源与模型边界写在各自 JSON 的 `check.refs` / `model`；四章的 `think` 都带 `step` 映射、`lesson.open` 开放思考 1 题，所有回答都可选；评估章覆盖网络 200G vs 400G、PCIe 5/6 与「什么时候不再有成本收益」的回本/TCO 判断，仿真与模型里的数字都按「量级 / 教学模型」理解，不是 benchmark。
- 页面零依赖、经典 `<script>`，双击 `web/index.html` 即可离线使用。

## 目录结构

```text
.
├── example/                  # 全部可运行示例
│   ├── kv_cache.py           # 单请求：无 cache 重算 vs KV cache 增量
│   ├── prefix_cache_demo.py  # 多请求共享前缀：块池 + 哈希 + 引用计数 + LRU
│   ├── paged_attention.py    # PagedAttention：block table + gather
│   ├── train_tiny.py         # 最小 PyTorch 训练循环（需要 torch）
│   ├── *_sim.py              # 38 份纯 Python 仿真，主线 19 份，专业专题 18 份，数学与算法共用 1 份
│   └── *_READING.md          # KV 三章的逐段阅读导图
├── web/                      # 零依赖交互式学习页
│   ├── index.html
│   ├── assets/               # app / workshop / 各章渲染器 / 样式
│   ├── data/                 # build.py 生成的 data.js / traces.js（提交）
│   └── tools/                # build.py、collect_traces.py、章节 JSON、题库
├── docs/images/              # README 截图
├── docker/                   # 用 Docker 跑 Ollama / vLLM
├── macos/                    # macOS 原生跑 Ollama / llama.cpp（Metal）
├── README.md                 # 本文件
└── LICENSE
```

## 文档索引

| 文档 | 内容 |
| --- | --- |
| [`example/KV_CACHE_READING.md`](example/KV_CACHE_READING.md) | 无 cache / cached attention、mask 与绝对位置、GQA、滑动窗口、reorder/fork |
| [`example/PREFIX_CACHE_READING.md`](example/PREFIX_CACHE_READING.md) | 块池、链式哈希、引用计数、LRU + 叶子淘汰、与 vLLM / SGLang 的对应 |
| [`example/PAGED_ATTENTION_READING.md`](example/PAGED_ATTENTION_READING.md) | block table、gather、内部碎片、与 vLLM 的对应 |
| [`web/README.md`](web/README.md) | 交互页：前测/后测、22 个主线章节和 18 个选修专题、名词表、数学与算法、图表/仿真、导航与数据管线 |
| [`AGENTS.md`](AGENTS.md) | 开发约定：单一事实来源、章节 checklist、UI/验收、数据管线 |
| [`web/DESIGN.md`](web/DESIGN.md) | 设计稿：信息架构、三段式机制、交互与验收 |
| [`docker/vllm/README.md`](docker/vllm/README.md) | Docker 跑 vLLM：PagedAttention 参数、块池日志与指标 |
| [`docker/ollama/README.md`](docker/ollama/README.md) | Docker 跑 Ollama / Llama：CPU/GPU、API、上下文与 KV cache 参数 |
| [`macos/ollama/README.md`](macos/ollama/README.md) | macOS 原生 Ollama（Metal）：安装、选型、内存与 KV cache |
| [`macos/llama-cpp/README.md`](macos/llama-cpp/README.md) | macOS llama.cpp：参数、OpenAI 兼容 API、KV cache 与调优 |

各章的内容源是 `web/tools/<chapter>.json` + `example/<chapter>_sim.py`，统一由 `build.py` 注入页面；LMCache / Mooncake 的「论文期 → 2026 现状」口径、数字与来源见各自 JSON 的 `check.refs`；KV 系统评估的合成 trace、8 GPU 量级假设、PCIe 4/5/6 与 200G/400G 档位、回本/TCO 与「非 benchmark」边界见 `kveval.json` 的 `model` / `check`，模型数字与 `example/kveval_sim.py` 输出一致；名词表由 `web/tools/glossary.json` 按主线 22 章 308 词和专题 18 章的 144 个术语分组（含 LMCache / Mooncake / HiCache / KV 系统评估 四组），`build.py` 的 `check_glossary` 硬校验每组覆盖一章与术语出处。详见 [`web/README.md`](web/README.md)。

## 跑真实 LLM（可选）

| 场景 | 入口 |
| --- | --- |
| Docker + GPU / CPU，看 vLLM 的 PagedAttention 参数与块池指标 | [`docker/vllm/`](docker/vllm/) |
| Docker 里跑 Ollama / Llama，调 `num_ctx` 与 KV cache 类型 | [`docker/ollama/`](docker/ollama/) |
| macOS 原生 Ollama（Metal），省心、接 OpenCode | [`macos/ollama/`](macos/ollama/) |
| macOS llama.cpp，手动调 `-c` / `-ngl` / `-ctk/-ctv` | [`macos/llama-cpp/`](macos/llama-cpp/) |

## 验证

[开发路线与验收进度](docs/ROADMAP.md) · [构建和发布约定](web/README.md#改内容后重新生成)

```bash
python3 web/tools/build.py                       # 验证本机环境，使用已安装的 PyTorch
python3 web/tools/test_build.py                  # 验证缺包回退、错误传播和版本更新
node web/tools/unit.mjs                           # 学习记录、实验模型、案例与导入回滚
python3 -S web/tools/build.py                    # 生成与 CI 一致的提交版本，含 index.html 资源版本
for f in web/assets/*.js web/assets/viz/*.js web/tools/*.mjs; do node --check "$f" || exit 1; done
node web/tools/smoke.mjs                          # headless Chrome：70 路由和 120 个算法章节 × 3 视口，含学习闭环和双主题
```

仓库为纯静态页，`file://` 直接打开即可；所有示例可独立运行且输出确定性。

## 这个仓库是什么、不是什么

**是**：理解 KV cache（从单请求到跨实例复用、KVCache-centric 基础设施与评估）、推理网络、GPU 执行、推理引擎、LLM 优化与评测的教科书式代码与仿真，逻辑完整、可断言、可修改。

**不是**：可直接上线的推理引擎。示例刻意省略真实显存分配、paged attention kernel、chunked prefill、多租户隔离、量化校准与分布式共享等生产问题；LMCache / Mooncake 两章的 sim 是公开资料 + 公式的「量级」账本，KV 系统评估章是合成 trace + 8 GPU 的教学模型，都不是对真实系统的 benchmark；每份文档末尾都列出了这些边界。

## License

[Apache License 2.0](LICENSE)
