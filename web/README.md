# whykvc 启发式阅读器

<!-- course-stats --> 共 40 章 · 319 个探索小节 · 452 个术语

另有独立的数学与算法学习路径，共 120 章、600 个探索小节。

把第 1 章的阅读导图和源码放在同一个页面里，但主线不是「读文档」，而是**先猜、再看证据、最后讲给未来的自己听**：

```
猜猜看（10 题前测）
→ 认识 GPU（GPU → NPU 与国产算力 → CUDA 执行模型，三章三段式）
→ 认识 LLM（Transformer 与 LLM / LLM 结构 / LLM 训练 / 推理引擎总览 / vLLM / SGLang / llama.cpp）
→ 工具 → 显存计算器 / 顶栏「名词表」和「数学与算法」
→ 认识 KVCache（七章三段式：单请求 / Prefix / Paged / LMCache / Mooncake / HiCache / KV 系统评估；多次提问在 Prefix 章第 11 步）
→ 推理网络（总览 → NCCL 学习章节 → ECN + DCQCN，三章三段式）
→ LLM 优化（FlashAttention / 量化 / 投机解码 / 调度与结构优化 / 选型，三段式）
→ LLM 评测（pass@k / 置信区间 / BigCodeBench / SWE-bench / ClassEval / harness，三段式）
→ 后测 → 学习反馈（每章「总结」含章节测验与 Markdown 导出）
```

知识不是目标；目标是让你先形成假设，再用代码和 trace 修正它，最后能用自己的话解释「一次提问、多次提问、LLM / GPU / 引擎」。

**先走核心路径（约 3 小时）**：LLM 结构 → 单请求 KV cache → Prefix cache → PagedAttention → 显存计算器；学习路线图共 5 阶段 / 22 章，GPU / NPU / CUDA / 训练 / 推理引擎 / 网络 / 优化 / 评测 / LMCache / Mooncake / HiCache / KV 系统评估 是进阶选修（共 15 章）。所有提问都可跳过：**完成本章不校验归因/反思/总结/测验**，写下的内容只存本机，可随时补写或导出。

路由：`#<chapter>` + 阶段/小节深链（`#<chapter>/think|explore|reflect`、`#<chapter>/N`），如 `#lmcache/6`、`#mooncake/7`、`#hicache/5`、`#kveval/9`、`#lmcache/reflect`；旧 `#reuse` 仍重定向到 Prefix 章多次提问步骤，`#reflect` 重定向到 KV 章我问你答；`#calc`、`#glossary`、`#math`、`#math/<id>`、`#feedback` 保留。


**[数学与算法](index.html#math)**　顶栏直接打开。可按 12 个主题浏览 120 个条目，也可输入中文或英文缩写，按 Esc 清空。展开问题看公式、计算步骤与算例，点「相关章节」进入探索小节。点「条目链接」后可以复制地址，例如 [RoPE](index.html#math/rope)。学习内容支持离线阅读，原论文链接需要联网。

点「学习本章」进入该算法的独立学习章节。以 [RoPE](index.html#algo-rope/think) 为例，先预测旋转方向，再到[第 3 节](index.html#algo-rope/3)选择位置间隔，切换六组输入核对结果，最后进入[复盘](index.html#algo-rope/reflect)。章节测验每轮 3 题，重做轮换。答题可跳过，「完成本章」会更新数学目录的进度。

[下载 120 章 Markdown 合集](data/math-chapters.zip) 后，打开解压目录下的 README.md。每章附独立 Python 代码和答案解析。要导出自己的总结与作答，请在对应章「我问你答」里点「导出 Markdown」。

试着把 Top-p 设为 0.60，先猜温度从 1 升到 2 会保留几个候选词，再拖动滑杆核对截取前后的概率。

**[用 DeepSeek-V4.1-Flash-1017 估算多机部署](index.html#calc?presetId=deepseek-v4.1-flash-1017)**　打开「工具 → 显存计算器」，在 LLM 列表选这个版本。输入每机并发和每请求的输入、输出长度，切换 GPU、卡数、Engram 放置及注意力布局，观察显存余量和主存需求。

| 要验证的问题 | 部署方式 | 重点观察 |
| --- | --- | --- |
| 单机已装得下，怎样扩容 | 独立副本 | 加节点后单卡权重保持不变，验证会话分流和前缀复用 |
| 长输入影响逐字延迟 | P/D 分离 | 输入全局请求率，按相同数量的预填充和解码节点估算 KV 交接 |
| 专家占用过大 | 跨机专家并行 | 输入每机 token/s，对照专家分片节省的显存和 All-to-All 发送量 |

后两种方式可调端口数量、200/400/800 Gb/s 线速和有效率。保存为实验 A、B 可比较每卡显存及每机发送量。选型建议列出引擎与网络的测试重点，实际吞吐、延迟和成本需要在目标集群实测。计算器第 5 节列出假设与资料来源。

## 我的学习

顶栏的「我的学习」在探索阅读时默认打开本节笔记，其他页面默认显示进度。点击带虚线的正文术语可读解释和出处。原有五阶段主线仍可单独完成。

| 入口 | 用法 |
| --- | --- |
| 进度与复习 | 从首页或进度页恢复上次阅读位置。进度列出各章已读小节和测验分数。只回看已提交的最新一轮，重做会清空上一轮答案。另有三道不计分的跨章练习。 |
| 搜索、笔记与公式 | 搜索正文、术语和源码，结果定位到小节。用进度页收藏章节，用笔记页收藏小节，公式可以从手册收藏。笔记输入即保存，可单独导出。 |
| 实验 | 在显存计算器选好配置后点「分享参数」。在线链接可直接复用。离线复制的片段接到另一台设备的 index.html 后即可。设置卡时单价，保存 A、B 两组比较，或单独收藏。 |
| 路线、专题与案例 | 7 条角色路线按章节完成标记统计进度。18 个独立专题都有六个探索小节。12 个案例可写假设，调参数，比较基准并保存结论。 |
| 实验室 | 选择模型、设备、精度和并行方式，再展开负载、缓存与成本。输入失配时显示原因。实验室有独立的 A/B 槽，支持当前配置 JSON 和 Markdown 报告。 |
| 设置与备份 | 开启专注模式、调整字号和宽度。导出学习报告或全量学习 JSON。导入会替换记录并刷新，浏览器保留最近一次导入前的副本。空间不足时导入会停止。 |

数据只在本机处理。浏览器阻止存储时，离开或刷新前请先导出 JSON。备份和 Markdown 包含个人笔记，分享前请自行检查。设备价格、NPU 参数和实验性能均为教学假设。详见 [实验边界](DESIGN.md#学习工具与实验边界)。

## 打开

GitHub Pages（需在仓库 Settings → Pages 选择 GitHub Actions）：<https://newllm.github.io/whykvc/web/index.html>。


直接双击 `web/index.html`（数据已内联在 `data/*.js`，`file://` 可用，无需服务器、无需联网）。

也可以起一个本地静态服务：

```bash
python3 -m http.server 8000
# http://127.0.0.1:8000/web/index.html
```

## 视图

| 视图 | 做什么 |
| --- | --- |
| 猜猜看（前测） | 先说明本次学习设定：锚点 LLM Qwen3-Coder-30B-A3B + 可选 GPU（4090/PRO 6000 96GB/RTX 6000D 84GB/5090/A100/M2）的显存、带宽、算力，并列出本次覆盖（认识 GPU / 认识 LLM / 认识 KVCache 七章 / 推理网络 / LLM 优化 / LLM 评测）；10 题前测**评分**（提交后才显示对错）；下方**学习路线图**可直达各章（带 ✓ 为已完成）。覆盖 LLM 构成 / 一次提问 / 多次提问 / 分页 / 运行时状态 / 三层分工 / GPU 与 CPU / 集合通信 / 无损网络 / 优化技术，每题带概要和详情 |
| 认识 GPU · GPU | 三段式章节：猜猜看 3 题 → 探索 10 节（CPU/GPU/NPU 分工、CPU vs GPU 延迟/吞吐、LLM 为什么适合 GPU、GPU 为什么取代不了 CPU、HBM/L2/L1+shared 显存层级、**GPU 有没有 L1/L2 cache** + 对比 CPU、coalescing/latency hiding、CUDA/ROCm/CANN 昇腾/HCU 生态、仿真代码、自查）→ 我问你答：前后对照 + 易错红线 + 归因 + 一句话总结 + 快问快答 + 开放思考（参考默认折叠） |
| 认识 GPU · NPU 与国产算力 | 三段式章节：猜猜看 3 题 → 探索 8 节（GPU/NPU/ASIC 执行模型、厂商地图、软件栈、LLM 选型、自查）→ 我问你答：前后对照 + 易错红线 + 归因 + 一句话总结 + 快问快答 + 开放思考（参考默认折叠） |
| 认识 GPU · CUDA 执行模型 | 三段式章节：猜猜看 3 题 → 探索 9 节（kernel 序列、grid/block/warp/SM + **occupancy 计算器**、内存层级、**coalescing stride 选择器**、**roofline 互动**、**CUDA Graph 对比**、decode 字节账、仿真代码、自查）→ 我问你答：前后对照 + 易错红线 + 归因 + 一句话总结 + 快问快答 + 开放思考（参考默认折叠） |
| Transformer 与 LLM | 三段式章节：猜猜看 3 题 → 探索 9 节（RNN 之前、自注意力、架构、时间线、缩放定律、为什么 LLM 胜出、边界、仿真、自查）→ 我问你答：前后对照 + 易错红线 + 归因 + 一句话总结 + 快问快答 + 开放思考（参考默认折叠） |
| LLM 结构 | 三段式章节：猜猜看 3 题 → 探索 10 节（组成、LLM 包、层与维度、token 流水线、GPU 加载、kernel、**GPU 函数地图**、运行时状态、**Python 仿真代码**、自查）→ 我问你答：前后对照 + 易错红线 + 归因 + 一句话总结 + 快问快答 + 开放思考（参考默认折叠）；3 个预设（TinyModel / Qwen2.5-Coder-32B / Qwen3-Coder-30B-A3B：1 个用来学习公式，2 个能处理复杂开发任务）+ 层数/维度计算器 |
| LLM 训练 | 三段式章节：猜猜看 3 题 → 探索 6 节（训练 step、显存账本 + 计算器、并行、最小脚本、**Python 仿真代码**、检查清单）→ 我问你答：前后对照 + 易错红线 + 归因 + 一句话总结 + 快问快答 + 开放思考（参考默认折叠）；显存计算器在「工具」中 |
| 推理引擎总览 | 三段式章节：猜猜看 3 题 → 探索 11 节（引擎职责、请求生命周期、vLLM、SGLang、llama.cpp、对比、KV 与 host 二级层、连续批处理、选型、**仿真代码**、自查）→ 我问你答：前后对照 + 易错红线 + 归因 + 一句话总结 + 快问快答 + 开放思考（参考默认折叠）；`example/engine_sim.py` 在 build 期运行并内嵌真实输出 |
| [vLLM](index.html#vllm/think) | 六节，追踪块表、整块共享和活跃引用，实验对比物理块与 KV 字节数 |
| [SGLang](index.html#sglang/think) | 六节，追踪 RadixAttention 分叉、换副本与剩余 prefill，可接续 HiCache 实验 |
| [llama.cpp](index.html#llamacpp/think) | 六节，从 GGUF 和启动参数检查设备放置与等分槽位余量 |
| ① KV cache 章 | **三段式**（猜猜看 → 探索 → 我问你答）：14 步代码高亮 + 双栏生成播放 + 缓存网格 + 掩码；猜猜看 3 题 + 前后对照 + 易错红线 + 归因 + 一句话总结 + 快问快答 + 开放思考 |
| ② Prefix cache 章 | **三段式**：16 步探索 + 三场景（共享前缀 / 池子不足 LRU / 相同 token 不同位置）请求时间线、块池、哈希链、引用计数与淘汰；第 11 步内嵌「多次提问」多轮/多请求模拟器 |
| ③ PagedAttention 章 | **三段式**：15 步 + 逻辑 token → block table → GPU 显存块池，区分主机侧分配记录与可选的 KV 卸载，可播放 append/free/reuse，块内 slot 与内部碎片；猜猜看/探索/我问你答 |
| ④ LMCache 章 | 三段式章节：猜猜看 3 题 → 探索 9 节（为什么 KV 需要外置缓存、**KV cache 管理层**而非推理引擎、与 vLLM prefix cache 的区别、**L1/L2 分层存储**（L1→GPU 走 CUDA IPC/PCIe）、KV 传输与 PD 分离、**CacheGen（MP 尚 coming soon）/ CacheBlend**、**KV 复用回本计算器**、仿真代码、自查与来源）→ 我问你答：前后对照 + 易错红线 + 归因 + 一句话总结 + 快问快答 + 开放思考（参考默认折叠）；`example/lmcache_sim.py` 在 build 期运行并内嵌真实输出；现状按 2026 v0.5.x MP 架构（RequestServer 默认 gRPC；SGLang 走 LMCacheUnifiedRadixCache）讲，论文期与来源在 `check.refs` |
| ⑤ Mooncake 章 | 三段式章节：猜猜看 3 题 → 探索 9 节（为什么把 KVCache 当一等公民、**FAST'25 论文 → 2026 基础设施**的 Conductor 角色演进、**Mooncake Store**（Master 管目录、客户端直传）、**Transfer Engine**（多 NIC 聚合与拓扑感知）、调度（PD 配比 / cache-aware 路由 / early rejection）、复用的账（命中率、KV 字节）、**P/D 配比 × 命中率计算器**、仿真代码、自查与来源）→ 我问你答：前后对照 + 易错红线 + 归因 + 一句话总结 + 快问快答 + 开放思考（参考默认折叠）；`example/mooncake_sim.py` 在 build 期运行并内嵌真实输出；论文数字与 2026 口径分开标注，来源在 `check.refs` |
| ⑥ [SGLang HiCache](index.html#hicache/think) | 先猜换实例能否复用，再读 8 节。第 3 节介绍 Mooncake Store 接入，第 5 节比较六种分布、四档带宽下的取回和重算耗时。实验由 `example/hicache_sim.py` 生成，附自测与参考资料。 |
| ⑦ KV 系统评估章 | 三段式章节：猜猜看 3 题 → 探索 11 节（先定问题：host memory/网络改变哪几个量、**口径**（TTFT、TPOT/TBT、tokens/s、命中率要一起报）、负载与 trace（先固定工作集）、容量（host memory → KV token → 命中率 → 省 prefill）、**带宽与路径：DRAM、PCIe 5/6、200G/400G 网络**（含回本带宽与网络预算 B_need）、**tokens/s：四个上限与瓶颈迁移**、**什么时候不值得（breakeven）：回本带宽、命中率、decode 瓶颈与 TCO**、**怎么测 + LMCache/Mooncake 侧重点**（A/B、工具、报告模板；两系统评估侧重也并入此节）、**host memory × PCIe × 网络 → TTFT 与 tokens/s 计算器**、仿真代码、自查与来源）→ 我问你答：前后对照 + 易错红线 + 归因 + 一句话总结 + 快问快答 + 开放思考（参考默认折叠）；`example/kveval_sim.py` 在 build 期运行并内嵌真实输出；合成 trace + 8 GPU 的教学量级模型，非 benchmark，口径与边界见 `model` / `check` |
| 归因 | 不单独成页：并入每章「我问你答」阶段（3 张卡）；我问你答包含前后对照、易错红线、归因、一句话总结、快问快答、开放思考与折叠参考总结；跨章综合在学习反馈的按概念对照 |
| 推理网络 · 总览 | 三段式章节：猜猜看 3 题 → 探索 7 节（推理为何需要网络、NCCL、**ring 模拟器**、RoCE/RDMA、**PD 分离计算器**、**Python 仿真代码**、网络账本）→ 我问你答：前后对照 + 易错红线 + 归因 + 一句话总结 + 快问快答 + 开放思考（参考默认折叠）；左侧章节导航 + 分节跳转 |
| 推理网络 · NCCL 学习章节 | 三段式章节：猜猜看 3 题 → 探索 9 节（NCCL 定位、六个 collective、**ring 逐步播放器**、tree、**α-β 扫描与 crossover**、拓扑、测量/排查、**Python 仿真代码**、自查）→ 我问你答：前后对照 + 易错红线 + 归因 + 一句话总结 + 快问快答 + 开放思考（参考默认折叠）；`example/nccl_sim.py` 在 build 期运行并内嵌真实输出 |
| 推理网络 · ECN + DCQCN | 三段式章节：猜猜看 3 题 → 探索 10 节（ECN/WRED 标记、CNP 与 DCQCN 闭环、**交换机组网与配置**、**服务器侧配置**、PFC 无损与风险、**RDMA 业务优先级/PFC**、**ECN 优先级与阈值**、排障、仿真代码、自查）→ 我问你答：前后对照 + 易错红线 + 归因 + 一句话总结 + 快问快答 + 开放思考（参考默认折叠） |
| LLM 优化 · 总览 | 三段式章节：猜猜看 3 题 → 探索 11 节（先找瓶颈、优化地图、**FlashAttention HBM 计算器**、PagedAttention、**量化计算器**、**投机解码加速比**、调度与系统、LLM 结构、选型决策、仿真代码、自查）→ 我问你答：前后对照 + 易错红线 + 归因 + 一句话总结 + 快问快答 + 开放思考（参考默认折叠） |
| LLM 评测 | 三段式章节：猜猜看 3 题 → 探索 11 节（性能 vs 能力、评测地图、BigCodeBench、SWE-bench、ClassEval、pass@k / 置信区间、harness 与命令、Qwen3-Coder 分层方案、评测成本、仿真代码、自查）→ 我问你答：前后对照 + 易错红线 + 归因 + 一句话总结 + 快问快答 + 开放思考（参考默认折叠）；`example/eval_sim.py` 的 pass@k / Wilson / 成本输出在 build 期注入 |
| 显存计算器（通用预设） | 左侧 5 节导航：LLM/量化/KV 精度/上下文/并发/GPU/host memory 输入，输出权重+KV+运行时、是否放得下、prefill 计算下限、decode 带宽上限；第 3 节并排比较一次性加载与多轮续聊的单请求首字等待和体感。调节本轮新增量（默认 512 tok）和历史前缀命中比例（默认 100%），点「再加一轮」观察上下文逐步增长。首字等待按 ≤1 s 即时、≤3 s 可用、≤5 s 偏慢、>5 s 卡分档。两种场景共用完整 KV 和单请求 decode 上限（≥50 很跟手、≥30 舒服、≥20 流畅、≥10 偏慢、<10 卡，单位 tok/s）。优化建议包含命中 KV 从 host 搬回的额外时间、一次性加载时 TTFT ≤3 s / ≤1 s 对应的最大 n、线性扩卡到 4/16 卡以及达标所需卡数、KV 换 q8_0/q4_0 后的单请求 decode 与 GPU 并发、host offload 只扩容量；第 4 节「显存不够时：host memory 当 KV 的二级层」按当前配置实时算每请求 KV、GPU KV 预算、全放 GPU / 加 host 后能驻留的并发数、从 host 搬回 1 个请求的耗时（TTFT，命中 offload 前缀才付这一次）、对比重新 prefill 省多少倍、若每步从 host 读 KV 的 decode 上限，并显示当前并发（batch）需要的 host memory（GPU KV 预算之外的 KV，含预留够不够、还差多少）；并发滑杆与 Host memory 滑杆下方都实时提示「需 offload 到 host ≈ 多少 GB」与预留状态（未开启 / 够 / 还差）；「这条配置能跑吗」的标签带 `host offload 开（X GB）/ 关`，结果区分「宽裕 / 紧张（无需 offload）」「能跑（KV 放 host，需 offload X GB）」「放不下（host offload 未开启，需 offload X GB → 调到 ≥ X GB）」「放不下（host 不够，还差 Y GB）」「放不下（权重超预算，host 只搬 KV 帮不上）」；第 4 节有「当前并发 N 个需 offload 到 host」卡片（对应 vLLM `--kv-offloading-size` + `--kv-offloading-backend native`；host 只扩容量，不扩活跃 decode 带宽）；权重 / KV 精度默认取模型官方发布精度（`presets[].recommend`：Qwen3-Coder-30B-A3B → FP8、Qwen2.5-Coder-32B 与 TinyModel → BF16，KV 统一 fp16/bf16 2 B），切换模型时自动重设、仍可手动改；上下文滑杆走对数刻度 2,048 → 2,097,152 tok（2M），并为 2K / 8K / 32K / 128K / 262,144（锚点 LLM 原生上限）/ 512K / 1M / 2M 提供快捷值 |
| 数学与算法 | 从向量和概率、模型结构、训练与后训练，读到采样、检索、量化、缓存、并行与评测。支持页内和全站搜索、按条目直达、联动章节。 |
| 名词表 | 工具页：22 章 308 词专有名词/缩写（含 LMCache / Mooncake / HiCache / KV 系统评估 四组），按阅读顺序分组，每条一句话；顶部搜索跨章过滤，组内「去读这一章」直达章节探索 |
| ⑧ 学习反馈 | 学完再做 10 题**后测**（同概念换问法，同样带概要 + 详情，覆盖认识 GPU / KV 三章 / 推理网络 / 认识 LLM / LLM 优化；LMCache / Mooncake / HiCache / KV 系统评估 通过章节预测题、章节测验与归因评估）：前测/后测分数、按概念对照（提升/维持/退步）、学习完成度（211 步 / 23 个学习视图）、**各章章节测验得分**、错题回看链接（可直达章节/解剖页）；总结给「概要 + 详细描述」两层 |

> 显存计算器和名词表为工具页。「数学与算法」的速查目录提供独立章节入口，按三阶段学习，单独记录进度。

顶栏保持单行。「课程」包含前测、专业专题、反馈和五组主线章节。「名词表」和「数学与算法」各有独立的顶栏按钮。「工具」包含显存计算器、全站搜索、公式手册和推理实验室。「我的学习」常显进度、复习、笔记，其余功能放在「更多」。方向键在菜单项之间循环，Esc 关闭并返回触发按钮。章节导航统一在**左侧轨道、可收缩**——头部显示当前章节名与进度，下面直接是三阶段（猜猜看/探索阅读/我问你答），探索阶段展开步骤列表；折叠状态记忆、窄屏默认收起；非探索阶段只保留阶段列表。KV 七章切换在顶栏「认识 KVCache」菜单（LMCache / Mooncake / HiCache / KV 系统评估 是文档型章节，各有 9 / 9 / 8 / 11 节）。认识 GPU/认识 KVCache/推理网络/认识 LLM/LLM 优化使用**章节三段式左栏**（三阶段 + 每章 6–11 个教程小节，点击滚动、滚动高亮；LMCache / Mooncake 各 9 节、KV 系统评估 11 节）；LLM 结构已是三段式章节（左栏为三阶段 + 10 个教程小节），显存计算器、名词表和数学速查目录均为工具页，各有（共用同一套）**小节导航**（与章节导航同款：200px 可折叠左栏，窄屏默认收起成顶部条），由 `h2` 自动生成并在换预设/拉滑杆后重建。亮/暗主题切换、键盘导航（←/→/空格）和 `file://` 离线支持；KV 三章探索是连续长页：所有 step 一次铺开，每节内联代码、讲解和可视化；左侧步骤导航是滚动定位，不切页；LMCache / Mooncake / HiCache / KV 系统评估 用同一套左侧章节导航 + 整篇教程，没有代码 pane（仿真源码在各自 codeSection 节）。所有章节探索统一 1000px 居中正文，小节显示序号/总数和顶部 sticky 当前进度；文档 h2 不再自带数字，避免与导航重复。没有代码的步骤不渲染代码块。探索阅读里点小节代码头的文件名、文档章节「仿真代码」头的文件名，或页尾「代码：…」「讲解：…」链接，会弹出**阅读框**：代码模式给整份源码 + 原行号，KV 章节自动高亮并滚到本节代码，可切换「只看本节 / 显示全文」；Markdown 模式给整份 `*_READING.md`（渲染后的标题/表格/代码），按当前小节定位并标「当前小节」，顶部下拉可跳任意小节。Esc、✕ 或点遮罩关闭（Ctrl/⌘ 点击链接仍在新窗口打开原始文件）。猜猜看底部始终有可点的「进入探索阅读」按钮（未答完显示「先跳过」），我问你答底部有「下一章」按钮；所有回答都不强制；探索阅读的小节内不放按钮，只显示「序号 / 总数」和顶部 sticky 当前进度；顶部 sticky 右侧与页尾卡片都提供「进入 💬 我问你答」导航。不做滚动/下滑自动跳转，避免误操作；探索阅读通过页面滚动和左侧步骤/小节导航定位，KV 探索的左侧步骤点击是滚动定位、每节显示序号和 sticky 当前进度，跳转后顶部章节菜单和左侧导航同步更新；最后一章 eval 读完后进入学习反馈。移动端（≤980px）连续长页继续，代码片段横向可滚。设计见 [`DESIGN.md`](DESIGN.md)。

## 改内容后重新生成

页面里的代码、讲解、步骤、题目、trace 都从仓库文件生成，不要在 `data/*.js` 里手改：

```bash
python3 web/tools/build.py
python3 web/tools/test_build.py
node web/tools/unit.mjs
python3 -S web/tools/build.py
```

第一条命令会使用本机已安装的 PyTorch，只有缺少 torch 本身时自动回退。最后一条与 CI 一致，使用标准库生成提交版本。提交时一起检查 `web/data/*.js` 和 `web/index.html`。CI 重建后检查三份文件无差异，Pages 发布依赖该提交的验证结果。每周一 UTC 03:17 或手动运行 torch.yml，独立验证真实示例和 logits 误差。

- 章节注册表 `web/tools/chapters.json` 统一维护分组、顺序、菜单、标题和文档小节。修改后运行构建，`index.html` 里 `chapters:start` 至 `chapters:end` 的导航会自动更新。代码章的步骤仍来自各自 steps 文件。
- 静态资源带 `?v=YYYY-MM-DD-内容摘要`。改了 `assets/` 或 `data/` 后运行构建，按文件内容自动更新版本号，避免 GitHub Pages 缓存混用新旧 JS/HTML（曾因此点出 `#undefined`）。
- 代码：`example/kv_cache.py`（`ast` 解析符号区间）
- 讲解：`example/KV_CACHE_READING.md`（按 `##` / `###` 切节）
- 步骤：`web/tools/steps.json`
- 思考层：`web/tools/pedagogy.json`（预测题、每步 question、归因卡片、反思提示）
- LLM 结构：`web/tools/anatomy.json`（预设架构、8 步生成流水线、GPU 加载阶段、kernel 表、GPU 函数地图 `gpuFunctions`）；参数量/KV 由 `build.py` 按公式计算并断言；`example/structure_sim.py` 在 build 期运行并注入 stdout
- 推理网络 · 总览：`web/tools/net.json`（NCCL/RoCE/PD 文案与表格；章节 lesson 在同文件的 `lesson` 字段；模拟器与计算器在 `assets/net.js`；纯 Python 仿真 `example/net_sim.py`，build 期运行）
- 推理网络 · NCCL 学习章节：`web/tools/nccl.json`（九节教程 + lesson；渲染器 `assets/nccl.js` + `assets/nccl.css`；仿真 `example/nccl_sim.py`，build 期运行并注入 stdout）
- 推理网络 · ECN + DCQCN：`web/tools/ecn.json`（十节教程 + lesson；渲染器 `assets/ecn.js` + `assets/ecn.css`；仿真 `example/ecn_sim.py`，build 期运行并注入 stdout）
- 认识 GPU · GPU：`web/tools/gpu.json`（十节教程 + lesson；渲染器 `assets/gpu.js` + `assets/gpu.css`；仿真 `example/gpu_sim.py`，build 期运行并注入 stdout）
- 认识 GPU · NPU 与国产算力：`web/tools/npu.json`（八节教程 + lesson；渲染器 `assets/npu.js` + `assets/npu.css`；仿真 `example/npu_sim.py`，build 期运行并注入 stdout）
- Transformer 与 LLM：`web/tools/transformer.json`（九节教程 + lesson；渲染器 `assets/transformer.js` + `assets/transformer.css`；仿真 `example/transformer_sim.py`，build 期运行并注入 stdout）
- 认识 GPU · CUDA 执行模型：`web/tools/cuda.json`（九节教程 + lesson；渲染器 `assets/cuda.js` + `assets/cuda.css`；仿真 `example/cuda_sim.py`，build 期运行并注入 stdout）
- LLM 优化：`web/tools/opt.json`（十一节教程 + lesson；渲染器 `assets/opt.js` + `assets/opt.css`；仿真 `example/opt_sim.py`，build 期运行并注入 stdout）
- LLM 评测：`web/tools/eval.json`（十一节教程 + lesson；渲染器 `assets/eval.js`；仿真 `example/eval_sim.py`，build 期运行并注入 stdout；pass@k / Wilson 置信区间 / 成本账本）
- 三个独立引擎章节各用一份 `vllm.json`、`sglang.json`、`llamacpp.json` 和同名 `example/*_sim.py`。每个实验的九组结果来自 Python 输出。
- 推理引擎总览：`web/tools/engine.json`（十一节教程 + lesson；渲染器 `assets/engine.js`；仿真 `example/engine_sim.py`，build 期运行并注入 stdout）
- 认识 KVCache · LMCache：`web/tools/lmcache.json`（九节教程 + lesson；渲染器 `assets/lmcache.js` + `assets/lmcache.css`；仿真 `example/lmcache_sim.py`，build 期运行并注入 stdout）
- 认识 KVCache · Mooncake：`web/tools/mooncake.json`（九节教程 + lesson；渲染器 `assets/mooncake.js` + `assets/mooncake.css`；仿真 `example/mooncake_sim.py`，build 期运行并注入 stdout）
- 认识 KVCache · HiCache 的八节教程与测验见 `web/tools/hicache.json`，`assets/hicache.js` 展示 `example/hicache_sim.py` 的 24 种结果。
- 认识 KVCache · KV 系统评估：`web/tools/kveval.json`（十一节教程 + lesson + `model` / `hitCurve`；渲染器 `assets/kveval.js` + `assets/kveval.css`；仿真 `example/kveval_sim.py`，build 期运行并注入 stdout）
- 名词表：`web/tools/glossary.json`（22 章 308 词，按阅读顺序分组；渲染器 `assets/glossary.js`；`build.py` 的 `check_glossary` 按 `GLOSSARY_CHAPTERS` 校验组顺序、每组覆盖一章与术语出处）
- 新章来源与口径：LMCache / Mooncake 的「论文/文档时代 → 2026 现状」表述和数字出处写在各自 JSON 的 `check.refs`；KV 系统评估的合成 trace、8 GPU 假设、PCIe 4/5/6 与 TE 25/50/87/190 档位、回本/TCO 与「量级模型、非 benchmark」边界写在 `kveval.json` 的 `model` / `check`，且 `hitCurve` 与 `example/kveval_sim.py` 一致；四章的 `think` 都带 `step` 映射、`open` 开放思考 1 题，所有回答可选；sim 与正文里的性能数字都是「量级」账本（公开资料 + 公式估算 / 教学模型），不是生产 benchmark
- LLM 训练：`web/tools/train.json`（章节 lesson 在同文件的 `lesson` 字段）（步骤/账本/并行/清单）+ `example/train_tiny.py`（build.py 只读源码，不执行）+ `example/train_sim.py`（build 期运行，注入真实输出）
- 章节测验：每章 lesson.quiz 首轮三题，extraQuiz 补充一题，重做时从四个小节中轮换三题（KV 三章在 `pedagogy.json` 的 lessons，文档章节在各自 `<chapter>.json` 的 lesson；每题带 `section`，覆盖不同小节），总结页提交后计分；`lessons.<chapter>.quizAnswers/quizScore/quizSubmitted` 存 `localStorage`
- Markdown 导出：总结页「导出 Markdown」把参考总结、我的总结、反思/归因、章节测验与整章内容写成 `.md` 下载；文档章节导出时用渲染器重建一次内容
- 学习闭环：前测/后测分数、所选 GPU、访问过的视图/步骤都存 `localStorage`（key `whykvc.progress.v1`），
  读写失败后顶部会提示临时保存，仍可答题、计分和导出。刷新或关闭前请导出本章 Markdown。学习反馈页据此生成前后对照；视图/步骤的访问由 `app.js` 在切换时通过 `LK.progress` 记录
- 页面回归：`for f in web/assets/*.js web/assets/viz/*.js web/tools/*.mjs; do node --check "$f" || exit 1; done && node web/tools/smoke.mjs`（headless Chrome，70 路由和 120 个算法章节 × 1440/760/390 + 代码 / Markdown 阅读框互动）
- 状态：`web/tools/collect_traces.py`
  - 装了 PyTorch：跑真实 `generate()` 得到 tokens / logits / 计数
  - 没装：用 README 记录的 token 序列 + `print_summary()` 的断言公式生成解析 trace（文件里会标注 `source: analytic`）
  - 另外生成「多轮 / 多请求」的复用账本（`reuse` 字段），供 Prefix 章第 11 步「多次提问」使用

## 文件

```
web/
├── index.html          # 页面壳（无框架、无 CDN）
├── DESIGN.md           # 设计稿（信息架构、三段式机制、P0–P18）
├── assets/
│   ├── style.css
│   ├── app.js          # 40 个学习章节、工具视图、步骤与滚动联动
│   ├── codeview.js     # Python 高亮 + 行号 + 代码区滚动
│   ├── codereader.js   # 探索阅读阅读框：代码全文 / Markdown 文档 + 本节定位 + Esc 关闭
│   ├── workshop.js     # 全局前后测、路线图和反馈
│   ├── router.js / navigation.js / players.js / reading.js
│   ├── progress.js / reflection.js / markdown.js / model.js / ui.js
│   ├── study.js / study.css / library.js / backup.js / paths.js / topics.js
│   ├── experiments.js / cases.js / lab-model.js / lab.js
│   ├── anatomy.js      # LLM 结构章节：组成 / 层与维度 / token 流水线 / GPU 加载 / kernel / 仿真
│   ├── deepseek.js     # Flash-1017 显存和多机部署估算
│   ├── calc.js         # 显存计算器：权重/KV/运行时、体验阈值与 host memory 二级层
│   ├── train.js        # 训练章节：账本 / 计算器 / 并行 / 训练与仿真代码
│   ├── net.js          # 推理网络总览：NCCL 模拟 / RoCE / PD 计算器 / 仿真代码
│   ├── nccl.js         # NCCL 学习章节：逐步播放器 / α-β 扫描 / 拓扑 / 仿真代码
│   ├── cuda.js         # CUDA 执行模型：occupancy / coalescing / roofline / graph / 字节账
│   ├── gpu.js          # 认识 GPU：CPU/GPU 对比、存储层级、L1/L2、生态、仿真代码
│   ├── npu.js          # NPU 与国产算力：执行模型、厂商地图、软件栈、选型
│   ├── transformer.js  # Transformer：自注意力、缩放定律、为什么 LLM 胜出
│   ├── ecn.js          # ECN + DCQCN：WRED 阈值、PFC/DCQCN、DSCP→TC、组网、仿真代码
│   ├── opt.js          # LLM 优化：瓶颈地图、FlashAttention/量化/投机解码计算器、选型
│   ├── eval.js         # LLM 评测：benchmark 地图、pass@k / Wilson 实验台、harness 与成本
│   ├── engine.js       # 推理引擎总览与三款引擎独立章节、KV 账本、连续批处理、仿真代码
│   ├── lmcache.js      # LMCache：KV cache 管理层、分层复用、回本计算器
│   ├── mooncake.js     # Mooncake：Transfer Engine / Store / Conductor 演进、P/D 配比计算器
│   ├── hicache.js      # SGLang HiCache 分层复用与共享存储实验
│   ├── kveval.js       # KV 系统评估：指标口径、host memory × PCIe × 网络计算器、回本/TCO 与 A/B 方法
│   ├── nccl.css / cuda.css / gpu.css / npu.css / transformer.css / ecn.css / opt.css / lmcache.css / mooncake.css / kveval.css  # 深造章节的专属样式
│   ├── math.js         # 数学与算法的目录、章节与交互实验
│   ├── glossary.js     # 名词表：按章节渲染 + 跨章搜索
│   ├── sectionnav.js   # 三个工具页共用的小节导航
│   └── viz/kv.js       # 第 1 章的可视化组件
├── data/               # 生成物（已生成，双击即用）
│   ├── math-chapters.zip # 算法章节 Markdown 合集
│   ├── data.js         # 代码 + 讲解 HTML + steps + 思考层内容 + glossary + math
│   └── traces.js       # 生成状态快照 + reuse 账本
└── tools/
    ├── build.py
    ├── collect_traces.py
    ├── deepseek.json      # Flash-1017 参数、GPU 与参考资料
    ├── chapters.json / chapters.py  # 章节注册表、校验与顶栏菜单生成
    ├── test_build.py     # 构建回归
    ├── learning.mjs      # 学习闭环、主题和存储故障回归
    ├── check_kveval.py   # 浏览器与 Python 仿真交叉验证
    ├── smoke.mjs          # headless Chrome 冒烟（70 路由和 120 个算法章节 × 1440/760/390 + 代码 / Markdown 阅读框互动）
    ├── steps.json
    ├── pedagogy.json
    ├── net.json / train.json
    ├── nccl.json / cuda.json / ecn.json / gpu.json / npu.json / transformer.json / opt.json / eval.json / engine.json
    ├── vllm.json / sglang.json / llamacpp.json
    ├── lmcache.json / mooncake.json / hicache.json / kveval.json
    ├── math_lessons.py    # 构建算法章节、测验和 Markdown 合集
    ├── math.json           # 数学与算法的条目、关联小节与论文
    ├── glossary.json       # 主线 308 词和专业专题 144 词（构建校验出处）
    └── anatomy.json
```
