# whykvc 交互式阅读器 · 设计稿

<!-- course-stats --> 共 40 章 · 319 个探索小节 · 452 个术语

另有独立的数学与算法学习路径，共 120 章、600 个探索小节。

把「阅读导图」和「示例代码」合并成同一个页面：**左侧步骤导航（可收缩）、右侧上代码 / 下讲解（上下阅读），底部保留前后步与计数器**，每一步都能看到「代码执行到哪一行、内部状态变成什么样」，还能改参数、看计数器、回放动画。

**v2（本轮）把主线从「读」改成「想」**：先让用户预测、归因，再把代码与 trace 作为证据揭晓，最后要求用自己的话总结。知识不是目标，思考、反思、总结才是。

关键约束：讲解文字和代码都从仓库现有文件生成，不在 HTML 里手抄；页面零依赖、可离线、双击 `index.html` 就能开。

## 1. 目标与非目标

**目标**

- 读代码 → 看状态 → 改参数，形成闭环；每个结论都能在页面上「跑」一遍。
- 一份事实来源：`example/*.py` 是代码的唯一来源，`example/*_READING.md` 是讲解的唯一来源，`README.md` 是总览的来源。
- 可深链：`#kv/3`、`#kv/L186` 这种 URL 能分享到具体步骤/代码行。
- 键盘可用：`←/→` 步进、`空格` 播放/暂停、`Home/End` 跳首尾。

**非目标**

- 不做通用 IDE / 在线 playground，不做任意代码执行。
- 不在浏览器里跑 Python（trace 由 Python 预生成，见 §6.3）。
- 不引入前端框架、npm、CDN。

## 2. 设计原则

1. **问题驱动**：每个知识块之前先放一个「猜猜看」；用户没表态，不展开解释。
2. **以证据代替结论**：代码、trace、计数器是证据；正文只回答用户已经产生的疑问。
3. **单一事实来源**：代码、讲解、数据分别来自 `example/*.py`、`*_READING.md`、构建脚本；HTML 只做渲染。
4. **渐进增强**：没有 JS 也能读完整讲解（服务端渲染好的 `<noscript>` 版本或静态章节页）。
5. **零运行时依赖**：生成物 `data.js` 提交进仓库，打开即用，`file://` 也能工作（用 `<script>` 注入数据，不用 `fetch`）。
6. **可链接**：应用状态（章节/步骤/高亮行/参数）全部写进 URL hash。
7. **性能预算**：首屏 < 300 KB，全量 < 1.5 MB，无网络请求。

## 3. 信息架构

当前入口顺序是「猜猜看 → 认识 GPU（GPU / NPU 与国产算力 / CUDA 执行模型，三章三段式） → 认识 LLM（Transformer 与 LLM / LLM 结构 / LLM 训练 / 推理引擎总览 / vLLM / SGLang / llama.cpp） → 工具 → 显存计算器 / 顶栏「名词表」和「数学与算法」 → 认识 KVCache（七章三段式：单请求 / Prefix / Paged / LMCache / Mooncake / HiCache / KV 系统评估） → 推理网络（总览 / NCCL 学习章节 / ECN + DCQCN，三章三段式） → LLM 优化 → LLM 评测（三段式） → 后测 → 反馈」；多次提问与归因不再单独成页：

| 视图 | 作用 | 内容来源 |
| --- | --- | --- |
| 猜猜看 | 10 题前测，覆盖 LLM 构成 / 一次提问 / 多轮 / 多请求 / 三层分工等 | `web/tools/pedagogy.json` |
| ① 探索（第 1 章） | 14 步代码 ↔ 讲解联动；每步先放「猜猜看」再展开证据 | `kv_cache.py` + `KV_CACHE_READING.md` |
| ② Prefix 章的「多次提问」步骤 | 多轮对话 / 多请求共享前缀模拟器，现场比较 prefill 与 KV 占用 | `traces.reuse` |
| 每章「我问你答」内嵌可选归因 | 3 张卡分到「LLM / GPU / 引擎」；归因、反思、我的总结、章节测验都可跳过，完成本章不校验 | `pedagogy.json` |
| ④ LLM 结构 | 三段式：LLM 组成、参数/维度/层数、参数如何参与 token 生成、GPU 加载、kernel 表、GPU 函数地图、运行时、结构仿真 | `anatomy.json` + `anatomy.js` + `structure_sim.py` |
| ④b LLM 训练 | 三段式章节：训练 step、显存账本、并行/省显存、最小训练脚本 + 每卡显存计算器 | `train.json` + `train_tiny.py` |
| ④b2 推理引擎（认识 LLM 第 4 章） | 三段式章节：引擎职责、请求生命周期、vLLM、SGLang、llama.cpp、对比、KV 与 host 二级层、连续批处理、选型 + 仿真 | `engine.json` + `engine.js` + `engine_sim.py` |
| ④c 推理网络 · 总览 | 三段式章节：NCCL collectives/ring 模拟、RoCE/RDMA、PD 分离 + KV 传输计算器 | `net.json` + `net.js` |
| ④d NCCL 学习章节 | 三段式章节：collectives、ring/tree 逐步播放、α-β 扫描与 crossover、拓扑、排查清单 + 仿真代码 | `nccl.json` + `nccl.js` + `nccl_sim.py` |
| ④e ECN + DCQCN | 三段式章节：ECN/WRED 标记与 CNP、DCQCN 速率收敛、交换机组网/配置、服务器侧 RoCEv2/PFC/ECN、无损策略、RDMA 业务优先级/PFC、ECN 优先级/阈值、排障 | `ecn.json` + `ecn.js` + `ecn_sim.py` |
| ④f 认识 GPU · GPU | 三段式章节：CPU/GPU/NPU 分工、CPU vs GPU 延迟/吞吐、LLM 适配、GPU 取代不了 CPU、显存层级与 L1/L2 cache、访存模式、CUDA/ROCm/昇腾/HCU 生态 | `gpu.json` + `gpu.js` + `gpu_sim.py` |
| ④f2 认识 GPU · NPU 与国产算力 | 三段式章节：GPU/NPU/ASIC 执行模型、国际/国产厂商地图、软件栈、LLM 选型 | `npu.json` + `npu.js` + `npu_sim.py` |
| ④g 认识 GPU · CUDA 执行模型 | 三段式章节：grid/block/warp/SM、occupancy 计算器、内存层级、coalescing、roofline、CUDA Graph + 字节账 | `cuda.json` + `cuda.js` + `cuda_sim.py` |
| ④h Transformer 与 LLM | 三段式章节：自注意力、架构、时间线、缩放定律、为什么 LLM 胜出、边界 + 账本仿真 | `transformer.json` + `transformer.js` + `transformer_sim.py` |
| ④i LLM 优化（下拉：总览 / FlashAttention / 量化 / 投机解码 / LLM 评测） | 三段式章节：瓶颈地图、FlashAttention、PagedAttention、量化、投机解码、调度/结构优化、选型决策 + 计算器 | `opt.json` + `opt.js` + `opt_sim.py` |
| ④j LLM 评测（LLM 优化下拉） | 三段式章节：评测地图、BigCodeBench、SWE-bench、ClassEval、pass@k / Wilson 置信区间、harness 与命令、Qwen3-Coder 分层方案、评测成本 + pass@k 实验台 | `eval.json` + `eval.js` + `eval_sim.py` |
| LMCache | 三段式章节（KV cache 管理层）：KV 为什么需要外置缓存、v0.5.x MP 架构（RequestServer 默认 gRPC）、与 vLLM prefix cache 的区别、L1/L2 分层（L1→GPU 走 CUDA IPC/PCIe）、PD 传输、CacheGen（MP 尚 coming soon）/ CacheBlend、KV 复用回本计算器、仿真代码、来源 refs | `lmcache.json` + `lmcache.js` + `lmcache_sim.py` |
| Mooncake | 三段式章节（KVCache-centric）：负载与论点、FAST'25 论文 → 2026 基础设施（Conductor 演进）、Store（Master 目录 / 客户端直传）、Transfer Engine、调度（PD 配比 / cache-aware 路由 / early rejection）、命中率账本、P/D 配比 × 命中率计算器、仿真代码、来源 refs | `mooncake.json` + `mooncake.js` + `mooncake_sim.py` |
| KV 系统评估 | 三段式章节（评估方法）：问题与变量、TTFT/TPOT/TBT/tokens/s/命中率口径、workload 与 trace、host memory 容量→命中率、带宽与路径（PCIe 4/5/6、200G/400G、TE、B_need 预算）、四个上限与 tokens/s、回本带宽/命中率/decode 瓶颈/TCO（`breakeven`：何时不值得）、A/B 方法与 LMCache/Mooncake 侧重点、host memory × PCIe × 网络 → TTFT 与 tokens/s 计算器、仿真代码、来源 refs | `kveval.json` + `kveval.js` + `kveval_sim.py` |

总览不再是独立页面：`README.md` 的「为什么需要 KV Cache」收进「猜猜看」页的折叠区，作为忍不住想看结论时的证据。

## 3.5 教学逻辑 v2：预测 → 证据 → 归因 → 表达

这条主线回答三个问题，也是页面上所有交互存在的理由：

1. **一次提问时，KV cache 省了什么？** → 先猜 decode 每步做什么，再用 92 vs 15 的计数器和双栏播放验证。
2. **多次提问时，它又多出什么作用？** → 多轮对话 vs 多请求共享前缀，亲手加一轮/加一个请求，观察「省计算」和「省显存」不是一回事。
3. **LLM、GPU、引擎各负责哪一段？** → 把 12 张卡片分到三层，再用自己的话解释一次。

四个环节：

| 环节 | 用户要做的动作 | 页面给的反馈 | 防止的事 |
| --- | --- | --- | --- |
| 猜猜看 | 从选项里挑一个（承诺答案） | 立刻标出对/错 + 一小段「参考」 | 不思考直接翻答案 |
| 探索 | 点「猜猜看」展开，再读代码/证据 | 代码高亮、trace、计数器 | 把正文当课文背 |
| 多次提问（Prefix 章内） | 加一轮对话 / 加一个请求 | prefill 与 KV 的对比条 | 把多轮和多请求混为一谈 |
| 归因（每章反思阶段内） | 3 张卡分类、提交 | 逐条理由 + 参考总结（先写后看） | 只会复述、不会归因 |

三条硬规则：

- **先表态，再揭晓**：预测题和「猜猜看」都不默认展开；展开动作由用户触发。
- **不评判人，只对照**：选错只标红并给参考理由，不算分；归因练习才给命中数。
- **留下自己的话**：总结写进 `localStorage`，可复制；参考总结只有点了「对照参考」才出现。

这一层和 P0/P1 的关系：**代码联动、计数器、缓存网格仍然是必要的证据层**，但它们从「主角」降级为「验证用户假设的工具」。

## 3.55 学习闭环：设定 → 前测 → 学习 → 后测 → 反馈（v2.2）

用户需要先知道「这次学的是哪个 LLM、跑在什么 GPU 上」，否则后面的显存/带宽数字没有着力点。

- **本次学习设定**（猜猜看页顶部）：锚点 LLM Qwen3-Coder-30B-A3B 的规格卡（30.53B / 3.35B 激活、48 层、hidden 2048、32/4 头、128 expert、256K 上下文、96 KiB/token、Q4 18.5 GB）；GPU 可选 RTX 4090/RTX PRO 6000 96GB/RTX 6000D 84GB/5090、A100 80GB、Apple M2 16GB，展示显存/带宽/BF16 算力/PCIe，并实时给出「Q4 + 32K KV + 运行时 ≈ 23 GB → 能否跑、decode 理论上限、prefill 计算下限」。
- **学习路线图**（猜猜看页）：5 个阶段（GPU → LLM → KVCache → 推理网络 → 优化）的纵向路线，22 个章节节点直接跳到 `#<chapter>/think`（KVCache 阶段七章：单请求 / Prefix / Paged / LMCache / Mooncake / HiCache / KV 系统评估；路线图标「核心 5 站 · 约 3 小时 · 进阶 15 章」），显存计算器作为工具链接；节点按 `lessons.<ch>.summary` 显示 ✓，阶段显示完成数；放在学习设定之后、前测之前。
- **前测（评分）**：10 题，选完点提交才显示对错和解释；分数存 `localStorage`，作为基线。避免「边做边看答案」。
- **后测（评分）**：同概念换问法的 10 题，提交后生成反馈。
- **问题两层**：每题都有「考什么」一句话概要 + 可展开的「背景 / 怎么想」详细描述，帮助理解题意但不泄露答案。
- **反馈页**：前测/后测分数、变化、按概念对照（提升/维持/退步/仍需复习）、学习完成度（探索步骤数、访问视图数）、错题回看按钮（直达对应章节步骤/视图）；最后的总结也是「概要 + 详细描述」两层。
- 完成度记录：`app.js` 在切换视图/步骤时写 `LK.progress`（`whykvc.progress.v1`）。

## 3.58 三段式章节（v2.4）

**v2.5 收束**：取消独立的「多次提问」「归因与总结」页——多次提问作为 Prefix 章第 11 步内嵌模拟器；三层归因拆成每章 3 张卡，并**与提问反思合并为「我问你答」阶段**，提交归因后才能完成本章；跨章归因综合放在学习反馈的按概念对照里。

每章不再只是「一组阅读步骤」，而是一个完整学习单元：

| 阶段 | 内容 | 记录（都不强制） |
| --- | --- | --- |
| 猜猜看 | 3 道预测题（选完才揭示，不计分；可直接跳过） | 全答过 → `lessons.<ch>.think`；未答也显示「可选」 |
| 探索阅读 | 现有 steps：代码 ↔ 讲解 ↔ 可视化 | 记录 `exploreMax` |
| 我问你答 | 2–4 个开放问题 + 可折叠参考；3 张归因卡；我的总结 → 3 题章节测验 → 参考总结（概要+详细）+ 导出 Markdown | 写多少记多少；「完成本章」始终可点 → `reflect` + `summary`；测验提交 → `quizScore` |

- 左侧轨道直接显示三阶段与完成状态（猜猜看/探索阅读/我问你答），探索阶段下面展开步骤列表；KV 七章（单请求 / Prefix / Paged / LMCache / Mooncake / HiCache / KV 系统评估）的切换放在顶栏「认识 KVCache」菜单，不在左栏重复。非探索阶段仍保留三阶段，隐藏步骤列表、代码 pane / 可视化 / 底部控制条。
- 未完成时显示锁定页：每章状态 + 「去学习」按钮。

## 3.59 章节测验、Markdown 导出与移动代码抽屉（v2.6）

- **章节测验**：每章 `lesson.quiz` 3 题且带 `section`（KV 三章在 `pedagogy.json`，文档章节在各自 JSON 的 lesson），渲染在「我的总结」之后、参考总结之前；提交前不显示对错，提交后显示 `quizScore`、每题解释与「重做章节测验」。状态存 `lessons.<chapter>.quizAnswers / quizScore / quizSubmitted`，学习反馈页汇总各章得分。
- **Markdown 导出**：总结页「导出 Markdown」生成 `whykvc-<chapter>.md`，包含参考总结、我的总结、反思/归因、章节测验和整章内容；文档章节导出时用对应渲染器在游离 DOM 重建教程并转 Markdown，KV 三章直接取 steps 的讲解 HTML。浏览器端用 Blob + `<a download>`，`file://` 也可用。
- **移动代码抽屉**：≤980px 时 KV 代码 pane 默认 `code-collapsed`，只保留 pane header（文件 + 「展开代码 ▾」），点击展开为 42vh 的可滚动代码区；按钮 `aria-expanded` 同步，桌面隐藏。代码区不再固定占 42vh，正文获得更多首屏空间。

## 3.60 可信测评、完成门槛与单位统一（v2.9）

- **测评**：修正后测 b2（8-token prompt + 7 个新 token → 8 + 6 = 14）；前/后测的 `detail` 改写为「背景 / 怎么想」，不出现正确选项原文；选项在题库中打散，避免答案集中在 A/B；每章章节测验扩到 3 题并新增 `section` 字段，覆盖不同小节，删掉与 think 题重复的题目。
- **完成门槛（v3.3 已取消）**：v2.9 曾要求归因已提交、至少 2 条反思、自己的总结、章节测验提交后才能完成；v3.3 改为全部可选（见 3.64），避免把「读完一章」变成填表任务。
- **顺序**：反思 → 归因 → 我的总结 → 章节测验 → 参考总结 → 完成/导出；参考总结不再提前出现在测验之前。
- **路线图**：顶部新增「KV 核心路径」（LLM 结构 → KV → Prefix → Paged → 显存计算器，约 3 小时）以及「进阶选修」说明；22 章不再等价推荐。
- **数字与单位**：容量内部统一 byte，展示用十进制 GB/MB；`calc.js`、`train.js`、`gpu_sim.py`、`train_sim.py` 一致；CPU 分桌面（2ch ~80 GB/s）与服务器（8ch ~400 GB/s）两档；PD 公式补齐 attention 项；CUDA 的「两个数量级」改为约 17.8×。`build.py` 的 `check_question_bank` / `check_question_numbers` / `check_sim_units` 拦截回归。
- **测试与交互**：`.github/workflows/ci.yml` 跑 build + `node --check` + `web/tools/smoke.mjs`（70 路由和 120 个算法章节 × 1440/760/390，active view / console error / 横向溢出）；修复 paged 物理块点击与复用高亮、反馈页 `stage: "summary"` 的跳转。

## 3.62 KV 三章改为上下阅读（v3.1）

- 桌面探索阅读统一为 200px 导航 + 右侧 1000px 居中正文（28px 内边距）；KV 三章 `.chapter` 右侧 `.kv-main` 是连续长页；探索阶段把全部 step 一次渲染成 `.kv-sec`，每节内联该 step 的代码片段、讲解和可视化；`.kv-main` 是唯一纵向滚动区，不再有全局代码 pane 或单步切页。
- 左侧步骤导航是滚动定位；滚动时同步左侧高亮、URL hash、sticky 当前进度，不替换整页内容。所有章节统一用 `.sec-pos` 徽标显示「序号 / 总数」，文档 h2 去掉自带数字，避免和导航重复；探索阅读不再放小节按钮。猜猜看和我问你答阶段仍使用右侧的旧 doc/viz 容器，explore 时隐藏。
- 代码片段只保留该 step 的 `codeRanges` 行（行号沿用源文件，多个 range 按源码顺序合并）；没有代码的 step 不渲染代码块。每个 step 的交互可视化使用独立局部状态，互不共享播放位置。
- 猜猜看底部始终有可点的「进入探索阅读」按钮（未答完为「先跳过」）；我问你答底部有「下一章」按钮；两处都不要求先作答；探索阅读的小节不放导航按钮，只显示序号和 sticky 当前进度。
- 不做滚到底/下滑自动跳转，避免误操作；前进必须点击按钮、上一步/下一步或左侧导航。文档章节的底部上一步/下一步也能切小节；首节上一步回猜猜看，末节下一步进下一章。跳转后顶部章节菜单、左侧导航、URL hash 同步更新。
- 按钮顺序按完整地图：GPU → NPU → CUDA → Transformer → LLM 结构 → 训练 → 推理引擎总览 → vLLM → SGLang → llama.cpp → KV → Prefix → Paged → LMCache → Mooncake → HiCache → KV 系统评估 → 网络 → NCCL → ECN → 优化 → 评测；最后 eval 进入学习反馈。
- ≤980px：左侧步骤导航在顶部，连续长页继续；代码片段横向可滚，不出现代码区内部纵向滚动条。
- 验收：1440px 下 KV 探索只有一个 `.kv-main` 纵向滚动条；左侧步骤点击/滚动定位到对应 `.kv-sec`；760px 下导航折叠、长页仍可滚动；无横向溢出。

## 数学与算法

`#math` 同时提供速查和独立的算法学习路径。12 个主题下的 120 个条目先展示一个问题，展开后给出原理、算例和关联小节。全站搜索通过 `#math/<id>` 打开并定位条目。页内筛选只保留匹配的分组，小节导航同步重建。未知条目回到完整列表。

`web/tools/math.json` 中的 `section` 使用 `章节:小节键`。构建时检查 ID 唯一性、正文、目标小节和可选的 arXiv 编号。运行时 `assets/math.js` 通过 `LK.library.byId` 解析小节序号。新增章节时检查相关条目，`unit.mjs` 校验全部章节有对应链接。

`chapters.json` 用 algorithms 组注册数据源和小节顺序。`chapters.py` 将每个条目展开成一个文档章节，路由为 `#algo-<id>/think|explore|reflect` 和 `#algo-<id>/N`。沿用原生三阶段导航、进度、答题、章节笔记、错题回看与个人 Markdown 导出。算法路径单独计数，最后一章返回目录，保留原有 40 章的学习反馈口径。旧备份没有算法记录时可以继续导入。

`math_lessons.py` 读取 `example/math_sim.py` 的六档计算结果，生成问题与原理、手算、控制变量实验、Python 复算、适用边界五节。每章有 3 道预测题和 4 道轮换测验题，数值选项取自实验。归因使用关联课程的场景。实验是控制其他条件的简化模型，用于解释局部机制。构建同时生成固定时间戳的 `data/math-chapters.zip`，含目录与 120 份独立讲义，不包含学习者的答案。

页首实验固定三个候选词和分数 [2, 1, 0]，用正温度缩放并减去最大值后归一化，再按降序保留累计概率达到 Top-p 的最短前缀，重新归一化。文字和条形图同步显示截取前后的概率。实验只展示分布变化，不进行随机抽样。

## 3.63 名词表：22 章 308 词术语与缩写（v3.2）

- **定位**：顶栏「名词表」（`#glossary`），是工具页，不进入三段式；它把 22 个探索章节的专有名词、缩写和型号名收在一页（当前 22 章 308 词，含 LMCache / Mooncake / HiCache / KV 系统评估 四组），每条一句话，尽量点到该章的数字/机制。
- **单一事实来源**：`web/tools/glossary.json` 按阅读顺序分 22 组，每组 `chapter` 指向对应章节；`build.py` 的 `build_glossary()` 注入 `data.glossary`，`check_glossary()` 硬校验：组顺序固定（`GLOSSARY_CHAPTERS`：gpu → npu → cuda → transformer → anatomy → train → engine → vllm → sglang → llamacpp → kv → prefix → paged → lmcache → mooncake → hicache → kveval → net → nccl → ecn → opt → eval）、覆盖全部 22 章、每组 8–18 条、术语不重复、`term/desc` 长度上限，并且每条术语（或 `aliases`）必须在该章源文件里出现过——避免名词表写成脱离教程的「小词典」。
- **渲染**：`assets/glossary.js` 生成 `.gloss-group` + `.gloss-term`；左栏复用 `assets/sectionnav.js`（200px 可折叠、滚动高亮、`whykvc.sectionnav` 记忆，key=`glossary`），分组标题用 `h2.sec-title` 供其自动收集。每组右上角「去读这一章 →」派发 `lk:navigate`，直达该章探索阅读。
- **搜索**：顶部 sticky 搜索框（`#gloss-q`）按「术语 + 展开名 + 解释」做标点/空格无关的过滤（`Q/K/V == QKV == qkv`），逐组显示「命中 / 总数」，全局显示「匹配 M / 全部 N」；无命中的组保留标题与空状态，保证左栏小节数和滚动定位稳定。Esc 清空。
- **样式**：两列卡片（≤980px 单列），暗/亮主题都用 `--panel/--line/--fg/--dim` 变量；搜索条在桌面 `top:0`、移动端按 `--tool-nav-h` 贴在左栏下方，避免和顶部小节条重叠。
- **验收**：`#glossary` 在 1440/760/390 下 active view 唯一、无 console error、无横向溢出；`file://` 可用；搜索「PFC」「KV/token」「昇腾」分别命中不同章节；build 的 `check_glossary` 在术语与源文件脱节时失败。

## 3.64 猜猜看 / 我问你答：把提问变成可选（v3.3）

- **改名**：章节三段式从「请回答 → 探索阅读 → 反思与总结」改为「猜猜看 → 探索阅读 → 我问你答」，顶栏前测入口、学习路线图、步骤内的 thinkbox、导出 Markdown 的标题同步；内部路由/字段仍用 `think` / `reflect`，旧链接兼容不变。
- **取消硬门槛**：`完成本章` 不再校验归因、反思条数、我的总结、章节测验，始终可点；写下的反思/总结/归因/测验照旧存 `localStorage` 并可选导出。左栏把未填项标成「可选」而不是「待归因 / 待总结」，减少「必须交作业」的压迫感。
- **猜猜看更轻**：提示从「答完再往下」改为「猜错也没关系，探索阶段会用代码和数字替你验证」；CTA 始终可点，未答完只是文案变成「先跳过，进入探索阅读」。
- **我问你答更轻**：标题改成「把这一章讲给未来的自己听」，说明「写不写、写几条都行」；顶部直接给「不想写，直接完成本章 →」，归因、总结、章节测验标题都带「（可选）」，页面底部明确「完成不要求填写任何内容」。
- **保留启发式**：问题、参考、归因卡、章节测验仍然在，只是从「关卡」变成「加餐」；主旨是启发思考、降低门槛、让阅读可以沉浸地往下走。
- **验收**：清空 `localStorage` 打开 `#cuda/reflect`，不填任何内容也能点「完成本章」并写入 `summary`；左栏显示「猜猜看 可选 / 探索阅读 n/N / 我问你答 ✓」；`#cuda/think` 未作答时 CTA 可点。

## 3.65 猜猜看线索 / 前后对照 / 开放思考（v3.4）

- **阶段图标**：左栏阶段按钮统一为 🤔 猜猜看 / 🔍 探索阅读 / 💬 我问你答，猜猜看未答完时显示「可选」或「n / 3」，不再只有「待办」。
- **正文线索**：每道猜猜看题在 `lesson.think[i].step` 里声明它对应第几个探索小节；渲染时在对应 `h2` 下插入「💡 对应猜猜看 QN」链接，点回猜猜看阶段。KV/Prefix/Paged 走连续长页，文档章节走 `injectDocSectionNav`，两条渲染路径都覆盖。
- **前后对照**：我问你答开头回看 3 道猜猜看题，显示你当时的选择与对错；正确答案和解释放在 `<details>` 里默认折叠，形成「学之前以为是 A，学完后知道是 B」的对照。
- **分区收口**：前后对照 → ⚠️ 易错红线（原 2–4 个反思问题，参考折叠）→ 🧩 归因（可选）→ 📝 一句话总结（可选）→ ⚡ 快问快答（章节测验，提交后计分）→ 🧠 开放思考（每章 `lesson.open`，无标准答案，写 `openText`）→ 📚 参考总结（整块折叠）。
- **答案默认隐藏**：前后对照答案、易错红线参考、参考总结都不是一进页面就能扫到；章节测验仍是提交后显示对错。写下的内容只在本机，完成本章不校验任何一项。
- **完整地图默认折叠**：猜猜看页的学习路线图保留「KV 核心路径」，5 阶段 / 22 章的「完整地图 · 进阶选修」收进 `<details>`，默认不展开，避免首屏被地图占满。
- **章节导航头部**：左栏顶部显示「当前章节名 / 章节导航 / 当前 / 总数」，折叠到 36px 时只留箭头；章节名过长省略并用 `title` 保留全文。
- **探索 → 复盘导航**：探索阅读顶部 sticky 进度条右侧、以及全部小节末尾的卡片，都提供「💬 我问你答 →」链接（`#<chapter>/reflect`）；前者随时可见，后者避免滚到底后没有出口。
- **题库精修**：把 18 道偏定义/背诵的题改成场景或估算题（如「block table 存什么」→「block table [5,1,3] 读下标 9 去哪个块/slot」、「O(N²) 代价」→「4K→32K 分数矩阵涨几倍」），选项顺序保持分散。
- **导出**：Markdown 增加「开放思考」；原有参考总结、我的总结、反思/归因、测验与整章内容不变。

## 3.66 代码 / Markdown 阅读框：探索阅读里看全文（v3.5）

- **入口**：探索阅读里所有「代码文件」都可点开阅读框：KV 三章小节代码头（`.kv-sec-code .pane-head` 的文件名）、文档章节「仿真代码」头（`.train-code-head` 的文件名，train 章有 `train_tiny.py` / `train_sim.py` 两个）、以及 KV 小节页尾「代码：…」链接；页尾「讲解：…」打开整份 Markdown 文档。Ctrl/⌘ 点击链接仍在新窗口打开原始源码 / `.md`。
- **代码模式**：`assets/codereader.js` 用 `LK.codeview` 渲染整份文件，保留源码行号；KV 章节按当前 step 的 `codeRanges` 高亮并自动滚到本节起点，可切换「只看本节 / 显示全文」。文档章节的仿真代码原本整份内嵌，阅读框提供更宽的阅读区域与语言高亮。
- **Markdown 模式**：`build.py` 用同一套 `parse_sections` / `render_md` 生成 `docHTML`（含 H1–H4、标题 id 与正文）与 `docSections`（阅读框下拉目录），打开时按 `step.anchor` 滚到当前小节并加「当前小节」徽标；框内 `#anchor` 目录链接在框内跳转，不会改页面路由。文档章节的滑杆/下拉整块重渲染后，`MutationObserver` 会把代码文件名按钮补回（`data-code-reader` 防重复），离开章节时在 `stopDocChapter` 中断开。
- **交互**：`role="dialog"` + `aria-modal`，打开后焦点进入对话框，背景 `#main/.topbar/.timeline` 加 `inert` + `aria-hidden`；Esc、✕、点击遮罩关闭；Tab / Shift+Tab 在框内循环；关闭后焦点回到触发按钮。背景滚动锁定（`body.code-reader-open`），切章节/阶段/路由时自动关闭。
- **主题与尺寸**：暗色深底浅字、亮色浅底深色语法高亮；桌面 `min(1080px, 100%)` × `min(88vh, 960px)`，≤760px 接近全屏、头部操作换行，代码横向滚动；Markdown 正文 38px 内边距、≤760px 收窄到 18px。
- **单一事实来源不变**：代码读 `data.js` 里已有的 `lines` / `simCode`，Markdown 读 build 期由 `*_READING.md` 生成的 `docHTML` / `docSections`，不复制文档、不新增构建产物。

## 3.67 LLM 评测：benchmark、pass@k 与 harness（v3.6）

- **定位**：新增文档型三段式章节 `eval`，放在「LLM 优化」之后（同一导航组内），把「跑得多快」和「写得对不对」分开；学习路线当时变为 5 阶段 / 15 章（历史；后续加入 LMCache / Mooncake / HiCache / KV 系统评估 及三个独立引擎章节后为 22 章，见 §3.68–§3.69），最后 eval 进入学习反馈。
- **内容（11 节）**：性能 vs 能力 → 评测地图（函数级 / 库级 / 类级 / 仓库级 / 时间戳 / 编辑 / Agent / 通用 / 私有）→ BigCodeBench → SWE-bench → ClassEval → pass@k / resolved / Wilson 置信区间 → harness 与命令 → Qwen3-Coder-30B-A3B 分层方案 → 评测成本 → `eval_sim.py` 仿真 → 自查。
- **三个重点 benchmark**：BigCodeBench（1,140 题 / 139 库 / 5.6 测试 / Hard 148）、SWE-bench（2,294 / 12 repo；Verified 500、Lite 300、Multilingual 300、Pro 1,865；resolved 口径；scaffold/轮数）、ClassEval（100 类 / 410 方法 / 33.1 测试；holistic/incremental/compositional）。
- **统计与反污染**：pass@k 无偏估计 `1−C(n−c,k)/C(n,k)`（n≥k）；100 / 300 / 500 / 1,140 / 2,294 题的 95% Wilson 半宽分别为 9.6 / 5.6 / 4.4 / 2.9 / 2.0pp；LiveCodeBench / SWE-bench Live / 私有题用于降低背题效应。
- **Qwen3-Coder 自报与边界**：官方图（标题 Qwen3-Coder-Flash）Verified 51.6（OpenHands 100/500 turns）、Live 20.7、Multilingual 34.7、Aider Polyglot 33.3、Terminal-Bench 31.3、BFCL-v3 62.2、τ-bench 68.7/48.0；BigCodeBench / ClassEval 未列，需自测；厂商自报不可跨 scaffold 横比。
- **仿真**：`example/eval_sim.py` 纯标准库，输出 pass@k 表、Wilson 半宽、Verified vs Live 案例、评测 token/小时成本；build 期注入 `simOutput`，`check_sim_units` 校验 GB 单位，`check_question_numbers` 校验 100 题 ±9.6pp 的断言。
- **交互**：`assets/eval.js` 渲染全部 section；`metrics` 内置 pass@k / Wilson 实验台（n / c / k 三个滑杆，pass@1、pass@k、95% CI 半宽实时更新），其余为表格与卡片；代码阅读框复用 `.train-code-head`。
- **三段式**：`lesson.think` 3 题（pass@1 vs pass@10、Verified vs Live、100 题的置信区间）、`reflect` 3 题、`attribution` 3 卡（model / engine）、`summary` 概要 + 详细、`quiz` 3 题、`open` 1 题；quiz section 互不相同且不与 think 重复。
- **导航与计数**：`DOC_CHAPTERS` / `DOC_SECTIONS` / `DOC_MODULES` / `DOC_RENDERERS` 加 `eval`；顶栏「LLM 优化」下拉加「LLM 评测」；`LEARNING_ORDER` 在 `opt` 后加 `eval`；`learning_views` 15 → 16；总步数 144 → 155；glossary 14 → 15 章；smoke 路由 22 → 24（`#eval`、`#eval/9`）。（以上为 v3.6 当时的计数；加入 LMCache / Mooncake / HiCache / KV 系统评估 及三个独立引擎章节后为 23 视图 / 211 步 / 名词表 22 章 308 词 / 68 路由 / 主线 19 份仿真，见 §3.68–§3.69。）
- **验收**：`build.py`、`node --check`、smoke 的 `#eval` / `#eval/9`、`#eval/think|explore|reflect`、`#eval/2`；1440 下无 console error / 横向溢出，760 下表格横滚、卡片单列；`file://` 可开。

## 3.68 LMCache / Mooncake（认识 KVCache 第 4、5 章）

**为什么放进「认识 KVCache」**：前三章（单请求 / Prefix / Paged）都在引擎和显存内部回答「KV 怎么省、怎么共享、怎么分页」；LMCache 与 Mooncake 把同一个问题往外推一层——KV 离开单卡 / 单实例之后，怎么分层存储、跨实例复用、在 prefill / decode 之间搬运、被调度和淘汰。它们仍在回答「KV cache 是什么、怎么被使用」，所以接在 Paged 之后归入「认识 KVCache」；但两章是文档型章节、位于核心路径之外，计入「进阶 15 章」（路线图仍标「核心 5 站 · 约 3 小时」）。两章之后的第 6 章（§3.69）回答「值不值得」：host memory、PCIe 5/6 与 200G/400G 网络如何改变 TTFT 与 tokens/s，回本带宽/TCO（`breakeven`）何时不再有成本收益。

- **LMCache（`#lmcache`，9 节）= KV cache 管理层**：不是推理引擎，夹在引擎和存储之间，负责把 KV「拿出来、存下去、找回来、送回去」。探索 9 节：KV 为什么需要外置缓存 → 定位与 2026 v0.5.x 的 MP 架构：worker（vLLM 用 LMCacheMPConnector；SGLang 当前通过 LMCacheUnifiedRadixCache + 独立 MP server 接入）→ RequestServer（默认 gRPC；2026-04 旧架构图/旧称 MessageQueueServer + ZMQ 是旧示例/可选路径）→ MPCacheServer → StorageManager → L1Manager + Store / Prefetch / Eviction 控制器 + L2 adapters → 与 vLLM prefix cache 的区别（GPU 内缓存 vs 引擎外存储层，KV 来源顺序 GPU → LMCache → 重算）→ L1 主机内存 / L2 本地盘与远端（L1 默认是 pinned 主机 DRAM，也可用 `--gds-l1-path` 换成 NVMe slab；CPU L1 的 STORE/RETRIEVE 搬回 GPU 走 CUDA IPC，经 PCIe/NVLink：32K 的 3.22 GB 约 128.8 ms @PCIe 4.0 x16 25 GB/s，不能按 DRAM 通道 400 GB/s 算成 8.1 ms）→ KV 传输与 PD 分离（2026 文档区分「本请求交接走 NIXL」与「跨请求复用走 LMCache」）→ CacheGen（论文 / 旧 in-process；2026-12 MP 文档标 coming soon）与 CacheBlend（非前缀复用 + 选择性重算；MP 用 `--engine-type blend` / `blend_legacy`）→ 回本账 → 仿真代码 → 自查与来源。论文期（in-process，arXiv:2510.09665）的 15× 等数字只代表那一代架构和特定 workload；vLLM 的 LMCacheConnectorV1 / CacheEngine 属于 in-process 历史，SGLang 的 LMCacheUnifiedRadixCache 是当前 MP 集成组件、不是历史术语。来源在 `check.refs`。
- **Mooncake（`#mooncake`，9 节）= KVCache-centric 的传输 / 存储 / 基础设施**：从 Kimi 长输入、短输出、共享前缀的负载出发（trace 统计 8,590/182 tokens），把 KV 当成可存储、可搬运、可调度的资源。探索 9 节：为什么把 KVCache 当一等公民 → **FAST'25 论文 → 2026 基础设施**（论文里 Conductor 是全局调度器，管 P/D 实例选择、KV 复制/换出与 early rejection；2026 年调度留在 vLLM/SGLang 和 cache-aware router，Conductor 只做 KV 前缀索引器；论文结果分两个口径——FAST'25 camera-ready 的生产口径 115%/107% more requests、59%–498% effective request capacity，与 arXiv 2407.00079 v5 的 trace 重放 / 模拟口径 75% more requests、长上下文模拟最高 525%，正文分栏标注、有明确限定）→ Store（Master 控制面 + 客户端直传、DRAM/SSD 多级、副本/淘汰/pin/lease）→ Transfer Engine（Segment/BatchTransfer、多 NIC 聚合、拓扑感知；87 GB/s @4×200 Gbps、190 GB/s @8×400 Gbps 为官方 README 口径）→ 调度（PD 配比、cache-aware 路由、early rejection 的预测）→ 命中率与 KV 字节的账 → 仿真代码 → 自查与来源。
- **交互与 sim**：两章沿用文档型章节机制（§3.11），探索是 9 节教程 + 左侧导航滚动高亮；没有代码 pane / 独立可视化 pane，交互放在 `calc` 小节，仿真源码与真实 stdout 放在 `codeSection` 小节；`#lmcache/7`、`#mooncake/7`（calc）与 `#lmcache/8`、`#mooncake/8`（codeSection）可深链。LMCache `calc` 是「KV 复用回本计算器」：prompt tokens / 命中率 / prefill 速度 / 加载路径带宽 → KV 字节、重算 vs 传输、TTFT 节省、回本带宽与是否划算（回本带宽 = KV/token × prefill tok/s，与 prompt 长度、命中率无关；加载路径带宽按 L1→GPU PCIe、L2 NVMe/RDMA 计，不按主机 DRAM 通道）。Mooncake `calc` 是「P/D 配比 × 命中率」：prompt/output tokens、命中率、P/D 卡数、单卡速率、KV 大小与链路带宽 → prefill GPU 秒、缓存加载、P→D 传输、串行 TTFT、吞吐上限、P:D 平衡比与瓶颈；默认值与 `mooncake_sim.py` 一致。两者改动即算，不自动播放。`example/lmcache_sim.py` / `example/mooncake_sim.py` 由 `build.py` 运行，真实 stdout 注入 `simOutput`，正文数字与 sim 对齐（96 KiB/token、32K = 3.22 GB、L1→GPU 按 CUDA IPC/PCIe 计约 128.8 ms、回本带宽 ≈ 5.9 GB/s；8,590/182 tokens、prompt KV ≈ 0.844 GB、10P+10D 交叉点 ≈ 92.9%）；纯标准库、确定性、带断言，容量用十进制 GB/MB/TB 与 KiB，不出现 GiB。
- **来源与「量级」口径**：两章的 `check.refs` 是来源清单。LMCache 以 2026-12 的 README / v0.5.8 / MP 文档（architecture / request_transport / integration / cachegen）为现状依据，论文（arXiv:2510.09665）与 CacheGen / CacheBlend 的结论按各自论文摘要引用；Mooncake 以 FAST'25 camera-ready、arXiv 2407.00079 v5（2026-10-08）、2026-12 GitHub README 与官方设计文档（architecture / store，含 Conductor 专页）为依据，refs 逐条给出出处与口径（FAST'25 / arXiv v5 / 2026 README / 设计文档）。正文和 sim 中的带宽、命中率、TTFT、GPU 秒都是公开资料 + 公式的**量级**示例，不是生产 benchmark；单卡 prefill 8,000 tok/s、decode 2,400 tok/s 等是教学假设，论文的 Kimi trace 数字（8,590/182）按锚点模型 96 KiB/token 换算后只作容量直觉；来源核对时间 2026-12-19（两章 `check` 均标注），部署前应以官方文档 / release notes 为准。
- **三段式与开放思考**：两章都按「猜猜看 3 题 → 探索阅读 9 节 → 我问你答」组织；`think` 3 题都带 `step` 映射（LMCache [3,2,2]、Mooncake [5,3,5]），正文对应 `h2` 下出现「💡 对应猜猜看 QN」；`open` 开放思考各 1 题，易错红线 4 条、归因 3 张、快问快答 3 题、参考总结默认折叠；**全部可选、完成本章不校验**。

**HiCache 与 Mooncake Store**　引擎第 4 节引出 SGLang，第 6 节并列三款引擎，第 8 节讲连续批处理。主线在 Mooncake 后接 `#hicache/think`。先猜实例切换时能否复用，再沿 HiRadixTree 区分本地与共享页。第 3 节讲解 Store 与 P/D 交接的职责，第 5 节对照「等待 L3」与「只用本地命中」，并在第 6 节设计跨实例验证。

`example/hicache_sim.py` 的六种分布 × 四档带宽生成 24 行。各层 token 数只计新增的连续匹配部分，L3 经主存恢复时也占用主机到设备带宽。串行耗时忽略排队与重叠，采用与 KV 系统评估一致的 96 KiB/token 和 8,000 tok/s。页面用 `validation.hicache` 注入的数据更新分布条和对照表。此实验不实际启动服务。

## 3.69 KV 系统评估（认识 KVCache 第 7 章）

第 4 至 6 章讲 LMCache、Mooncake 和 HiCache 的工作方式，第 7 章回答「值不值得、怎么量」。评估不是再加一个系统，而是把 host memory 拆成容量（→命中率→省 prefill）、加载路径（PCIe/NVLink）与网络（NIC/TE）三层，再和 decode 一起看 TTFT 与 tokens/s；网络设计 200G vs 400G、PCIe 5/6 值不值得、什么时候启用 LMCache/Mooncake 反而没有成本收益（回本带宽、命中率、decode 瓶颈与 TCO，即 `breakeven`）都在这一章收束。它接在 Mooncake 之后、推理网络之前，仍属「认识 KVCache」；是文档型章节，计入「进阶 15 章」。

- **11 节（`#kveval`）**：先定问题（host memory 改哪几个量、网络在哪一层）→ 口径（TTFT、TPOT/TBT、tokens/s、命中率要一起报）→ 负载与 trace（先固定工作集）→ 容量（host memory → KV token → 命中率 → 省 prefill）→ **带宽与路径**（DRAM、PCIe 4/5/6、200G/400G 网络；回本带宽与网络预算 B_need）→ **tokens/s**（prefill / decode / host→GPU 加载 / P→D 网络四个上限、瓶颈迁移）→ **什么时候不值得**（`breakeven`：回本带宽、命中率、decode 瓶颈、容量边际递减与 TCO）→ **怎么测 + 两系统侧重点**（A/B、工具、报告模板；原 `systems` 并入此节）→ `calc` 互动 → `codeSection` 仿真 → `check` 自查与来源（refs 10 条：LMCache benchmark 文档与 README、vLLM bench serve / Benchmarking、SGLang Benchmark、Mooncake FAST'25 traces / 性能 / README、ml-engineering PCIe 参考；2026-12-19 核对）。
- **模型（量级 / 教学模型，非 benchmark）**：锚点 96 KiB/token、prompt 8,590 / output 182 tokens、8 GPU、prefill 8,000 / decode 2,400 tok/s/GPU、PCIe 4.0 x16 25 GB/s/GPU、Mooncake TE 4×200GbE 87 GB/s（默认）；host DRAM 400 GB/s 只作容量侧注记。合成 trace：500 prompts、Zipf s=0.8、20,000 请求（2,000 预热）、LRU、seed 42；工作集 422.2 GB；`hitCurve` H=0/32/64/128/200/300/400/500 GB → hit 0/29.3/43.6/60.5/73.4/87.3/98.0/99.6%。LMCache 是「同置 8 卡」archetype（prefill/decode 共享 GPU，按时间相加；不用网络），Mooncake 是「8 卡自动 P:D（P=1..7，取 req/s 最大）」archetype；Mooncake 的自动 P:D 是模型上界（真实调度器通常部署期固定 P:D 或粗粒度切换，不能按命中率瞬时重配）；两者只是典型接入，不是「谁更快」的定论。
- **关键结果（模型，非实测）**：H=0→200→400 GB 时，LMCache 同置（共享 GPU）TTFT 1073.8→310.0→55.0 ms、输出 tokens/s 1267→4033→14890（H=500 时 18130，H≥400 由 decode 侧主导）；Mooncake（自动 P:D 上界）TTFT 1083.5→319.7→64.7 ms、tokens/s 1186→3829→12000、P:D 7:1→6:2→3:5；H=500 时 TTFT 38.1/47.8 ms，Mooncake tokens/s 仍 12000（decode-bound），LMCache 同置仍因少量 miss prefill 升到 18130。敏感性：prefill 8K/30K/60K 在 H=200（LMCache 22.16→52.67→70.26 req/s；Mooncake 21.04→52.59→65.93，P:D 6:2→4:4→3:5）；PCIe 4/5/6 在 H=400（LMCache TTFT 55.0→38.5→30.2 ms、tokens/s 仍 14890；Mooncake TTFT 64.7→48.2→39.9 ms、req/s 65.93→79.12→79.12）；TE 25/50/87/190 在 H=400（Mooncake req/s 29.61/59.21/65.93/65.93、TTFT 88.8/71.9/64.7/59.5 ms；25 GB/s 时是 pd-transfer 瓶颈；1×200G 25、1×400G 50、4×200G 87、8×400G 190；4×200G 87/100=87%、8×400G 190/400=48%）。固定 4P+4D vs 自动 P:D（自动为模型上界）：H=200 14.03 vs 21.04 req/s，H=400 52.75 vs 65.93 req/s。回本带宽 0.79/2.95/5.90 GB/s（8K/30K/60K；LMCache 章的 5.87 GB/s 是 59.7K 下同一公式的取整差异）；B_need：8K@50QPS 40.3 GB/s→1×400G，32K@50QPS 161.1 GB/s→8×400G，32K@100QPS 322.1 GB/s 超出 8×400G 实测。慢速远端 1 GB/s 在 30K/60K prefill 下低于回本线；H=400→500 只多 1.6pp 命中率却多 100 GB DRAM——这些是「什么时候不值得」的模型依据。
- **互动（`calc`）**：H 0–500 GB（默认 200，step 4；预设 0/200/400 GB）、PCIe 4/5/6 x16（25/50/100 GB/s，默认 25）、prefill 8,000/30,000/60,000 tok/s/GPU（默认 8,000）、Mooncake TE 25/50/87/190 GB/s（默认 87）。输出 LMCache 同置 8 卡与 Mooncake 8 卡自动 P:D 的 TTFT 及分解、req/s、输出 tokens/s、瓶颈、P:D，以及 H 扫表与当前行高亮；改动即算、不自动播放；`hitCurve` 从 sim 内联；非采样容量按可放 prompt 数（cap）在 hitCurve 点间线性插值，cap≥工作集（500）时取全命中端点 99.58%（不按 GB 线性外推），公式与 `kveval_sim.py` 一致。
- **边界与真实测量**：合成 trace + 8 GPU 固定假设的教学模型——TTFT 串行、未计排队/查表/重叠/CacheBlend 重算/淘汰/副本/路由；tokens/s 是无排队上限；LMCache 同置按共享 GPU 时间相加（保守），Mooncake 的 prefill/host-load 取独立上限偏乐观；自动 P:D 是模型上界（真实调度器通常部署期固定 P:D 或粗粒度切换，固定 4P+4D 更接近固定部署；两者差距是重配收益上界）；`method` 内的两系统评估侧重只描述 LMCache/Mooncake 两种典型接入，不是产品结论；组合（LMCache 用 Mooncake Store 作 L2）时不能重复计 host memory/PCIe/网络。真实评估按 `method` 节：固定栈/trace、baseline（引擎自带 prefix cache）、一次只改一个变量、A/B、报告 P50/P95/P99、SLO goodput 与成本；工具与 flag 以官方文档为准（vLLM `vllm bench serve`、SGLang `sglang.benchmark.server_traffic`、LMCache `lmcache server` + `lmcache bench engine`、Mooncake connector + Store/TE 指标）。来源与核对时间（2026-12-19）在 `check.refs` / `refsNote`；`kveval_sim.py` 的 stdout 由 build 注入，容量用十进制 GB/MB 与 KiB，不出现 GiB。
- **三段式与开放思考**：`kveval` 按「猜猜看 3 题 → 探索阅读 11 节 → 我问你答」组织；`think` 3 题带 `step` 映射（[5,4,4]），正文对应 `h2` 下出现「💡 对应猜猜看 QN」；易错红线 4 条、归因 3 张、快问快答 3 题、`open` 开放思考 1 题、参考总结默认折叠；**全部可选、完成本章不校验**。`model` / `hitCurve` 与 `calc` / sim 三处一致；`#kveval/9`（calc）、`#kveval/5`（带宽）等深链可用。

## 3.6 LLM 结构（v2.1）

**v2.6 补充**：解剖页增加「LLM = 参数 + 结构 + LLM 包 + 运行时状态」四层：
- 「LLM 包里除了权重还有什么」：config / safetensors+index / tokenizer / chat template / generation_config / modeling 代码 / 量化 metadata，标明是否参数与归属；
- 「运行时状态」：常驻（权重、block pool、workspace、CUDA Graph）/ 每请求（block table、KV blocks、seq 状态）/ 每步（hidden、QKV、logits）/ 请求结束后（prefix cache 空闲块）；上下文与并发滑杆实时联动 KV、prefill 激活、常驻杂项与合计；附生命周期表和「LLM 定义 / GPU 提供 / 引擎管理」分工。

**v2.7 / v3 补充**：LLM 结构改为三段式章节（`#anatomy/think|explore|reflect`），探索阶段 10 节：组成、LLM 包、层与维度、token 流水线、GPU 加载、kernel 表、GPU 函数地图、运行时状态、`structure_sim.py` 仿真、自查；左栏使用章节轨道。显存计算器仍是工具，左侧小节导航（`assets/sectionnav.js`）从 `h2.sec-title` 收集 5 个 section，滚动高亮、点击跳转、页面重渲染后重建，折叠到 36px（`whykvc.sectionnav`），窄屏默认收起成顶部条。上下文滑杆改对数刻度（2^11 = 2,048 → 2^21 = 2,097,152 tok，即 2M），附 2K / 8K / 32K / 128K / 262,144（锚点 LLM 原生上限）/ 512K / 1M / 2M 快捷值，并在滑杆下标注「超出原生上限是模拟超长上下文」；prefill 计算量按 TF / PF / EF 进位（1000 进位），prefill 时间下限按秒 / 分 / 小时展示；第 3 节并排比较一次性加载与多轮续聊的单请求首字等待和体感。调节本轮新增量（默认 512 tok）和历史前缀命中比例（默认 100%），点「再加一轮」观察上下文逐步增长。首字等待按 ≤1 s 即时、≤3 s 可用、≤5 s 偏慢、>5 s 卡分档。两种场景共用完整 KV 和单请求 decode 上限（≥50 很跟手、≥30 舒服、≥20 流畅、≥10 偏慢、<10 卡，单位 tok/s）。优化建议包含命中 KV 从 host 搬回的额外时间、一次性加载时 TTFT ≤3 s / ≤1 s 的最大 n、线性扩卡（4 / 16 卡与达标卡数）、KV 量化到 q8_0/q4_0 的 decode 与并发、host offload 只扩容量。权重 / KV 精度默认取 `anatomy.json` 里每个 preset 的 `recommend`（Qwen3-Coder-30B-A3B → FP8、Qwen2.5-Coder-32B 与 TinyModel → BF16、KV → fp16/bf16 的 2 B 口径），首次渲染和切换 LLM 时自动套用，仍可手动切换；学习设定里的 Q4 是本地部署口径，不受影响。新增第 4 节「显存不够时：host memory 当 KV 的二级层」+ 输入栏 Host memory 滑杆（0–512 GB，默认 128，0 关闭）：按当前 ctx / KV 精度 / GPU 实时算每请求 KV、GPU KV 预算、全放 GPU 与加 host 后能驻留的并发数、host→GPU 搬回 1 个请求的耗时（TTFT，用 `gpu.pcie`）、对比同上下文重新 prefill 的倍率（省 N×）、以及每步都从 host 读 KV 的 decode 上限（对比 HBM）；并发请求（batch）滑杆与 Host memory 滑杆下方都实时提示「GPU KV 预算够 gpuSeqs 个，其余需 offload 到 host ≈ 多少 GB（未开启 / 已预留 X GB 够 / 还差多少）」，第 4 节新增「当前并发 N 个需 offload 到 host」卡片（超预算部分 = total − usable，够不够用 `stat-value` 的 ok/bad 着色）；「这条配置能跑吗」标签带 `host offload 开（X GB）/ 关`，结果分「宽裕 / 紧张（无需 offload）」「能跑（KV 放 host，需 offload X GB）」「放不下（host offload 未开启，需 offload X GB → Host memory 调到 ≥ X GB）」「放不下（host 不够，还差 Y GB）」「放不下（权重超预算，host 只搬 KV 帮不上）」，不再笼统显示「放不下」；说明里的 vLLM 开关是 `--kv-offloading-size <GiB>` + `--kv-offloading-backend native`（默认只 offload prompt 块、`store_trigger=on_preemption` 可整体换出），并声明它只扩驻留容量、不扩活跃 decode 带宽。PagedAttention 章的 `PAGED_ATTENTION_READING.md`「和 vLLM 的对应关系」「这份示例刻意没有处理的生产问题」同步带同样的数字与开关。GPU 函数地图按矩阵计算、归一化/激活、采样、CUDA 运行时、引擎侧分 5 组共 27 条函数；附一次 decode 的 14 步调用链与「常见误区」口径。

**显存计算器的场景口径**　设本轮开始生成前总长为 N，新增量为 A，历史为 N − A。历史中可直接复用的连续前缀 H = floor((N − A) × 命中比例)，本轮需处理 U = N − H 个 token。每次「再加一轮」把当前上下文计入历史，再追加 A 个 token，不另行模拟回复长度。此处不做块对齐或跨请求去重。

沿用全量 prefill 的矩形注意力估算，计算量为 `2 × 激活参数 × U + 4 × 层数 × 查询头数 × 头维度 × U × N`。一次性加载取 H = 0。首字等待只估算本轮 GPU 计算，假设命中 KV 已驻留，忽略排队、调度和网络。若命中 KV 在 host，另示串行搬回开销。显存和 decode 始终按完整 N 计算，单请求无法驻留时提示理论值的适用条件。

通用预设的分享链接和实验记录保留 `turn`、`hit`。上下文按 64 tok 校验以支持逐轮累积。旧链接和旧备份缺省为每轮新增 512 tok、历史命中 100%。DeepSeek 多机预设沿用独立的显存与通信模型。

用户需要先有「LLM 长什么样」的直觉，否则 KV cache 只是名词。LLM 结构现为三段式章节，探索阶段仍按「先猜 → 证据」组织：

| 小节 | 先问什么 | 给什么证据 |
| --- | --- | --- |
| 组成 | 一个 LM 由哪几块组成？ | embedding → N 层 → norm → lm_head 的 stack，配参数拆分表 |
| 层与维度 | 48 层的第 1 层和第 48 层输出一样宽吗？ | 层网格 + 单层形状 + 可调「层数 / KV 头数」的参数量/KV 计算器 |
| 参数 → token | 参数在生成一步里怎么被用到？ | 8 步流水线：embed → QKV → RoPE → KV 写入 → attention → o_proj → MoE → head，标形状/kernel/谁负责 |
| GPU 加载 | 权重从磁盘到显存经过哪几站？ | 磁盘 → RAM → H2D → 显存四张卡，带体积和 25 GB/s 估算 |
| kernel 表 | 生成本步调用了哪些 GPU 函数？ | 11 行表：阶段 / 操作 / cuBLAS / FlashAttention / reduction，prefill 与 decode 分开 |
| GPU 函数地图 | 同一行 torch 调用落到哪个 kernel？ | 4 层栈 + 5 组 27 条（矩阵 / 归一化 / 采样 / CUDA 运行时 / 引擎）+ 14 步 decode 调用链 + 口径 |
| 自问 | 层数、参数、维度、KV 的关系 | 三张折叠卡，回到「LLM / GPU / 引擎」 |

预设覆盖 TinyModel、Qwen2.5-Coder-32B、Qwen3-Coder-30B-A3B（去掉 7B：太小的模型不再列入，1 个用来学习 + 2 个能处理复杂开发任务）；参数量用公式在构建期算好并断言（30B → 30.53B total / 3.35B active / 96 KiB per token）。

## 3.7 LLM 训练（三段式章节）

LLM 训练是三段式章节（`#train`）：猜猜看 3 题 → 探索 6 节（含 `example/train_sim.py` 仿真代码）→ 我问你答：4 题 + 3 张归因卡 + 参考/我的总结 + 章节测验；探索阶段没有代码 pane（训练脚本本身就是内容的一部分），左栏列出 6 个教程小节并随滚动高亮。LLM 结构是三段式章节，显存计算器是顶栏「工具」入口。主线是「一次 step 的四笔钱」：

- **step**：forward → loss → backward → optimizer；forward 留激活，backward 产梯度，optimizer 维护 m/v + master。
- **显存账本**：权重 `N × bytes`、梯度 `N × bytes`、AdamW 状态 `N × (8 + master)`、激活 `layers × batch × seq × hidden × 12 × bytes`；经验值 AdamW+BF16 约 16 B/参数。
- **交互计算器**：LLM / 精度 / 优化器 / ZeRO 0–3 / DP×TP×PP / 序列 / micro-batch / 激活重算 / offload → 每卡峰值、是否放得下、最大 micro-batch；公式在结果下方可手算核对。
- **并行**：DP 不省显存；ZeRO-1/2/3 逐级切优化器/梯度/参数（FSDP≈ZeRO-3）；TP 切单层矩阵、限 NVLink；PP 切层、有空泡；激活重算用 30% 计算换显存；offload 走 PCIe。
- **可运行脚本**：`example/train_tiny.py`（2 层 TinyGPT、合成循环序列、CPU 一分钟内），演示 forward/loss/backward/step、梯度累积和账本打印；`build.py` 只读源码，不执行。
- **仿真代码**：`example/train_sim.py` 纯标准库模拟每卡账本，打印 DP / ZeRO-1/2/3 / TP / PP / 激活重算下的峰值；页面内嵌源码与 build 期运行出的真实输出。


## 3.8 推理网络（三章三段式章节）

推理网络总览（`#net`）是三段式章节：左侧章节导航有猜猜看 / 探索阅读 / 我问你答；探索阶段保留 7 个教程小节（含 `example/net_sim.py` 仿真代码），没有代码 pane，点击小节滚动到对应 `h2`。7 个小节说明「网络在推理里到底做什么」：

- **为什么需要**：TP 每层 all-reduce、MoE all-to-all、PD 的 KV 迁移、prefix cache 块传输；区分「每层小集合通信」与「每请求 KV 迁移」。
- **NCCL**：collectives 语义/流量/步数，ring vs tree vs NVLS/SHARP，NVLink / IB / RoCE / Socket 传输对比。
- **ring 模拟器**：all-reduce / all-gather / reduce-scatter / all-to-all / send-recv，rank 数、消息大小、带宽、延迟可调；逐步显示每个 rank 发哪个 chunk，输出步数、每卡流量、网络总流量、ring 时间、bus bandwidth、tree 对照。
- **RoCE**：RDMA/GPUDirect、RoCEv2 GID、PFC/ECN/DCQCN、MTU、rail-optimized，NCCL 环境变量表、验证命令与常见坑。
- **PD 分离**：router → prefill → KV transfer → decode 的流程；KV 传输 = KV 大小/带宽 + 延迟；计算 TTFT、TPOT、生成总时长、链路请求容量；对比同机不迁移。
- **仿真代码**：`example/net_sim.py` 纯标准库打印 ring 的步数/每卡流量/时间、all-reduce 调度表与 PD 的 KV 传输/TTFT；页面内嵌源码与真实输出。
- **检查清单**：NCCL_DEBUG、all_reduce_perf、show_gids、ibv_devinfo、PD 三段计时。

### 3.8.1 NCCL 学习章节（三段式章节）

`#nccl` 把总览里的「NCCL」一节往下挖成独立学习章节（总览讲「网络在推理里做什么」，这里讲「NCCL 这个库到底怎么搬数据」）。三段式与 `net` 一致：猜猜看 3 题 → 探索 9 节 → 我问你答：4 题 + 3 张归因卡 + 参考/我的总结 + 章节测验。

探索 9 节：NCCL 定位（TP / EP / PP / PD 分别落到什么 collective）、六个 collective 的字节/步数/API、**ring all-reduce 逐步播放器**（N / S 可调，显示每步谁把哪个 chunk 发给谁、累计字节、busbw）、tree（上行 reduce + 下行 broadcast、O(log N) 步、带宽换延迟）、**α-β 模型与消息大小扫描**（ring/tree 曲线、crossover、busbw 定义）、拓扑（NVLink / PCIe / IB / RoCE 量级、`nvidia-smi topo -m`、rail-optimized）、测量与排查（nccl-tests、NCCL_DEBUG、协议、常见坑）、仿真代码、自查清单。数据在 `web/tools/nccl.json`，渲染器 `assets/nccl.js` + `assets/nccl.css`，仿真 `example/nccl_sim.py` 在 build 期运行并把 stdout 注入 `simOutput`。

### 3.8.2 CUDA 执行模型（三段式章节，挂在「认识 GPU」下拉）

`#cuda` 回答「GPU 上 kernel 到底怎么跑、为什么 decode 是 memory-bound」。三段式同 `net`：猜猜看 3 题 → 探索 9 节 → 我问你答：4 题 + 3 张归因卡 + 参考/我的总结 + 章节测验。

探索 9 节：推理是一串 kernel（decode vs prefill）、执行模型（grid / block / warp / SM、**occupancy 计算器**：block size / regs / shared → 常驻 block、active warps、occupancy、谁先卡住）、内存层级（register / shared / L2 / HBM 的容量-延迟-带宽阶梯、tiling、bank conflict）、**coalescing stride 选择器**（32 线程 × 4 B → sectors / 有效带宽）、**roofline 互动**（batch 滑杆、prefill vs decode 落在哪条线）、**CUDA Graph 对比**（kernel 数 → eager vs replay）、decode 字节账（权重 + KV、量化、paged gather）、仿真代码、自查清单。数据在 `web/tools/cuda.json`，渲染器 `assets/cuda.js` + `assets/cuda.css`，仿真 `example/cuda_sim.py` 在 build 期运行。

### 3.8.3 ECN + DCQCN 无损网络（三段式章节）

`#ecn` 是「推理网络」下拉的第 4 章，把总览里的一页 RoCE 配置展开成可落地的无损网络章节：猜猜看 3 题 → 探索 10 节 → 我问你答：4 题 + 3 张归因卡 + 参考/我的总结 + 章节测验。

探索 10 节：
- **为什么需要**：RoCEv2 丢包 → Go-Back-N 重传放大、TTFT/TPOT 抖动；无损 = 不丢包 + 低延迟 + 高吞吐。
- **分层链路**：ECN 两位（Not-ECT/ECT(0)/ECT(1)/CE）→ 交换机 WRED min/max/max_p 标记 → 接收端生成 CNP → 发送端 DCQCN 调速率；PFC 802.1Qbb pause 作为兜底。
- **交换机怎么组网/配置**：leaf-spine、rail-optimized、无阻塞/收敛比、MTU 一致、L3 RoCEv2、PFC 域边界、buffer/headroom 覆盖 pause 反应时间内的在途包、PFC watchdog；trust DSCP、DSCP→TC、每队列 PFC、每队列 ECN WRED、buffer 分配；vendor-neutral 步骤 + Spectrum/Cumulus 与 Arista EOS 示例（命令随版本/SKU 变）。
- **服务器侧配置**：ConnectX `cma_roce_mode -m 2`、`cma_roce_tos`/DSCP、`mlnx_qos --pfc`/ECN、GID index 3、MTU、IRQ 绑核、GPU Direct RDMA、`NCCL_IB_TC` 等；给「网卡/链路 → RoCEv2 → PFC → ECN/DCQCN → 验证」的步骤。
- **如何实现无损**：PFC 兜底防丢 + ECN/DCQCN 细粒度降速；ECN min/max 必须早于 PFC XOFF；只对 lossless 队列开；CNP 高优先级不丢；PFC storm/死锁/HOL 风险与 watchdog。
- **RDMA 业务优先级/PFC**：DSCP→TC→PFC priority 映射示例（RDMA lossless DSCP 26/TC3/PFC 3、CNP 高优先级、存储/管理 best-effort 分队列）；交换机 trust DSCP；PFC 只开必要队列；`NCCL_IB_TC=106` 的对齐。
- **ECN 优先级/阈值**：只标记 ECT/CE、每队列 WRED min/max/max_p、ECN 早于 PFC、标记率过高/过低的影响、CNP 队列与门限；示例参数。
- **排障**：`ethtool -S` 的 PFC/ECN 计数、`mlnx_qos -i`、`nv show qos`、`show interface counters`、`perftest`、PFC watchdog、常见坑。
- **仿真代码**：`example/ecn_sim.py` 由 build 期运行，页面内嵌源码与真实 stdout。
- **自查**：8 条清单 + 6 个折叠问答。

互动：ECN/WRED 阈值滑杆（标记概率曲线 + 队列/标记率/速率收敛）、PFC/ECN 组合场景选择（仅 PFC / ECN+DCQCN / 二者结合）、DSCP→TC→PFC/ECN 映射表（按业务类型看配置）、leaf-spine vs rail-optimized 组网示意。

### 3.9 认识 GPU（下拉：GPU + NPU 与国产算力 + CUDA 执行模型）

「认识 GPU」是独立于「推理网络」的一组章节（`#gpu` GPU + `#npu` NPU 与国产算力 + `#cuda` CUDA 执行模型，顶栏下拉）：把「CUDA / GPU / HCU / 昇腾」放到同一张认知地图上，回答四个问题——CPU 与 GPU 是什么关系、为什么 CPU 在 LLM 领域无法比拟 GPU、为什么 GPU 无法取代 CPU、GPU 的显存访问是否也有 L1/L2 cache。三段式：猜猜看 3 题 → 探索 10 节 → 我问你答：4 题 + 3 张归因卡 + 参考/我的总结 + 章节测验。

**NPU 与国产算力**（`#npu`）：把 GPU/NPU/ASIC 的执行模型差异、厂商地图（NVIDIA/AMD/昇腾/寒武纪/海光/壁仞/摩尔线程/沐曦/燧原/昆仑芯/天数）、软件栈（CUDA/ROCm/CANN/Neuware/DTK/MUSA…）和 LLM 选型放进一张地图；探索 8 节 + 厂商筛选 + roofline 仿真。

探索 10 节：
- **CPU/GPU/NPU 分工**：CPU 是 host、GPU/NPU 是 device；CPU 负责 OS/调度/IO/数据搬运，device 负责吞吐型并行；GPU 不是「更强的 CPU」。
- **延迟优化 vs 吞吐优化**：32 核 × 16 lane + 乱序/分支预测/128 MiB LLC vs 132 SM × 128 lane + SIMT + per-SM L1/shared + 50 MiB L2；对比表与「为什么不一样」。
- **LLM 为什么是 GPU 主场**：矩阵乘/attention 的可并行性、算术强度与数据复用；CPU 被 DDR 带宽（~80 GB/s）、向量宽度（512 lane）和功耗卡住；给 decode/prefill 的 CPU vs GPU 倍率（42× / 99×）与 roofline。
- **GPU 为什么取代不了 CPU**：OS/中断/IO/DMA、控制流与分支发散、单线程延迟、小任务 launch（3–8 µs）、Amdahl 上限；结论「CPU 是 host，GPU 是加速器」。
- **显存层级**：HBM / L2 / per-SM L1+shared / 寄存器 / 常量/纹理；和 CPU L1/L2/L3/DDR 的双列容量—延迟—带宽对照。
- **GPU 有没有 L1/L2**：直接回答「有」——L1 与 shared 共用同一块片上 SRAM（carveout 可配）、L2 芯片级共享（H100 ~50 / A100 ~40 / 4090 ~72 MiB）、128 B line、sector 32 B、无 CPU 式 LLC 与跨 socket 目录一致性；并用「连续 vs 跨步访问」互动展示 line/sector 利用率。
- **访存模式**：coalescing、latency hiding、memory-bound，和 CPU cache 优化的差异。
- **生态**：CUDA（NVIDIA 软件栈，不是芯片）、ROCm+HIP（AMD）、CANN+AscendCL（昇腾）、HCU=DTK+HIP（海光 DCU，HAMi 设备名）、OpenCL/oneAPI/Triton；vLLM/SGLang 的 backend 与 custom ops 对接路径。
- **仿真代码**：`example/gpu_sim.py` 由 build 期运行，页面内嵌源码与真实 stdout。
- **自查**：8 条清单 + 6 个折叠问答（含「GPU 有 L1/L2 cache 吗」）。

互动：CPU vs GPU 对比条（指标 × 档位 H100/A100/4090/昇腾 910B/HCU）、统一存储层级阶梯（点击看容量/延迟/带宽/是否 cache，一键高亮 GPU 的 L1/L2）、场景分工选择器（6 类任务 → CPU/GPU 主导）、coalescing/cache-line 路径（stride 1 vs 8）。

### 3.9.5 Transformer 与 LLM（认识 LLM 下拉）

`#transformer` 回答「LLM 从哪来、为什么是它胜出」：RNN/LSTM 的串行与长距离限制 → 自注意力 → Transformer 块与三种架构 → 2017 至今的时间线 → 缩放定律 → 为什么 LLM 成为通用入口（统一 token 接口、自监督数据、上下文学习、硬件友好、缩放经济学、生态飞轮）→ 边界（幻觉、O(n²)、成本、专用模型仍最优）。探索 9 节 + 序列长度滑杆（注意力 N² / KV 线性）+ `example/transformer_sim.py` 账本；三段式：猜猜看 → 探索阅读 → 我问你答。

### 3.9.6 推理引擎总览与独立章节（认识 LLM 第 4–7 章）

`#engine` 保留原有 11 节及测验进度。第 3–5 节分别给出三款引擎的应用场景和独立课程入口。第 6 节对照选型，第 8 节比较连续与静态批处理，第 10 节展示 `engine_sim.py`。

| 章节 | 第 4 节实验 | 适用边界 |
| --- | --- | --- |
| [vLLM](index.html#vllm/4) | 调整请求数与公共前缀，比较物理块数和节省的 KV | 请求错峰到达，完整块已经就绪 |
| [SGLang](index.html#sglang/4) | 调整路径分叉点和本地可用前缀，计算剩余 prefill | 只模拟本地整页命中，远端恢复另见 HiCache |
| [llama.cpp](index.html#llamacpp/4) | 调整总上下文与槽位数，估算每槽余量和 KV 总量 | 显式关闭统一 KV 缓冲区，按槽等分 |

每章六节，各自维护预测题、反思、测验和进度。`build_engine_lab` 运行对应的 `example/*_sim.py`，解析输出前两列为实验变量，后续列为观测值。共用的 `assets/engine.js` 按所选参数查表，页面和代码阅读框共用同一次运行结果。

## 3.10 LLM 优化（下拉）

「LLM 优化」是独立于前四组的一章（`#opt`，顶栏下拉：总览 / FlashAttention / LLM 量化 / 投机解码锚点）：把「算子优化 / FlashAttention / PagedAttention / LLM 量化 / 其他方向」放到同一张优化地图上。三段式：猜猜看 3 题 → 探索 11 节 → 我问你答：4 题 + 3 张归因卡 + 参考/我的总结 + 章节测验。

探索 11 节：
- **先找瓶颈**：算力/带宽/容量/延迟/吞吐/通信六约束；优化不是堆技巧。
- **优化地图**：算子/kernel、显存与缓存、数值精度、解码与调度、并行与通信、LLM 结构六类，各自攻击什么、代价是什么。
- **FlashAttention**：IO-aware tiling + online softmax，避免 N×N 物化、HBM 流量 O(N²)→O(N)；prefill 收益大、decode 收益小（FlashDecoding/split-K）；HBM 流量计算器。
- **PagedAttention**：作为显存管理优化（block table/gather/碎片/跨请求共享），是引擎层而不是单个 kernel，引用 KV 章。
- **LLM 量化**：PTQ/QAT、W4A16（GPTQ/AWQ/GGUF）、W8A8（SmoothQuant）、FP8 E4M3/E5M2 与 scaling 粒度、KV 量化、硬件/kernel 支持；量化计算器。
- **投机解码**：draft + verify、接受率 α、树验证、加速比公式与下界、multi-token prediction；加速比滑杆。
- **调度与系统**：continuous batching、chunked prefill、prefix cache、PD 分离、CUDA Graph、kernel fusion、TP/PP/EP、overlap/offload。
- **LLM 结构**：GQA/MQA、MLA、sliding window/attention sinks、MoE、linear/hybrid attention 的取舍。
- **选型**：workload → 瓶颈 → 2–3 个高杠杆技术；避免重复/冲突；先测量（ncu/nsys/benchmark）、A/B。
- **仿真代码**：`example/opt_sim.py` 由 build 期运行并内嵌真实 stdout。
- **自查**：8 条清单 + 6 个折叠问答。

互动：瓶颈→方向选择器、FlashAttention HBM 流量对比、量化计算器（LLM/权重 bits/KV bits → 显存与 decode 加速比）、投机解码加速比滑杆。

### 3.11 文档型章节（net / train / engine / vllm / sglang / llamacpp / nccl / cuda / ecn / gpu / npu / transformer / anatomy / opt / eval / lmcache / mooncake / hicache / kveval）

`net`/`train`/`engine`/`vllm`/`sglang`/`llamacpp`/`nccl`/`cuda`/`ecn`/`gpu`/`npu`/`transformer`/`anatomy`/`opt`/`eval`/`lmcache`/`mooncake`/`hicache`/`kveval` 不套代码章节的上下布局 DOM，而是 `.chapter.doc-chapter` 两栏：左侧章节导航（三阶段 + 教程小节），右侧 `.doc-main > .workshop` 整篇教程。

- 三阶段复用 `workshop.js` 的 `renderStageThink` 与 `renderStageReview`，lesson 存在各章 JSON（`net.json` / `train.json` / `engine.json` / `vllm.json` / `sglang.json` / `llamacpp.json` / `nccl.json` / `cuda.json` / `ecn.json` / `gpu.json` / `npu.json` / `transformer.json` / `anatomy.json` / `opt.json` / `eval.json` / `lmcache.json` / `mooncake.json` / `hicache.json` / `kveval.json`）的 `lesson` 字段，`build.py` 合并进 `data.lessons`。
- 探索阶段渲染整篇教程；左栏步骤来自教程的 `h2.sec-title`（net 7 / train 6 / engine 11 / vllm 6 / sglang 6 / llamacpp 6 / nccl 9 / cuda 9 / ecn 10 / gpu 10 / npu 8 / transformer 9 / anatomy 10 / opt 11 / eval 11 / lmcache 9 / mooncake 9 / kveval 11 节），点击滚到对应 `h2`，滚动时用 `currentDocIndex` 同步 active、计数和 `exploreMax`；URL 用 `#<chapter>/N` 记录当前小节。
- 没有代码 pane / 可视化 pane / 底部 timeline；切换 stage 时右侧内容整体替换，和 KV 章的三段式节奏一致。
- 各章的「仿真代码」小节把 `example/<chapter>_sim.py` 用 codeview 嵌入，并内联 `build.py` 运行出的真实 stdout；纯标准库，不依赖 NCCL / torch。
- LMCache / Mooncake / HiCache / KV 系统评估 的 `check.refs` 是来源清单（论文 / 官方文档 / GitHub / 评估工具），正文里的历史—现状表述与数字口径要和 refs 对齐（见 §3.68、§3.69）；三章的交互计算器在 `calc` 小节内，不另开可视化 pane；三章 `think` 都带 `step` 映射、`open` 开放思考 1 题，全部可选。
- `stop`：离开任一文档章节或切出 explore 时调用对应渲染器的 `stop()`，停掉 NCCL 模拟播放与定时器（按注册表的 view 调用 `LK[view]`）。

## 4. 页面布局

```
┌──────────────────────────────────────────────────────────────────────┐
│ whykvc · 启发式阅读  课程▾   工具▾                   我的学习   [暗/亮] │
├──────────────┬───────────────────────────────────────────────────────┤
│ 步骤导航     │ 代码（上，sticky，可滚动）                            │
│              │  1  @dataclass          高亮当前 step 的行            │
│  01 猜猜看   │  2  class LayerKVCache: 点行号复制行链接              │
│  02 探索阅读 ├───────────────────────────────────────────────────────┤
│  03 反思总结 │ 讲解卡（下，跟随当前 step）                            │
│              │ step 3 / 16 · 正文来自 KV_CACHE_READING.md 对应小节    │
│              │ ┌ 可视化区（按章节不同） ───────────────────────────┐ │
│              │ │ token 条 / 缓存网格 / block table / 块池 / 计算器 │ │
│              │ └───────────────────────────────────────────────────┘ │
├──────────────┴───────────────────────────────────────────────────────┤
│ ◀ ▮▶ 进度条  1·2·3…16     计数器：前向位置 15 · attention 对数 240   │
└──────────────────────────────────────────────────────────────────────┘
```

顶栏保持单行。「课程」包含前测、专业专题、反馈和五组主线章节。「名词表」和「数学与算法」各有独立的顶栏按钮。「工具」包含显存计算器、全站搜索、公式手册和推理实验室。「我的学习」常显进度、复习、笔记，其余功能放在「更多」。桌面触发按钮带当前项，≤760px 隐藏附加文字，课程分组由三列改为两列。菜单同步 aria-current、aria-expanded，支持方向键和 Home/End，按 Esc 返回触发按钮，选中或点击外部关闭。

移动端（< 980px）：左侧导航默认收起成 38px 轨道；展开后章节排成 3 列、三阶段排成 3 列（隐藏进度文字、保留完成打勾），步骤列表限高滚动；KV 代码区默认折叠成抽屉（header 45px，展开 42vh），可视化与讲解上下堆叠；`net`/`train` 是导航在上、教程内容占剩余高度（`auto minmax(0,1fr)`），底部无 timeline。

KV 三章探索：200px 步骤导航 + 右侧连续长页（每节内联代码/讲解/可视化）；`transformer`/`anatomy`/`net`/`train`/`engine`/`vllm`/`sglang`/`llamacpp`/`nccl`/`cuda`/`ecn`/`gpu`/`npu`/`opt`/`eval`/`lmcache`/`mooncake`/`hicache`/`kveval`：200px 章节导航 + 整篇教程两栏（无代码 pane）；显存计算器仍是工具，200px 小节导航 + 正文。导航 sticky 且可折叠到 36px（同宽、同底色、同折叠按钮）；≤980px 默认收起成正文顶部条，展开后列表限高滚动，正文表格可横向滚动。

## 5. 交互设计（逐章）

### 5.1 总览：为什么需要 cache

- 左右两栏 token 流：左「无 cache」每步重喂整段前缀，右「有 cache」prefill 后每步只喂 1 个 token。
- 播放时同步增长输入长度（8 → 9 → … vs 8 → 1 → 1），并累加两个计数器：`位置前向次数`、`attention 对数`。
- 点击任一 token，高亮它在右侧缓存中的位置；对应的 `README.md` 段落以 tooltip 形式出现。

### 5.2 第 1 章：单请求 KV cache

- **步进器**：step 来自 `kv_cache.py` 的 `generate()`/`Step` 数据（prompt 8 个 token、生成 8 步）。
- **双栏代码**：同一 step 同时高亮「无 cache 分支」和「cache 分支」两段代码（`full_attention` vs `cached_attention`），差异用底色区分。
- **缓存网格**：2 层 × 序列位置；每格显示 K/V 是否已写入；GQA 展开（4 个 KV 头 → 8 个 Q 头）用连线表示。
- **特性开关**：滑动窗口（`window`）、`reorder()`（beam search）、`fork()`（分支）三个按钮，复用 `check_cache_features()` 的断言结果，展示「缓存搬运/复制」的代价。
- **计数器**：`位置前向`、`attention 对数`、`白白重算的位置`；鼠标悬停显示公式，点击可展开与 `print_summary` 一致的对照表。

### 5.3 第 2 章：多请求 Prefix cache

- **场景选择**：共享前缀 / 池子小触发淘汰 / 相同短语不同位置（对应 `scenario_shared_prefix`、`scenario_eviction`、`scenario_repeated_phrase`）。
- **请求时间线**：请求 A → B → C 的 prompt 切成 `system prompt / few-shot / 问题` 三段，颜色区分「命中缓存」「新 prefill」。
- **块池**：`NUM_BLOCKS` 个槽位（默认 8），每格显示块号、hash 前 4 位、引用计数、状态（空闲/共享/待淘汰）。
- **hash 链**：点击块显示 `hash(parent, tokens)` 的父块指针，连成前缀树；与 `PREFIX_CACHE_READING.md` 的「身份」一节联动。
- **播放 acquire / append / release**：块在「新分配 → 命中 → 共享 → 叶子淘汰」之间变色；LRU 淘汰时高亮被淘汰的叶子。
- **指标**：prefill 省下的 token 数、命中率、淘汰次数；与 `print_summary` 的输出逐项核对。

### 5.4 第 3 章：PagedAttention

- **三列布局**：logical token（0..N）→ block table（逻辑块 → 物理块）→ 物理块池（`BLOCK_SIZE=4`）。
- **append 动画**：token 逐个落格，块从空闲变占用；跨块时高亮 block table 新增一行。
- **gather 动画**：点击某个 query 位置，按 block table 高亮它读取的所有物理块，演示「逻辑连续、物理可以不连续」。
- **对比模式**：连续布局（预留 `max_len`，浪费条）vs 分页（按需分配）；实时计算碎片率 `1 - used / (num_blocks × block_size)`。
- **序列时间线**：两个序列交错、释放其中一个、第三个序列复用它的块（对应 `main()` 的流程），每一步断言 paged 输出 == 连续布局输出。

### 5.5（可选）显存/算力计算器

通用预设来自 `tools/anatomy.json`，`assets/model.js` 估算权重、KV、运行时与速度边界。`assets/calc.js` 根据 presetId 分派计算与展示，并对分享、收藏、实验和导入使用同一组参数校验。

**DeepSeek-V4.1-Flash-1017**　`tools/deepseek.json` 保存[模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/config.json)、设备规格与出处。`assets/deepseek.js` 单独计算以下各项。容量按十进制 GB 展示。

- 每机以约 510.3 GB 的混合 FP4/FP8 检查点为基准。Engram 卸载只扣除两张 FP8 表，每机另需约 196.61 GB 主存。其余权重按卡均分，另留运行时缓冲。索引工作区采用 [vLLM 配方](https://github.com/vllm-project/vllm/blob/main/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml) 的批量 token 上限 × 模型长度 × 2 B，此处假设引擎长度上限设为输入加输出。若引擎使用更大上限或其他实现，可将工作区设为零并自行计入预留。
- 令 N 为输入加输出 token 数，总长度上限 1,048,576。每请求全局缓存为 `(3 × floor(N/2) + N) × (288 + 68) B`，再加 `40 × min(N,128) × 528 B` 滑窗。TP 按每卡复制估，DP Attention 按每机并发除以卡数向上取整。忽略页对齐、跨请求复用和额外草稿缓存。
- 独立副本的模型同步流量记零。P/D 节点数按 1:1，单个发送节点按输入缓存 × 全局请求率 ÷ 预填充节点数估算。跨机 EP 仅均分三块路由专家 FP4 矩阵，按 40 层、每层 6 条路由、5120 维 × 2 B、派发与回收各一次估算每 token 字节数，再乘远端比例和每机 token/s。未计合并、热点和协议开销。
- 单机单向可用 GB/s 为每口 Gb/s × 端口数 × 有效率 ÷ 8。只有独立路径和上联容量足够时才能近似聚合。参照 [SGLang 部署指南](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx) 核对引擎版本与并行支持。容量和平均带宽只能初筛方案，需实测启动峰值、正确性与延迟分位数。

### 5.6（可选）LLM 结构

- 横向流程图：`RMSNorm → q/k/v + q_norm/k_norm → RoPE → KV 写入 → GQA → o_proj → 残差 → RMSNorm → router → top-8 experts → 合并 → 残差`。
- 每个节点可点开：形状（n=10K / n=1 切换）、FLOPs、以及对应的源码/文档出处。
- prefill/decode 切换时，张量形状从 `[n, d]` 变成 `[1, d]`，直观看出「大 GEMM → GEMV」。

## 6. 代码 ↔ 文档 ↔ 状态 同步（核心机制）

### 6.1 step LLM

每章由一组有序 step 组成，`web/tools/steps.json` 手写这份清单：

```json
{
  "id": "kv/decode-cached",
  "chapter": "kv",
  "title": "有 cache：每步只喂 1 个新 token",
  "codeRefs": ["function:generate", "function:LayerKVCache.append"],
  "docRefs": ["KV_CACHE_READING.md#第-2-部分缓存的数据结构"],
  "viz": "kv-generation",
  "state": { "tokens": 16, "counters": { "forward": 15, "pairs": 240 } }
}
```

- `codeRefs` 用**符号**而不是行号：`function:generate`、`class:LayerKVCache.append`，由构建脚本解析成行区间。
- `docRefs` 指向阅读导图的标题锚点，构建时按 `##`/`###` 切分后校验存在。
- `viz` 决定渲染哪个可视化组件；`state` 是 trace 里该 step 的状态快照。

### 6.2 行号解析：用 AST，不手写行号

`web/tools/build.py` 用 `ast` 解析每个示例文件：

- `function:generate` → `ast.FunctionDef.lineno .. end_lineno`
- `class:LayerKVCache.append` → 类内方法的行区间
- 需要更细的区间时，在 `steps.json` 里补充 `"lines": [364, 407]` 兜底；示例源码里**不加任何标记注释**，保持可独立运行、干净可读。

代码改动后重跑构建即可，`steps.json` 不会因为插了几行注释而失效。

### 6.3 trace 生成：Python 预生成，浏览器只回放

`web/tools/collect_traces.py` 复用示例本身的类和函数，逐步导出状态：

- `kv_cache.py`：直接复用 `generate()` 返回的 `Step`/`Stats`，无需改动示例。
- `prefix_cache_demo.py`：实例化 `Simulator`，在每个 `acquire/append/release` 后快照块池（块号、hash、引用计数、LRU 顺序）。
- `paged_attention.py`：按 `main()` 的序列重放 `feed()`，记录每步的 `block_table`、池占用、paged vs dense 的断言结果。

由 build.py 输出 `web/data/traces.js`（`window.LK_TRACES`）。仅缺少 torch 本身时回退到公式，真实运行中的异常和 logits 偏差超限会阻止写入。提交版本用 `python3 -S web/tools/build.py` 在标准库环境生成，独立周检使用 CPU PyTorch 验证真实路径。构建按内容摘要更新 index.html 资源版本，Pages 发布前验证生成物、语法和浏览器行为。

学习进度与笔记各自维护最近一次 JSON 快照。任一键读写失败后，该键在当前页面只读写内存，并显示刷新风险。Chrome 临时配置覆盖正常读写、刷新恢复、写入超额和读取受限，测试全部 40 章、Markdown 下载和双主题。KV 系统评估按 8 个容量点、2 组带宽和预填充参数核对 Python 与浏览器结果。

性能日志记录首次加载和路由切换至两帧后的时间，排除额外的稳定等待。按视口汇总 P95 和最慢路由。加载超过 3 秒或单路由超过 1 秒只提示排查，避免机器速度影响功能验收。

### 6.4 讲解解析：构建期把 Markdown 变成卡片

`build.py` 读取三份 `*_READING.md`：

- 按 `##` / `###` 切成 section，记录 heading → anchor；
- 用一个小型 Markdown 渲染器（标题/段落/列表/代码块/表格/引用/加粗/行内代码/链接）转成 HTML，宽表格使用独立的横向滚动容器；
- step 的 `docRefs` 关联到 section；未关联的 section 收进「全文模式」（右侧可滚动全文，点击标题跳到代码）。

不手写讲解文字，正文与仓库文档永远一致。

## 学习工具与实验边界

主线五组菜单与选修专题分别导航。首页先展示主线，在折叠的专业专题目录中另列 18 章。两者共用章节状态、阅读框、问答与反馈。每个专题由可独立运行的 Python 程序打印九组输入输出。构建时检查 3 × 3 组合、方向预测和复算题。浏览器只选择已有样本。出处链接供读者自行打开，离线不加载外部内容。

**进度与恢复**　记录键保持 whykvc.progress.v1。内部 version 为 2，bankVersions 按题干、选项、正确项与题号计算摘要。旧版没有摘要时沿用可识别的答案。题组改变时清除该组答题状态，保留笔记与完成标记。quizRound 决定从哪道题开始，连续取三道不同小节的题。笔记、收藏与上次阅读小节使用注册键或 step.id。滚动位置保存为容器像素，跨设备重排时可能存在偏差。

**本地数据**　学习备份 whykvc-1 包含进度和旧版反思。先校验题组、笔记、参数和引用，再重算成绩。确认后写入 whykvc.beforeImport.v1，保存失败时不覆盖学习数据。只保留最近一份导入前副本。实验室配置 whykvc-lab-1 仅含当前实验参数。显存计算器分享根据 presetId 选择 #calc? 参数白名单，不包含个人信息或卡价。

**计算与证据**　model.js 使用字节和秒，计算器和首页共用结构、带宽和 prefill 公式。实验室按模型结构和精度建账，按最长请求和 Paged 对齐估显存，按两档输入长度加权估算服务时间。并行组按 TP × PP × EP × DP 计卡，P/D 分离从 DP 副本中分配，流水线阶段串行，专家只分片权重。前缀按完整块在显存、主存、SSD 和远端分层放置，超额部分不再命中。假设前缀等概率，命中率按可容纳的不同前缀数计算。案例中的 LRU 曲线另取自 kveval 合成 trace。两者代表不同负载。

成本仅含设备和存储租赁，价格、链路效率、激活缓冲和 NPU 档位为可复核的课堂假设。页面给出无排队的首字与步间时延，超出容量时不报告可行吞吐。优化建议在同一模型中只改一项再重算。真实方案仍需用业务 trace、端到端负载与设备测量验证。

## 7. 数据管线

`web/tools/chapters.json` 按学习顺序排列分组和章节。每章以 view 关联路由、lesson、渲染器和页面容器。文档章的 sections 保存小节键，代码章从 steps 读取小节。菜单的 section 在构建时换算成从 1 开始的深链。chapters.py 校验章节、容器、分组和小节后输出静态菜单。workshop.js 从 `LK_DATA.chapterGroups` 派生路线图、反馈表及共享的 `LK.chapters`，app.js 用它确定上一章、下一章和阶段导航。回归测试比对菜单、路线图、反馈顺序和实际渲染的小节数。

```
example/*.py ──ast──► 代码文本 + 符号→行号 ─┐
example/*_READING.md ──mini-md──► 讲解 HTML ─┼──► web/data/data.js ──► index.html
web/tools/steps.json ──(step 清单)───────────┘
example/*.py ──collect_traces.py──► traces ──┘
```

- `data.js` 是生成物，提交进仓库；`index.html` 双击可用。
- 构建时做校验：每个 `codeRef` 能解析、每个 `docRef` 有对应标题、trace 的 step id 与 `steps.json` 一一对齐、第 1 章计数器与 `print_summary` 的断言值一致。
- 文档型章节（`transformer` / `anatomy` / `net` / `train` / `engine` / `vllm` / `sglang` / `llamacpp` / `nccl` / `cuda` / `ecn` / `gpu` / `npu` / `opt` / `eval` / `lmcache` / `mooncake` / `hicache` / `kveval`）：`build_doc_sim(<chapter>)` 读取 `web/tools/<chapter>.json`，运行 `example/<chapter>_sim.py` 把 stdout 注入 `simOutput`，并把 JSON 的 `lesson` 合并进 `data.lessons`；LMCache / Mooncake / HiCache / KV 系统评估 的来源与模型清单留在各自 `check.refs` / `model`（`kveval` 的 `hitCurve` 与 sim 一致），构建期不抓网；`build_glossary()` 读取 `glossary.json`，`check_glossary()` 按 `GLOSSARY_CHAPTERS` 校验 22 章分组顺序与术语出处（22 章 308 词）。
- 文档改动后重跑 `python3 web/tools/build.py`；CI 加 `--check` 可防漂移。

## 8. 技术栈与目录

```
web/
├── index.html             # 页面壳（无框架、无 CDN；静态资源带 ?v=YYYY-MM-DD）
├── DESIGN.md
├── README.md
├── assets/
│   ├── style.css          # 暗色默认 + 亮色变量 + 响应式
│   ├── app.js             # 页面装配、阶段与滚动联动
│   ├── router.js / navigation.js / players.js / reading.js
│   ├── library.js / study.js / study.css / backup.js / topics.js / paths.js
│   ├── cases.js / experiments.js / lab-model.js / lab.js / model.js / ui.js
│   ├── codeview.js        # 自写 Python tokenizer、行号、行高亮、行链接
│   ├── codereader.js      # 探索阅读阅读框：代码全文 / Markdown + 本节定位 + Esc 关闭
│   ├── workshop.js        # 前后测、路线与反馈
│   ├── progress.js / reflection.js / markdown.js
│   ├── anatomy.js / calc.js / sectionnav.js
│   ├── net.js             # 推理网络总览：NCCL 模拟 / RoCE / PD 计算器
│   ├── nccl.js / nccl.css # NCCL 学习章节
│   ├── cuda.js / cuda.css # CUDA 执行模型
│   ├── ecn.js / ecn.css   # ECN + DCQCN 无损网络
│   ├── gpu.js / gpu.css   # 认识 GPU
│   ├── npu.js / npu.css   # NPU 与国产算力
│   ├── transformer.js / transformer.css  # Transformer 与 LLM
│   ├── opt.js / opt.css   # LLM 优化
│   ├── engine.js          # 推理引擎总览与三款引擎独立章节、KV 账本、连续批处理
│   ├── eval.js            # LLM 评测：benchmark 地图、pass@k / Wilson、harness 与成本
│   ├── lmcache.js / lmcache.css  # LMCache：KV cache 管理层、分层复用、回本计算器
│   ├── mooncake.js / mooncake.css # Mooncake：Transfer Engine / Store / Conductor 演进、P/D 配比
│   ├── hicache.js      # SGLang HiCache 分层复用与共享存储实验
│   ├── kveval.js / kveval.css # KV 系统评估：口径、host memory × PCIe × 网络、回本/TCO
│   ├── train.js           # LLM 训练章节
│   ├── math.js            # 数学与算法、温度与 Top-p
│   ├── glossary.js        # 名词表：按章节渲染 + 跨章搜索
│   └── viz/               # KV 三章的代码步骤可视化（kv.js / prefix.js / paged.js）
├── data/
│   ├── data.js            # 生成：代码 + 文档 HTML + steps + lessons + glossary + math（提交）
│   └── traces.js          # 生成：第 1/2/3 章状态快照 + reuse（提交）
└── tools/
    ├── build.py           # data.js / traces.js 的唯一生成入口
    ├── chapters.json / chapters.py  # 章节分组、顺序、菜单与文档小节
    ├── test_build.py / smoke.mjs / learning.mjs / check_kveval.py  # 构建与浏览器回归
    ├── collect_traces.py  # KV 三章 trace + reuse 账本
    ├── steps.json / steps.prefix.json / steps.paged.json
    ├── pedagogy.json / anatomy.json
    ├── net.json / train.json
    ├── engine.json / vllm.json / sglang.json / llamacpp.json / eval.json
    ├── nccl.json / cuda.json / ecn.json / gpu.json / npu.json / transformer.json / opt.json
    ├── lmcache.json / mooncake.json / hicache.json / kveval.json
    ├── math.json          # 数学与算法的条目和关联小节
    └── glossary.json      # 主线与专题术语（构建校验出处）
```

- **无框架**：原生 DOM + SVG + CSS；可视化组件挂到 `window.LK.viz.<name>`，由 app.js 按 `step.viz` 调用。
- **无模块加载器**：`<script>` 顺序加载（`data.js` → `traces.js` → `codeview.js` → `codereader.js` → `viz/*.js` → `workshop.js` → 各章渲染器 → `sectionnav.js` → `app.js`），保证 `file://` 可用；需要 `fetch` 时再提供 `python3 -m http.server` 的说明。
- **语法高亮**：自写约 80 行 Python tokenizer（关键字/字符串/注释/数字/装饰器/函数名），避免引入 highlight.js；颜色走 CSS 变量，与暗/亮主题一致。
- 图表用 SVG/DOM，动画用 CSS transition + `requestAnimationFrame`。

## 9. 视觉与可用性

- **配色语义固定**：prompt token、生成 token、命中缓存、新分配块、被淘汰块各一套颜色；色盲安全模式下加纹理/形状区分。
- **字体**：代码等宽（系统 `ui-monospace`），正文系统无衬线；行高 1.5–1.6。
- **动效**：200–300ms；`prefers-reduced-motion: reduce` 时直接跳变。
- **无障碍**：`aria-live="polite"` 播报计数器；步骤导航项与折叠按钮都是原生 `<button>`（折叠带 `aria-expanded`）；顶栏下拉带 `aria-haspopup="menu"`/`aria-expanded`/`aria-current`，支持 ↑/↓/Home/End/Esc/Tab 与点外部关闭；焦点环可见；对比度 ≥ 4.5:1。
- **主题**：暗色默认，可切亮色，选择存 `localStorage`。
- **打印**：`@media print` 隐藏控件，输出「讲解 + 代码 + 当前状态」。
- **深链**：`#kv/3`、`#lmcache/6`、`#lmcache/reflect`、`#mooncake/7`、`#mooncake/reflect`、`#hicache/3`、`#hicache/5`、`#kveval/5`、`#kveval/9`、`#kveval/reflect`、`#net/4`、`#net/reflect`、`#nccl/3`、`#cuda/5`、`#cuda/reflect`、`#ecn/3`、`#ecn/6`、`#gpu/6`、`#opt/3`、`#opt/reflect`、`#anatomy/3`、`#anatomy/reflect`、`#engine/9`、`#eval/9`、`#glossary`、`#calc`。

## 10. 实施计划

| 阶段 | 内容 | 产出 |
| --- | --- | --- |
| P0 | `build.py` + 页面壳 + 代码高亮 + 第 1 章文档联动（无动画） | 能双击打开、左右联动 |
| P1 | 第 1 章：双栏播放、计数器、缓存网格、滑动窗口/reorder/fork | 第 1 章完整 |
| P1.5 | 思考层：猜猜看 10 题、每步猜猜看、多次提问模拟器、归因 + 总结 | 主流程改为「猜猜看 → 证据 → 归因」 |
| P1.6 | LLM 结构：组成/层与维度/参数→token/GPU 加载/kernel 表 + 4 个预设 | 补上「LLM 本身」的直觉 |
| P2 ✅ | 第 2 章：prefix 场景 + 块池 + LRU 动画 | 已完成 |
| P3 ✅ | 第 3 章：block table + append/gather 动画 + 碎片对比 | 已完成 |
| P4 ✅ | 计算器 + LLM 结构 + 亮色主题 + 响应式 + 无障碍 | 已完成（键盘/跳转链接/aria-live/主题记忆） |
| P5 ✅ | README 入口、GitHub Pages 部署（`.github/workflows/pages.yml`） | 已完成，待仓库开启 Pages |
| P6 ✅ | 推理网络总览 + LLM 训练三段式章节（`net.json` / `train.json` + 渲染器 + 仿真代码） | 已完成 |
| P7 ✅ | 推理网络深造：NCCL 学习章节 + CUDA 执行模型（`nccl.json` / `cuda.json` + 渲染器 + `nccl_sim.py` / `cuda_sim.py`） | 已完成：两章各 9 节、3+ 互动、三段式可完成 |
| P8 ✅ | 认识 GPU（`gpu.json` + `gpu.js` + `gpu_sim.py`）：CPU/GPU/NPU 分工、LLM 适配、显存与 L1/L2、CUDA/ROCm/昇腾/HCU 生态 | 已完成：10 节、4 个互动、三段式可完成 |
| P9 ✅ | ECN + DCQCN 无损网络（`ecn.json` + `ecn.js` + `ecn_sim.py`）：ECN/WRED、CNP/DCQCN、交换机/服务器配置、组网、PFC、优先级与阈值 | 已完成：10 节、4 个互动、三段式可完成 |
| P10 ✅ | LLM 优化（`opt.json` + `opt.js` + `opt_sim.py`）：瓶颈地图、FlashAttention、PagedAttention、量化、投机解码、调度与结构、选型 | 已完成：11 节、4 个互动、三段式可完成 |
| P11 ✅ | 章节测验（每章 3 题计分）+ Markdown 导出（总结/整章）+ 移动端代码抽屉 | 已完成：测验计分与反馈汇总、导出 `.md`、980px 以下抽屉 |
| P12 ✅ | NPU 与国产算力（`npu.json` + `npu.js` + `npu_sim.py`）：GPU/NPU/ASIC、厂商地图、软件栈、选型 | 已完成：8 节、厂商筛选、三段式可完成 |
| P13 ✅ | Transformer 与 LLM（`transformer.json` + `transformer.js` + `transformer_sim.py`）：自注意力、架构、缩放、为什么胜出 | 已完成：9 节、序列滑杆、三段式可完成 |
| P14 ✅ | LLM 结构转为三段式章节（`anatomy.json` + `anatomy.js` + `structure_sim.py`）：参数/层/维度/GPU 加载/kernel 地图/运行时 + 10 节仿真 | 已完成：三段式、10 节、仿真输出、章节测验 |
| P15 ✅ | LLM 评测（`eval.json` + `eval.js` + `eval_sim.py`）：pass@k / Wilson / BigCodeBench / SWE-bench / ClassEval / harness / 成本 | 已完成：11 节、pass@k 实验台、三段式、章节测验 |
| P16 ✅ | LMCache（`lmcache.json` + `lmcache.js` + `lmcache.css` + `lmcache_sim.py`）：KV cache 管理层、分层存储、跨实例复用、CacheGen（MP 尚 coming soon）/CacheBlend | 已完成：9 节、复用回本计算器、三段式可完成 |
| P17 ✅ | Mooncake（`mooncake.json` + `mooncake.js` + `mooncake.css` + `mooncake_sim.py`）：Transfer Engine、Store、Conductor 演进、P/D 配比 | 已完成：9 节、P/D 配比 × 命中率计算器、三段式可完成 |
| P18 ✅ | KV 系统评估（`kveval.json` + `kveval.js` + `kveval.css` + `kveval_sim.py`）：评估口径、workload/trace、host memory 容量、PCIe 5/6 与 200G/400G 网络、四个上限与 tokens/s、回本/TCO（`breakeven`）、A/B 方法、LMCache vs Mooncake 侧重 | 已完成：11 节、host memory × PCIe × 网络计算器、三段式可完成 |

每阶段独立可交付：P0 完成就能替代「纯 Markdown 阅读」，后续只是加交互。

## 11. 风险与取舍

| 风险 | 取舍 |
| --- | --- |
| JS 重实现示例逻辑会产生偏差 | 用 Python 预生成 trace，浏览器只回放；示例仍可独立运行 |
| 代码/行号漂移 | `steps.json` 用 AST 符号引用，不写死行号；CI `--check` |
| trace 生成依赖 PyTorch | 只在构建时依赖；生成物提交后，查看者零依赖 |
| `file://` 下 ES modules / fetch 被拦 | 全部用普通 `<script>` + 全局命名空间；数据内联生成 |
| 文档 Markdown 语法超出迷你渲染器 | 只支持仓库实际用到的语法，超出的降级为 `<pre>`，构建时报 warning |
| 体积膨胀 | 代码 + 文档 + trace 预计 300–600 KB；gzip 后更小 |
| 维护成本 | 改文档/代码后重跑一个命令；UI 组件与数据解耦，新增章节只加一个 `viz/*.js` |

## 12. 验收标准

1. 断网、双击 `web/index.html` 可完整使用。
2. 每个 step 的代码高亮、讲解卡、可视化状态三者一一对应。
3. 第 1 章计数器与 `python3 example/kv_cache.py` 的输出一致；第 2/3 章的断言在 trace 里保留并可展示。
4. 分享 `#kv/step-5` 打开后定位到同一状态。
5. 960px 以下布局可用，键盘可完成全部步进操作；KV 代码抽屉可展开/收起。
6. 每章总结页的章节测验可提交、计分、重做；学习反馈显示各章得分。
7. 「导出 Markdown」下载的文件包含参考总结、我的总结、反思/归因、测验与整章内容。
8. LMCache / Mooncake 各 9 节、HiCache 8 节、KV 系统评估 11 节；四章的 `calc` 交互、sim 输出、`think` 的 `step` 映射与 `open` 开放思考可用，`check.refs` / `model` 标明来源与边界；`#lmcache/6`、`#mooncake/7`、`#hicache/5`、`#kveval/9` 深链、章节测验与完成本章可走通；学习反馈显示 211 步 / 23 个学习视图；名词表 22 章 308 词（`GLOSSARY_CHAPTERS` 含四章）。
