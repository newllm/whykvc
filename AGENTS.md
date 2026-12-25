# AGENTS.md

这份文件是 `whykvc` 仓库（尤其是 `web/` 交互式阅读器）的开发约定。改新功能前先读一遍；和 `web/DESIGN.md`、`web/README.md` 冲突时，以本文件的产品/UI 要求 + DESIGN 的机制设计为准，并在 PR 里同步更新它们。

## 1. 仓库是什么

`whykvc` 用三份 KV cache 示例 + 最小训练脚本 + 三十八份纯 Python 仿真讲「推理与训练」，网页把认识 GPU（GPU / NPU 与国产算力 / CUDA）、认识 LLM（Transformer 与 LLM / LLM 结构 / LLM 训练 / 推理引擎总览 / vLLM / SGLang / llama.cpp）、显存计算器 / 顶栏「名词表」和「数学与算法」、KV cache、推理网络（总览 / NCCL / ECN+DCQCN）、LLM 优化 / 评测组织成学习章节：

- `example/kv_cache.py`：单请求内部的重算 vs 缓存；
- `example/prefix_cache_demo.py`：多请求共享前缀（块池、哈希链、引用计数、LRU）；
- `example/paged_attention.py`：PagedAttention 的 block table 与 gather；
- `example/train_tiny.py`：最小 PyTorch 训练循环（forward/loss/backward/optimizer、梯度累积、显存账本）；需要 torch，`build.py` 只读源码不执行。
- `example/math_sim.py` 为独立的 120 个数学与算法章节提供可单独运行的实验。可传入条目 ID，例如 `python3 example/math_sim.py softmax`。
- `example/net_sim.py`：纯 Python 模拟 NCCL ring 与 PD KV 传输，打印步数/流量/时间/TTFT。
- `example/train_sim.py`：纯 Python 模拟训练显存账本（DP/ZeRO/TP/PP/激活重算），打印每卡峰值。
- `example/nccl_sim.py`：纯 Python 模拟 ring/tree all-reduce、α-β 消息大小扫描、collectives 账本与 TP/decode 通信量。
- `example/cuda_sim.py`：纯 Python 账本模拟 occupancy、内存层级、coalescing、roofline 与 CUDA Graph launch 开销。
- `example/gpu_sim.py`：纯 Python 账本对比 CPU vs GPU（核心/算力/带宽/缓存层级）、LLM roofline、launch/Amdahl 与 CUDA/ROCm/昇腾/HCU 软件栈。
- `example/npu_sim.py`：纯 Python 账本对比 GPU / NPU / 国产加速器的 roofline、decode/prefill 量级与选型。
- `example/transformer_sim.py`：纯 Python 账本：注意力 N²、KV cache、训练 FLOPs 与缩放表。
- `example/structure_sim.py`：纯 Python 账本：LLM 参数 / 激活参数 / KV per token / 层维度。
- `example/ecn_sim.py`：纯 Python 简化仿真 ECN/WRED 标记 + DCQCN 速率收敛 + PFC pause，对照「仅 PFC / ECN+DCQCN / 二者结合」的吞吐、标记率、pause 与丢包。
- `example/vllm_sim.py`、`example/sglang_sim.py`、`example/llamacpp_sim.py` 分别模拟整块复用、前缀匹配与槽位容量，对应三个独立章节。
- `example/engine_sim.py`：纯 Python 引擎账本：静态 batch vs 连续批处理、连续预留 vs paged 块、KV 放 GPU vs host memory。
- `example/opt_sim.py`：纯 Python 优化账本：FlashAttention HBM 流量（naive vs tiled）、量化后 decode 字节/时间、投机解码加速比与其他优化攻击的瓶颈。
- `example/eval_sim.py`：纯 Python 评测账本：pass@k 无偏估计、95% Wilson 置信区间、评测 token/小时成本。
- `example/lmcache_sim.py`：纯 Python 账本：KV 复用 vs 重算、L1/L2 分层带宽与容量、命中率→TTFT、回本带宽。
- `example/mooncake_sim.py`：纯 Python 账本：P/D 配比、KV 命中率→prefill GPU 秒/TTFT、KV 传输 vs 重算、Store 容量。
- `example/hicache_sim.py` 比较 SGLang HiCache 本地命中、Mooncake Store 取回和重算的首字等待。
- `example/kveval_sim.py`：纯 Python 评估账本：host memory 容量→合成 trace 命中率→TTFT、tokens/s、P:D 配比；PCIe/TE 带宽与 prefill 速度敏感性；LMCache 同置 vs Mooncake PD 的典型接入模型（量级/教学模型，非 benchmark）。

`web/` 是零依赖静态交互页，**教学主线是「思考」而不是「读文档」**：

```
猜猜看（前测） → 认识 GPU（GPU / NPU 与国产算力 / CUDA 执行模型，三章三段式） → 认识 LLM（Transformer 与 LLM / LLM 结构 / LLM 训练 / 推理引擎总览 / vLLM / SGLang / llama.cpp） → 显存计算器 / 顶栏「名词表」和「数学与算法」 → 认识 KVCache（七章三段式：单请求 / Prefix / Paged / LMCache / Mooncake / HiCache / KV 系统评估） → 推理网络（总览 / NCCL 学习章节 / ECN + DCQCN，三章三段式） → LLM 优化 → LLM 评测（三段式） → 后测 → 学习反馈
```

另有 18 个选修专题，从前测页或「课程 → 专业专题」进入。专业专题按 chapters.json 的 professional 组注册，复用文档章节三阶段，每章各有一份 example/<chapter>_sim.py。主线仍按上述五阶段顺序，eval 结束进入学习反馈。两条路径合计 40 章、319 个探索小节、452 个术语。

## 2. 常用命令

```bash
# 1) 重新生成页面数据（改了 example/*.py、*_READING.md、web/tools/*.json 之后必须跑）
python3 web/tools/build.py
python3 web/tools/test_build.py
node web/tools/unit.mjs
python3 -S web/tools/build.py  # 提交前用标准库生成统一的 analytic 版本

# 2) 直接看：双击 web/index.html（file:// 必须可用）
#    或起静态服务
python3 -m http.server 8000
# http://127.0.0.1:8000/web/index.html

# 3) 语法检查（无 package.json、无 npm 依赖）
for f in web/assets/*.js web/assets/viz/*.js web/tools/*.mjs; do node --check "$f" || exit 1; done

# 4) 页面回归（headless Chrome + CDP；零 npm 依赖）
node web/tools/smoke.mjs   # 70 路由和 120 个算法章节 × 1440/760/390 + 代码 / Markdown 阅读框：active view、console error、横向溢出
```

CI（`.github/workflows/ci.yml`）用 `python3 -S web/tools/build.py` 重建，核对 data.js、traces.js、math-chapters.zip、index.html 无差异，运行构建测试、语法检查、smoke。Pages 通过 workflow_call 验证同一提交，deploy 依赖 verify。Pages 部署（`.github/workflows/pages.yml`）用 `upload-pages-artifact@v5` + `deploy-pages@v5`，并在部署前按 upload 输出的 `artifact_id` 轮询（`gh api .../artifacts`）等 artifact 可见：刚上传完立刻按名字查会有竞态，报 `No artifacts named "github-pages" were found`（[actions/deploy-pages#451](https://github.com/actions/deploy-pages/issues/451)），**别删这一步或改回 v3/v4 组合**。

只有缺少 torch 本身才允许自动回退，其他导入、运行和数值错误都必须抛出。`.github/workflows/torch.yml` 每周和手动运行真实示例及 trace。环境里没有 PyTorch 时：KV 章的 trace 用 `print_summary` 的断言公式解析生成（标注 `source: analytic`）；Prefix 章直接 import 纯标准库 demo 真实运行；Paged 章用纯记账复刻 `main()`。**不要为了「有 torch」而改示例代码。**

## 3. 分层约定

- 涉及网页、章节和生成数据时，先读 [web/AGENTS.md](web/AGENTS.md)。其中保留全部内容来源、学习闭环、章节接入、路由、UI 与无障碍要求。
- 纯静态零前端依赖，经典脚本按顺序加载。保留 file:// 离线能力、暗亮双主题和手机布局。三阶段学习以猜测、探索、复盘为主，回答均可选。
- 顶栏保持单行。「课程」包含前测、专业专题、反馈和五组主线章节。「名词表」和「数学与算法」各有独立的顶栏按钮。「工具」包含显存计算器、全站搜索、公式手册和推理实验室。「我的学习」常显进度、复习、笔记，其余功能放在「更多」。
- 顶栏「数学与算法」从 `web/tools/math.json` 构建，支持 `#math` 和 `#math/<id>`。每个条目关联一章 `#algo-<id>/think`，共享三阶段与学习记录，单独统计 120 章进度。构建时一并生成并提交 `web/data/math-chapters.zip`。
- 显存计算器的 DeepSeek-V4.1-Flash-1017 预设由 web/tools/deepseek.json 和 web/assets/deepseek.js 维护，独立估算多机显存和通信。
- 示例保持可单独运行。仅从 example/ 和 web/tools/ 源文件构建，禁止手改 web/data 或生成的菜单。运行构建更新 index.html 的资源版本并提交生成物。
- 代码变更同步 README、设计文档和相关层级的 AGENTS.md。按 [路线图](docs/ROADMAP.md) 逐项验证，区分本地验证与远程发布。

## 4. 测试与验收（Definition of Done）

每次改动至少完成：

1. `python3 web/tools/build.py` 无报错，数据断言通过；
2. `node --check` 覆盖所有改动过的 JS；
3. headless Chrome/CDP 遍历所有 tabs：每个视图 `active`、标题正确、**控制台 0 error**；
4. `file://` 打开 `web/index.html` 能渲染（数据已内联）；
5. 760px 宽度下无横向溢出、章节/计算器变单列；
6. 涉及题目/总结的改动：确认「概要 + 详细描述」都在，前测提交前不泄露答案；
7. 涉及增删文档标题：同步根 `README.md` 的目录锚点与 `web/` 文档。

**不要**在未验证 `file://` 和移动端的情况下宣称完成。

## 5. 维护本文件

改动了 web 的目录结构、命令、数据管线、学习闭环或 UI 约定时，**同步更新 AGENTS.md**；它是后续 agent 的入口，不要让它和实际代码脱节。

## 6. 当前状态与路线

分项进度见 [docs/ROADMAP.md](docs/ROADMAP.md)。`web/tools/learning.mjs` 在临时 Chrome 配置中验证答题、恢复、存储异常、双主题、导出和 40 章交互；`web/tools/check_kveval.py` 提供仿真基准，均由 smoke.mjs 调用。390px 表格在独立容器内横滚。学习工具、案例和推理实验室回归见 web/tools/study.mjs 与 web/tools/unit.mjs。

- 已知缺口（可继续做）：
  - 全局前测/后测仍是跨章 10 题；每章有 4 道独立小节题，首次展示 3 题，重做轮换；
  - GitHub Pages 需要在仓库 Settings → Pages 选择 “GitHub Actions” 才会真正部署。
- 改动这些内容时，优先补测试、补文档，再动 UI。
