# whykvc 实现与验收报告

2026-12-20 · [逐项路线图](ROADMAP.md) · [打开本地阅读器](../web/index.html#think)

本轮复核了已实现的 01–14，继续完成 15–100。版本号沿用规划分组，未发布新版本。仍可双击 web/index.html 离线使用，无需安装前端依赖。

## 从哪里开始

| 范围 | 实现与验证入口 |
| --- | --- |
| 01–12 工程可靠性 | 构建检查、生成物一致性、存储降级和浏览器回归。保留 CI、定期 PyTorch 回归、Pages 门禁与 artifact 可见性轮询。 |
| 13–23 架构与维护 | 章节注册表、共享计算模型和界面组件。路由、菜单、播放器、进度、反思与导出各自拆分。校验跨章参数、题组修订、文档统计和前置环路。 |
| 24–38 学习体验 | 打开「我的学习」查看进度、错题与推荐。正文可查术语，搜索可定位到小节。笔记、收藏、分享、备份与导出见[使用说明](../web/README.md#我的学习)。 |
| 39–66 角色与案例 | 7 条角色路线、12 个有基准对照的排障案例、双向章节关系、6 条公式及其推导、3 道跨章练习。每章有 4 道不同小节的测验题，首轮 3 题，重做轮换。 |
| 67–82 推理实验室 | 「我的学习 → 实验室」提供 Dense、MoE、设备、精度、并行、负载、KV、存储、网络与部署组合。支持 A/B 对照、JSON 与 Markdown。具体假设见[实验边界](../web/DESIGN.md#学习工具与实验边界)。 |
| 83–100 专业专题 | 前测页「专业专题」独立选读，沿用猜测、探索、复盘三个阶段。每章 6 节、3 道预测、可调实验、Python 源码、复盘、测验、8 个术语和外部参考。 |

## 课程规模

| 路径 | 章节 | 探索小节 | 术语 | 纯 Python 仿真 |
| --- | ---: | ---: | ---: | ---: |
| 五阶段主线 | 18 | 184 | 273 | 15 |
| 专业专题 | 18 | 108 | 144 | 18 |
| 合计 | 36 | 292 | 417 | 33 |

五阶段主线的最后一章仍直接进入学习反馈。选修专题不增加主线的完成门槛。每个专题的数值来自独立运行的示例，构建时验证每章九组输入输出以及预测、复算题的一致性，共 162 组。

| 编号 | 章节与实验入口 | 示例 | 本节目标 |
| --- | --- | --- | --- |
| 83 | [AI 算力基础设施](../web/index.html#infra/3) | [infra_sim.py](../example/infra_sim.py) | 画出主机内存到 GPU 的路径，估算一次跨节点搬运。 |
| 84 | [RDMA 与 RoCE](../web/index.html#rdma/3) | [rdma_sim.py](../example/rdma_sim.py) | 根据请求排队深度和往返时间判断链路能否跑满。 |
| 85 | [LLM 并行计算](../web/index.html#parallel/3) | [parallel_sim.py](../example/parallel_sim.py) | 分清张量、流水线、数据、专家与序列切分的维度。 |
| 86 | [推理调度](../web/index.html#schedule/3) | [schedule_sim.py](../example/schedule_sim.py) | 用分块大小解释短请求等待与长请求完成时间的矛盾。 |
| 87 | [MoE 路由与专家负载](../web/index.html#moe/3) | [moe_sim.py](../example/moe_sim.py) | 用最忙专家的负载解释路由倾斜导致的尾部等待。 |
| 88 | [LLM 推理性能建模](../web/index.html#goodput/3) | [goodput_sim.py](../example/goodput_sim.py) | 联合首字和逐 token 目标，计算达标请求率。 |
| 89 | [推理成本分析](../web/index.html#economics/3) | [economics_sim.py](../example/economics_sim.py) | 把闲置时间和固定费用分摊到有效输出，求两个方案的回本点。 |
| 90 | [分布式 KV 存储](../web/index.html#kvstore/3) | [kvstore_sim.py](../example/kvstore_sim.py) | 核对缓存版本、块位置和有效期，判断远端命中是否值得复用。 |
| 91 | [AI 存储路径](../web/index.html#storage/3) | [storage_sim.py](../example/storage_sim.py) | 用串行和流水两种模型估算权重从盘到卡的下限。 |
| 92 | [模型服务化](../web/index.html#serving/3) | [serving_sim.py](../example/serving_sim.py) | 根据到达率、单副本吞吐和余量推算可用副本数。 |
| 93 | [AI 可观测性](../web/index.html#observe/3) | [observe_sim.py](../example/observe_sim.py) | 结合请求时间线和设备指标定位尾部延迟。 |
| 94 | [RAG 与 KV 复用](../web/index.html#rag/3) | [rag_sim.py](../example/rag_sim.py) | 比较检索顺序变化前后的可复用前缀长度。 |
| 95 | [Agent 和长上下文](../web/index.html#agent/3) | [agent_sim.py](../example/agent_sim.py) | 追踪多轮工具调用的输入增长，区分缓存命中和上下文占用。 |
| 96 | [多模态推理](../web/index.html#vision/3) | [vision_sim.py](../example/vision_sim.py) | 由图像分辨率和切块尺寸估算视觉 token 与缓存开销。 |
| 97 | [分布式训练](../web/index.html#distributed/3) | [distributed_sim.py](../example/distributed_sim.py) | 比较训练状态分片的每卡静态占用与通信峰值。 |
| 98 | [模型微调](../web/index.html#finetune/3) | [finetune_sim.py](../example/finetune_sim.py) | 计算一层低秩适配器的可训练参数，解释量化底座节省的开销。 |
| 99 | [强化学习与后训练](../web/index.html#posttrain/3) | [posttrain_sim.py](../example/posttrain_sim.py) | 把偏好训练的数据需求与在线生成的资源开销分开。 |
| 100 | [AI 集群规划](../web/index.html#cluster/3) | [cluster_sim.py](../example/cluster_sim.py) | 把每卡耗电、服务容量和设施预算换算成可部署的整机数。 |

## 本地验收

- 常规构建与禁用第三方包的构建通过。重复构建后 data.js、traces.js 和 index.html 摘要一致。本轮使用解析式 KV trace，V3.7 的真实 PyTorch 记录保留在路线图中。
- Python 6 项测试覆盖 trace 回退、错误传播、资源版本、跨章参数、题库修订和专题仿真。Node 单元检查覆盖单位与公式、轮换出题、案例组合、实验室、备份校验和存储回滚。
- Chrome 以 file:// 打开，在 390、760、1440 像素宽度各走 52 条路由。共 156 次路由检查，无控制台错误和页面横向溢出。另测代码与 Markdown 阅读框、双主题对比度、存储读写受限、36 章学习流程、18 个专题的交互结果和学习工具。
- [浏览器脚本](../web/tools/smoke.mjs) 使用临时 Chrome 用户目录。测试不会替换日常浏览器的学习记录。

## 性能与限制

同一环境的一次本地采样，加载和渲染耗时会随系统负载变化。前两次测 34 条路由，扩展后测 52 条，数字仅供回归参考。

| 阶段 | data.js 字节数 | 冷启动 ms | 路由 p95 ms，390 / 760 / 1440 |
| --- | ---: | ---: | --- |
| 修改前 | 1,038,806 | 117 | 53 / 59 / 55 |
| V3.8 结构拆分后 | 921,400 | 103 | 47 / 48 / 49 |
| 含全部选修专题 | 1,084,101 | 121 | 47 / 47 / 49 |

- 学习数据保存在本机，跨设备通过 JSON 迁移。导入保留最近一次覆盖前的副本。滚动位置按容器像素记录，设备宽度或字号改变后可能有偏移。
- 实验结果用于比较假设。NPU 使用示例参数，成本只覆盖卡时与存储租赁，延迟未建模排队。未运行真实集群、硬件吞吐测试或线上负载。
- 未触发远程 Actions、Pages 部署或推送。本地验收不代表远程运行状态。
