"""One-variable teaching models. Run python3 example/math_sim.py rope or omit the ID for all."""
import argparse
import math

CASES = {}


def case(key, axis, metric, inputs):
    def register(fn):
        CASES[key] = (axis, metric, inputs, fn)
        return fn
    return register


# 向量与矩阵

@case("dot", "键的第一维", "点积", (1, 2, 3, 4, 5, 6))
def sim_dot(x):
    return 2 * x - 4


@case("norm", "第二维", "余弦相似度", (1, 2, 3, 4, 5, 6))
def sim_norm(x):
    return 3 / math.hypot(3, x)


@case("gemm", "输入行数", "运算量（FLOP）", (1, 2, 3, 4, 5, 6))
def sim_gemm(x):
    return 2 * x * 4 * 6


@case("tensor", "序列长度", "元素总数", (1, 2, 3, 4, 5, 6))
def sim_tensor(x):
    return 2 * x * 3 * 4


@case("weighted-sum", "第一项权重（%）", "混合值", (0, 20, 40, 60, 80, 100))
def sim_weighted_sum(x):
    return 10 * x / 100 + 40 * (1 - x / 100)


@case("rank", "保留的奇异值个数", "平方误差", (1, 2, 3, 4, 5, 6))
def sim_rank(x):
    return sum((i * i for i in range(1, 7 - x)))


# 概率与信息论

@case("conditional", "序列长度", "序列概率", (1, 2, 3, 4, 5, 6))
def sim_conditional(x):
    return 0.5 ** x


@case("expectation", "第二个奖励", "总体方差", (1, 2, 3, 4, 5, 6))
def sim_expectation(x):
    return ((0 - x / 2) ** 2 + (x - x / 2) ** 2) / 2


@case("softmax", "第一项分数", "第一项概率", (-2, -1, 0, 1, 2, 3))
def sim_softmax(x):
    return 1 / (1 + math.exp(-x))


@case("entropy", "等概率候选数", "熵（bit）", (1, 2, 4, 8, 16, 32))
def sim_entropy(x):
    return math.log2(x)


@case("cross-entropy", "真值概率（%）", "单位置损失", (5, 10, 20, 40, 80, 100))
def sim_cross_entropy(x):
    return -math.log(x / 100)


@case("kl", "参考分布第一项概率（%）", "KL 散度", (5, 10, 25, 50, 80, 100))
def sim_kl(x):
    return math.log(100 / x)


@case("bayes", "假设 A 的先验（%）", "A 的后验概率", (10, 20, 30, 50, 70, 90))
def sim_bayes(x):
    return 0.8 * x / (0.8 * x + 0.2 * (100 - x))


@case("zipf", "热度指数", "第一名概率", (0, 0.5, 1, 1.5, 2, 3))
def sim_zipf(x):
    return 1 / sum((r ** (-x) for r in range(1, 5)))


# 分词与语言模型

@case("bpe", "不重叠的 ab 出现次数", "合并后的符号数", (0, 1, 2, 3, 4, 5))
def sim_bpe(x):
    return 20 - x


@case("unigram", "片段 ab 的概率（%）", "最佳切分概率", (2, 7, 8, 10, 12, 15))
def sim_unigram(x):
    return max(x / 100, 0.3 * 0.2)


@case("embedding", "词表大小", "共享矩阵参数量", (100, 200, 400, 800, 1000, 2000))
def sim_embedding(x):
    return x * 64


@case("ngram", "目标续词出现次数", "二元条件概率", (1, 2, 3, 4, 5, 6))
def sim_ngram(x):
    return x / 12


@case("rnn", "连续保留步数", "剩余记忆值", (1, 2, 3, 4, 5, 6))
def sim_rnn(x):
    return 8 * 0.5 ** x


@case("ssm", "脉冲后的步数", "状态值", (1, 2, 3, 4, 5, 6))
def sim_ssm(x):
    return 0.8 ** x


@case("lm", "因果序列长度", "可见位置对数", (1, 2, 3, 4, 5, 6))
def sim_lm(x):
    return x * (x + 1) // 2


# Transformer 与注意力

@case("attention", "第一项点积", "注意力输出", (-4, -2, 0, 2, 4, 6))
def sim_attention(x):
    return 20 - 10 / (1 + math.exp(-x / 2))


@case("mask", "已缓存位置数", "新增可见配对数", (0, 1, 2, 4, 8, 16))
def sim_mask(x):
    return 3 * x + 6


@case("gqa", "KV 头数", "每层每位置缓存（字节）", (1, 2, 4, 8, 16, 32))
def sim_gqa(x):
    return 2 * x * 128 * 2


@case("mla", "潜向量维度", "每层每位置缓存（字节）", (32, 64, 128, 256, 384, 512))
def sim_mla(x):
    return (x + 64) * 2


@case("rope", "位置间隔", "旋转后点积", (0, 1, 2, 3, 4, 5))
def sim_rope(x):
    return math.cos(math.radians(30 * x))


@case("position", "相对距离", "ALiBi 调整后分数", (1, 2, 3, 4, 5, 6))
def sim_position(x):
    return 3 - 0.25 * x


@case("normalization", "第二维", "RMSNorm 第一维", (1, 2, 3, 4, 5, 6))
def sim_normalization(x):
    return 3 / math.sqrt((9 + x * x) / 2)


@case("residual", "残差分支输出", "相加后的特征值", (-5, -3, -1, 0, 2, 5))
def sim_residual(x):
    return 5 + x


@case("activation", "输入值", "SiLU 输出", (0, 1, 2, 3, 4, 5))
def sim_activation(x):
    return x / (1 + math.exp(-x))


@case("ffn", "门分支投影", "门控后特征值", (0, 1, 2, 3, 4, 5))
def sim_ffn(x):
    return 3 * x / (1 + math.exp(-x))


@case("moe", "第一专家相对权重", "路由输出", (1, 2, 3, 4, 5, 6))
def sim_moe(x):
    return (2 * x + 6) / (x + 1)


@case("balance", "最忙专家指派数", "峰均比", (6, 7, 8, 9, 10, 12))
def sim_balance(x):
    return x / 6


@case("window", "窗口宽度", "可见位置对数", (1, 2, 3, 4, 5, 6))
def sim_window(x):
    return sum((min(i, x) for i in range(1, 9)))


# 训练与优化

@case("grad", "参数 a", "对 a 的偏导数", (-3, -2, -1, 0, 1, 2))
def sim_grad(x):
    return 2 * x


@case("backprop", "权重 w", "权重梯度", (1, 2, 3, 4, 5, 6))
def sim_backprop(x):
    return (3 * x - 4) * 3


@case("sgd", "当前梯度", "更新后的参数", (-3, -2, -1, 0, 1, 2))
def sim_sgd(x):
    return 2 - 0.1 * (0.9 + x)


@case("adamw", "权重衰减系数", "更新后的参数", (0, 0.1, 0.2, 0.3, 0.4, 0.5))
def sim_adamw(x):
    return 2 * (1 - 0.01 * x) - 0.005


@case("schedule", "退火进度（%）", "学习率", (0, 20, 40, 60, 80, 100))
def sim_schedule(x):
    return 0.005 * (1 + math.cos(math.pi * x / 100))


@case("clip", "裁剪阈值", "裁剪后第一维", (1, 2, 4, 6, 8, 12))
def sim_clip(x):
    return 6 * min(1, x / 10)


@case("dropout", "丢弃率（%）", "保留时输出", (0, 10, 20, 25, 40, 50))
def sim_dropout(x):
    return 6 / (1 - x / 100)


@case("accumulation", "累积步数", "有效批量（条）", (1, 2, 3, 4, 5, 6))
def sim_accumulation(x):
    return 2 * 8 * x


@case("mixed", "缩放因子", "放大后的梯度", (1, 2, 4, 8, 16, 32))
def sim_mixed(x):
    return 1e-05 * x


@case("checkpoint", "每段层数", "保留的段输入数", (1, 2, 3, 4, 6, 8))
def sim_checkpoint(x):
    return 24 // x


@case("scaling", "参数量倍数", "估计损失", (1, 4, 9, 16, 25, 36))
def sim_scaling(x):
    return 1.5 + 2 / math.sqrt(x)


@case("flops", "参数量（十亿）", "计算量（EFLOP）", (1, 2, 3, 4, 5, 6))
def sim_flops(x):
    return 6 * x * 10 ** 9 * 10 ** 10 / 10 ** 18


# 微调与后训练

@case("sft", "回答长度", "参与损失的位置占比", (1, 2, 3, 4, 5, 6))
def sim_sft(x):
    return x / (12 + x)


@case("lora", "适配秩", "可训练参数数", (1, 2, 4, 8, 16, 32))
def sim_lora(x):
    return (512 + 256) * x


@case("qlora", "冻结参数量（十亿）", "裸权重容量（GB）", (1, 2, 3, 4, 5, 6))
def sim_qlora(x):
    return x * 4 / 8


@case("distill", "学生第一项概率（%）", "蒸馏 KL 损失", (30, 40, 50, 60, 70, 80))
def sim_distill(x):
    return 0.8 * math.log(80 / x) + 0.2 * math.log(20 / (100 - x))


@case("reward", "两回答分差", "首个回答胜率", (-2, -1, 0, 1, 2, 3))
def sim_reward(x):
    return 1 / (1 + math.exp(-x))


@case("rlhf", "回答奖励", "策略梯度单项", (1, 2, 3, 4, 5, 6))
def sim_rlhf(x):
    return (x - 3) * 0.5


@case("ppo", "概率比", "正优势裁剪目标", (0.4, 0.6, 0.8, 1, 1.1, 1.5))
def sim_ppo(x):
    return min(2 * x, 2 * max(0.8, min(1.2, x)))


@case("dpo", "策略相对参考的偏好差", "DPO 损失", (-2, -1, 0, 1, 2, 3))
def sim_dpo(x):
    return math.log1p(math.exp(-x))


@case("grpo", "组内成功回答数", "成功回答的标准化优势", (1, 2, 3, 4, 5, 6))
def sim_grpo(x):
    return math.sqrt((8 - x) / x)


# 采样与解码

@case("greedy", "首步选 A 的概率（%）", "经 A 的最佳路径概率", (50, 55, 60, 65, 70, 75))
def sim_greedy(x):
    return 0.5 * x / 100


@case("temperature", "采样温度", "最高分候选概率", (0.5, 1, 1.5, 2, 3, 4))
def sim_temperature(x):
    return 1 / (1 + math.exp(-2 / x))


@case("top-k", "保留项数", "截取后首项概率", (1, 2, 3, 4, 5, 6))
def sim_top_k(x):
    return 6 / sum(range(7 - x, 7))


@case("top-p", "累计概率阈值（%）", "保留项数", (25, 50, 75, 85, 90, 100))
def sim_top_p(x):
    return next((i for i, p in enumerate([30, 55, 75, 87, 95, 100], 1) if p >= x))


@case("beam", "束宽", "本轮待比较路径数", (1, 2, 3, 4, 5, 6))
def sim_beam(x):
    return 8 * x


@case("speculative", "目标首项概率（%）", "草稿首项接受率", (10, 20, 40, 50, 60, 90))
def sim_speculative(x):
    return min(1, x / 80)


@case("mtp", "分支因子", "两层草稿节点数", (1, 2, 3, 4, 5, 6))
def sim_mtp(x):
    return x + x * x


# 检索与多模态

@case("rag", "保留片段数", "证据长度（token）", (1, 2, 3, 4, 5, 6))
def sim_rag(x):
    return 180 + 160 * (x - 1)


@case("bm25", "词频", "词频权重", (1, 2, 3, 4, 5, 6))
def sim_bm25(x):
    return 2 * x / (x + 1)


@case("hnsw", "找回的精确近邻数", "Recall@10", (2, 4, 6, 8, 9, 10))
def sim_hnsw(x):
    return x / 10


@case("rrf", "第二张榜的名次", "融合分数", (1, 2, 3, 4, 5, 6))
def sim_rrf(x):
    return 1 / 12 + 1 / (10 + x)


@case("patch", "图片边长（像素）", "基础 patch 数", (32, 64, 96, 128, 160, 224))
def sim_patch(x):
    return (x // 16) ** 2


@case("cross-attention", "文本查询数", "每头分数个数", (1, 2, 4, 8, 16, 32))
def sim_cross_attention(x):
    return 196 * x


@case("contrastive", "负样本数", "单向对比损失", (1, 2, 3, 4, 5, 6))
def sim_contrastive(x):
    return -math.log(4 / (4 + x))


@case("agent", "推理轮数", "累计输入位置数", (1, 2, 3, 4, 5, 6))
def sim_agent(x):
    return sum((500 + 100 * i for i in range(x)))


# 量化与高效计算

@case("quant", "原始权重", "整数编码", (-2, -0.83, -0.21, 0.23, 0.77, 2))
def sim_quant(x):
    return max(-7, min(7, round(x / 0.2)))


@case("gptq", "第一列量化误差", "第二列修正量", (-0.4, -0.2, -0.1, 0.1, 0.2, 0.4))
def sim_gptq(x):
    return -x / 2


@case("awq", "通道激活值", "单项绝对误差", (1, 2, 5, 10, 20, 100))
def sim_awq(x):
    return abs(0.02 * x)


@case("smoothquant", "通道缩放因子", "缩放后激活", (1, 2, 3, 4, 6, 12))
def sim_smoothquant(x):
    return 120 / x


@case("flash", "新旧最大值之差", "旧块重标系数", (0, 1, 2, 3, 4, 5))
def sim_flash(x):
    return math.exp(-x)


@case("roofline", "算术强度（FLOP/B）", "吞吐上界（TFLOP/s）", (1, 4, 8, 16, 32, 64))
def sim_roofline(x):
    return min(100, 2 * x)


@case("amdahl", "局部加速倍数", "整体加速倍数", (1, 2, 3, 4, 8, 16))
def sim_amdahl(x):
    return 1 / (0.4 + 0.6 / x)


@case("split-k", "内积分片数", "每片乘加次数", (1, 2, 3, 4, 5, 6))
def sim_split_k(x):
    return 120 // x


@case("occupancy", "驻留块数", "驻留率（%）", (1, 2, 4, 8, 12, 16))
def sim_occupancy(x):
    return 100 * 4 * x / 64


@case("coalescing", "触及的扇区数", "有效读取率（%）", (4, 5, 8, 12, 16, 32))
def sim_coalescing(x):
    return 100 * 128 / (32 * x)


@case("graph", "原启动次数", "每轮净节省（μs）", (1, 2, 4, 10, 50, 100))
def sim_graph(x):
    return 3 * x - 10


@case("decode-bound", "批量", "总吞吐上界（token/s）", (1, 2, 4, 8, 16, 32))
def sim_decode_bound(x):
    return 1000 * x / (10 + x)


# KV 缓存与调度

@case("kv-cache", "上下文长度", "缓存容量（MiB）", (128, 256, 512, 1024, 2048, 4096))
def sim_kv_cache(x):
    return 2 * 32 * 8 * 128 * 2 * x / 2 ** 20


@case("prefix", "公共开头长度", "可复用位置数", (15, 16, 35, 48, 70, 81))
def sim_prefix(x):
    return x // 16 * 16


@case("radix", "首个不同位置（从 1 开始）", "最长公共前缀长度", (1, 2, 4, 8, 12, 16))
def sim_radix(x):
    return x - 1


@case("lru", "两次访问间的不同其他块数", "无淘汰保留所需最小容量（块）", (0, 1, 2, 3, 4, 5))
def sim_lru(x):
    return x + 1


@case("paged", "序列长度", "物理块数", (1, 9, 17, 25, 33, 41))
def sim_paged(x):
    return math.ceil(x / 8)


@case("cow", "已写入位置数", "复制量（KiB）", (1, 2, 3, 4, 5, 6))
def sim_cow(x):
    return 96 * x


@case("tier", "有效带宽（GB/s）", "加载耗时（ms）", (5, 10, 16, 20, 25, 40))
def sim_tier(x):
    return 20 + 2000 / x


@case("batch", "可用解码槽位数", "长短请求并存轮数", (3, 5, 6, 7, 11, 16))
def sim_batch(x):
    return min(20, math.ceil(60 / (x - 1)))


@case("chunk", "每轮解码请求数", "剩余预填充预算（token）", (0, 32, 64, 128, 256, 512))
def sim_chunk(x):
    return 512 - x


@case("pd", "输入长度", "理想 P/D 卡数比", (500, 1000, 2000, 5000, 10000, 20000))
def sim_pd(x):
    return x / 10000 / (200 / 200)


@case("apc", "共享完整块数", "物理块总数", (0, 1, 2, 3, 4, 5))
def sim_apc(x):
    return x + 4 * (6 - x)


@case("slots", "槽位数", "每槽容量（token）", (1, 2, 4, 8, 16, 32))
def sim_slots(x):
    return 32768 // x


@case("cachegen", "压缩后大小（GB）", "净节省（ms）", (0.5, 1, 1.5, 2, 3, 3.5))
def sim_cachegen(x):
    return (4 - x) / 20 * 1000 - 40


@case("cacheblend", "重算比例（%）", "重算的位置数", (5, 10, 15, 20, 30, 50))
def sim_cacheblend(x):
    return 2000 * x / 100


@case("hicache", "及时补齐的连续页数", "可复用前缀长度", (0, 1, 2, 3, 4, 5))
def sim_hicache(x):
    return (2 + x) * 64


@case("locality", "本地命中占比（%）", "平均加载时间（ms）", (0, 20, 40, 60, 80, 100))
def sim_locality(x):
    return (x + 21 * (100 - x)) / 100


# 并行与通信

@case("parallel", "张量并行度", "独立数据副本数", (1, 2, 4, 8, 16, 32))
def sim_parallel(x):
    return 32 // x


@case("pipeline", "微批数", "理想利用率（%）", (1, 2, 3, 4, 5, 6))
def sim_pipeline(x):
    return 100 * x / (x + 3)


@case("zero", "分片数", "每卡常驻状态（GB）", (1, 2, 3, 4, 6, 8))
def sim_zero(x):
    return 96 / x


@case("collectives", "设备数", "全收集后每卡元素数", (1, 2, 3, 4, 5, 6))
def sim_collectives(x):
    return 128 * x


@case("ring", "参与卡数", "每卡发送量（MiB）", (2, 3, 4, 6, 8, 12))
def sim_ring(x):
    return 2 * (x - 1) * 96 / x


@case("tree", "设备数", "启动开销（μs）", (2, 4, 8, 16, 32, 64))
def sim_tree(x):
    return 2 * math.log2(x) * 2


@case("ecn", "队列长度（KiB）", "标记概率（%）", (100, 120, 140, 160, 180, 200))
def sim_ecn(x):
    return 20 * (x - 100) / 100


@case("rdma", "往返时间（μs）", "最小在途请求数", (2, 4, 6, 8, 10, 12))
def sim_rdma(x):
    return math.ceil(50000000000.0 * x / 1000000.0 / 65536)


@case("transfer", "线速（Gbit/s）", "传输时间（ms）", (25, 50, 100, 200, 400, 800))
def sim_transfer(x):
    return 3000 / (x / 8 * 0.8)


@case("dma", "设备链路（GB/s）", "传输下界（ms）", (5, 10, 15, 20, 30, 50))
def sim_dma(x):
    return 2000 / min(100, 40, x)


@case("storage", "权重分块数", "加载时间（ms）", (1, 2, 3, 4, 5, 6))
def sim_storage(x):
    return 3 + 2 + 3 * (x - 1)


# 评测与服务指标

@case("ppl", "平均损失（nat）", "困惑度", (0, 0.5, 1, 1.5, 2, 3))
def sim_ppl(x):
    return math.exp(x)


@case("pass-k", "抽取数 k", "至少一次通过概率", (1, 2, 3, 4, 5, 6))
def sim_pass_k(x):
    return 1 - math.comb(7, x) / math.comb(10, x)


@case("f1", "正确召回数", "F1 分数", (1, 2, 3, 4, 5, 6))
def sim_f1(x):
    return 2 * x / 18


@case("wilson", "独立题数", "95% 区间半宽", (10, 20, 50, 100, 200, 500))
def sim_wilson(x):
    return 1.96 / (2 * math.sqrt(x + 1.96 ** 2))


@case("bootstrap", "抽到正分差的次数", "重采样均值", (0, 1, 2, 3, 4, 5))
def sim_bootstrap(x):
    return (x - (6 - x)) / 6


@case("latency", "输出 token 数", "TPOT（ms）", (2, 3, 4, 5, 6, 7))
def sim_latency(x):
    return 600 / (x - 1)


@case("goodput", "同时达标请求数", "达标吞吐（请求/秒）", (30, 40, 50, 60, 70, 80))
def sim_goodput(x):
    return x / 10


@case("little", "到达率（请求/秒）", "平均在途请求数", (2, 4, 6, 8, 10, 12))
def sim_little(x):
    return 1.5 * x


@case("cost", "达标产量（百万 token）", "每百万有效 token 成本（元）", (1, 2, 3, 4, 5, 6))
def sim_cost(x):
    return 120 / x


@case("histogram", "慢请求耗时（ms）", "合并 P99（ms）", (20, 50, 100, 200, 500, 1000))
def sim_histogram(x):
    return sorted([10] * 980 + [x] * 20)[989]


@case("pue", "设施功率（kW）", "可部署整机数", (100, 125, 150, 175, 200, 250))
def sim_pue(x):
    return math.floor((x / 1.25 - 20) / 6)


def samples(key):
    axis, metric, inputs, fn = CASES[key]
    for x in inputs:
        result = round(fn(x), 8)
        yield str(x), format(result or 0, ".7g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chapter", nargs="?", choices=CASES)
    name = parser.parse_args().chapter
    for key in ([name] if name else CASES):
        print(key, *CASES[key][:2], sep=" | ")
        for row in samples(key):
            print(*row, sep=" | ")
