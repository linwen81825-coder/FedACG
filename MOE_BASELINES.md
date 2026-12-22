# Switch Transformer 对比实验

在仓库根目录运行。第二个参数选择 GPU，第三个参数可用 cifar10、cifar100 或 tinyimagenet。数据须已放在 DATA_ROOT 下，默认 /home/lw/Project/dataset。

```bash
bash scripts/run_moe_baseline.sh fedmoe_da 0 cifar10
bash scripts/run_moe_baseline.sh fedvla 1 cifar10
bash scripts/run_moe_baseline.sh ddome 2 cifar10
bash scripts/run_moe_baseline.sh fedavg 0 cifar10
```

与 scripts/run_expert_semantic_bias.sh 的默认公共参数一致。100 个客户端，RATE=0.05（每轮 5 个），Dirichlet α=0.1，5 个本地 epoch，batch 50，学习率 0.01，衰减 0.995，AUX=0.01，SEED=0，ROUNDS=1000。沿用专家分类头和 token Top-2。对比组关闭 FedACG 前瞻、prox 和语义校正。每张 GPU 内串行执行，日志在 logs 下。示例为每轮 10 个客户端的两轮试跑。

```bash
RATE=0.1 ROUNDS=2 bash scripts/run_moe_baseline.sh fedvla 0 cifar100
```

## 方法边界

报告为 Switch 适配版。各方法沿用相同全局测试集，未实现原论文的完整网络、通信系统和个性化评估。它们涉及路由器或本地训练的变化，不能解释为只替换专家聚合的消融实验。

- [FedMoE-DA](https://arxiv.org/abs/2411.02115) 式 (5)–(11)。共享部分等权平均。客户端保留私有路由器及专家，首轮从相同初始化开始。每轮对当轮参与者按层拼接路由权重行，按余弦相似度取自身及最近的 P 个候选（含并列和同客户端候选），用温度 softmax 混合完整专家，包括分类头。允许跨专家编号。默认 P=5、温度 1，每轮重算以适应随机参与。用服务器模拟交换，未模拟周期性 P2P。全局测试和保存使用本轮私有路由器和混合后同编号专家的均值，均值不覆盖私有训练状态。检查点不包含私有状态，禁止恢复该方法。
- [FedVLA-EDA](https://arxiv.org/abs/2508.02190) 式 (7)–(9)。只统计成功优化步骤实际派发的 token 次数。每层计算客户端计数向量的余弦相似度矩阵，含对角线，按行和归一化。该层 MoE 路由器及全部专家使用同一组权重，全部为零时等权。其余参数等权。保留 Switch 路由和图像分类任务，未移植机器人策略、双门控或私有输入输出模块。
- [DDOME 子集适配](https://arxiv.org/abs/2306.08586) 每轮本地训练前额外遍历一遍本地训练集，按层累计现有路由器的 softmax 概率，每层选定 subset 个专家参与本地训练。默认 subset=2，因此每个 token 都使用客户端选定的两个专家，门控权重仍因 token 而异。只平均成功训练步骤中被调用过的专家副本，空集合保持原值。共享参数和路由器等权。全局测试解除子集限制。未使用预训练公共专家、锚点客户端、独立排序器或测试时个性化 Top-1。完整模型仍在本地，不能据此报告通信节省。

方法参数位于 configs/server/moe_baseline.yaml。可运行以下测试检查公式、私有状态、空专家和两轮小模型训练。

```bash
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_moe_baseline.py
```
