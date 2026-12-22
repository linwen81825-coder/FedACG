# Switch + FedACG 专家聚合对照

从 `switch-transformer-cifar10-top2` 的 `6fa79ad` 接入。以下是四种**专家聚合适配版**。论文表格建议写 “FedACG + … (aggregation only)”。所有组使用同一个全局模型，保持 Switch Top-2、client=ACG、近端损失、辅助损失、学习率和共享参数的 FedACG 更新。普通分类头和 router 属于共享参数。开启专家分类头时，其参数随所属专家聚合。专家更新以发送的前瞻模型为基准，同一增量用于模型和动量。

| 参数 | 移植的规则 | 适配范围 |
|---|---|---|
| fedmoe_da | [FedMoE-DA](https://arxiv.org/abs/2411.02115) 式 8–11。同一 MoE 层内将所有参与客户端的 router 权重行作为代理，按余弦相似度选择自身和近邻，保留阈值并列项，按温度 softmax 混合专家参数。 | 每轮重算，允许跨编号混合。再将各客户端相同编号的个性化结果平均，得到单一全局专家。没有私有 router、跨轮矩阵缓存或 P2P。默认 server.neighbors=2、server.temperature=1.0。 |
| fedvla | [FedVLA](https://arxiv.org/abs/2508.02190) 式 7–9。按层统计成功优化步的 token 派发次数，计算客户端计数向量余弦矩阵，对行和归一化。 | 同层各专家采用相同客户端权重。全零时等权。保留原路由和分类任务，省略双门控、个性化头和机器人模块。 |
| ddome | [DDOME](https://proceedings.neurips.cc/paper_files/paper/2025/hash/03bb44eceb94537ee2e2f00a8dca60b1-Abstract-Conference.html) 算法 1 的专家参与者平均。 | 使用实际接收过 token 的客户端集合，复用 Active。全轮空闲时保留前瞻前的参数和历史动量。未引入预训练公共专家、锚点客户端及客户端级子集筛选。全员激活时与 Equal 等价。 |
| fed_moe | [Fed-MoE，IJCAI 2025](https://www.ijcai.org/proceedings/2025/610) 式 3–6。计算发送模型各层逐样本的平均 token 软路由概率 Q 和本地模型的真类概率 P。对 QᵀP/B 按客户端做 softmax，再将同编号专家的加权结果与发送参数线性插值，默认新参数占 server.mix=0.5。 | 每轮用固定参考集做一次聚合，增加一次全局模型和每个参与模型的参考集前向。省略独立主专家、门控内循环训练和个性化回传。 |
| equal | 原始 FedACG 等权聚合 | 与上述四组共用同一预留划分。 |

## 运行

在仓库根目录、原 fedacg 环境执行。默认沿用《命令.md》中的 CIFAR-10 设置，100 客户端、每轮 5 个、α=0.1、1000 轮、本地 5 epoch、batch 50、lr 0.01、衰减 0.995、辅助损失 0.01、seed 0。下面顺序执行，任一失败即停止。

```bash
export DATA_ROOT=/home/lw/Project/dataset
for m in fedmoe_da fedvla ddome fed_moe equal; do
  CUDA_VISIBLE_DEVICES=0 bash scripts/run_expert_compare.sh "$m" || break
done
```

单独试跑两轮，每轮 10 客户端可用以下命令。DATASET 可选 cifar10、cifar100、tinyimagenet。用不同 TAG 区分超参数，防止同名日志与检查点被覆盖。

```bash
TAG=smoke SEED=0 DATASET=cifar10 bash scripts/run_expert_compare.sh fed_moe trainer.global_rounds=2 trainer.participation_rate=0.1
```

以已有客户端划分为基础，所有组按 seed 从训练索引并集中无放回预留 128 条，从所有客户端删除这些索引，原划分文件保持不变。只有 fed_moe 读取这些样本的标签，使用确定性评测变换，未使用测试样本。该方法假定服务器可以访问带标签的参考数据。模拟环境之外应先确认这些数据可供服务器使用。

**重新跑 Proposed 时**，在原来的 server=FedACG 命令后追加 `+server.reserve_size=128`，使用相同的划分文件和 seed。原实验默认不预留。若只比较无需参考集的方法，可给这些适配组统一传 `server.reserve_size=0`。勿将旧的全量训练结果与预留组直接比较。若同时开启多组训练，先确保共享的客户端划分文件已经生成。

```bash
OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
```
