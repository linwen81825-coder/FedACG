# Switch 上的四种联邦 MoE 对比方法

四组均使用本分支原有的 Switch、SGD、交叉熵和负载均衡辅助损失。四组不使用 FedACG 的服务器动量、前瞻、近端损失或语义修正。启动脚本保留原来的方法名，改用 `server=ExpertCompare client=SwitchCompare`。Equal 仍使用原来的 `server=FedACG client=ACG`。新实验名以 `Switch_compare_` 开头，旧结果保留在 `Switch_ACG_` 下。

## 参数如何更新

| 方法 | 主干与门控 | 专家与适配范围 |
|---|---|---|
| [FedMoE-DA](https://arxiv.org/abs/2411.02115) | 主干和独立于专家的共享分类头按参与客户端等权平均。每个客户端保留自己的 Router。 | 按式 8–11 在同一层按 Router 行余弦相似度进行跨编号专家融合。每个客户端保存各自的结果。每轮重算，默认近邻数 2、温度 1，保留并列项。由服务器模拟 P2P。 |
| [FedVLA](https://arxiv.org/abs/2508.02190) | Patch Embedding、CLS、位置编码、末端归一化与分类头留在客户端。每个 Block 的 Attention、归一化、Router 和专家使用同一组 EDA 权重。 | 按式 7–9 对成功优化步的路由次数向量计算余弦相似度，行和归一化。可选的注意力专家与 FFN 专家计数拼接。保留 Switch Top-2，省略机器人任务的双门控与输入处理。 |
| [DDOME](https://proceedings.neurips.cc/paper_files/paper/2025/hash/03bb44eceb94537ee2e2f00a8dca60b1-Abstract-Conference.html) | 可训练主干、共享分类头和 Router 使用仓库的等权 FedAvg。 | 按实际派发记录平均每个专家的参与者，空闲专家保留原值。全员激活时等价于等权 FedAvg。沿用从头训练的 Switch，无额外冻结公共模型、锚点客户端或整客户端子集筛选。 |
| [Fed-MoE，IJCAI 2025](https://www.ijcai.org/proceedings/2025/610) | 同构 Switch 的共享主干和共享分类头取等权平均。客户端冻结 Router。服务器用预留集对 Router 做一步 SGD，最小化分类交叉熵加门控熵，默认 server.entropy=0.01，server.gate_lr 跟随初始本地学习率。 | 按式 3–6 计算逐图软路由均值 Q 和客户端真类概率 P，对 QᵀP/B 按客户端做 softmax。同编号专家按相关性加权，默认新值占 server.mix=0.5。这是参数插值，无 FedACG 历史动量。未增设完整单专家客户端、独立主专家、混合系数学习和个性化回传。 |

这些方法均是固定 Switch 结构的适配版。开启 model.expert_classifier 时，FedVLA 将专家内的分类头也留在客户端，其他方法按所属专家更新。

## 评测与检查点

FedMoE-DA 和 FedVLA 在下发前恢复客户端私有参数，缺席时保持不变，首次参与前使用初始值。私有参数由模拟器按客户端 ID 保存。两组记录 Personalized Test Accuracy。按 seed 随机打乱测试索引，再轮流分给所有客户端，每张图只评一次，按样本汇总。分组不依赖标签，也不模拟训练集的标签偏斜。该指标衡量各个性化模型在统一测试分布下的表现。请与 DDOME、Fed-MoE、Equal 的单全局模型 Test Accuracy 区分报告。

个性化检查点额外包含 private 字典，尤其 FedMoE-DA 需要保存每个客户端的专家。恢复时使用同一方法、模型、客户端数、划分、预留数和 seed。仅加载 model_state_dict 无法还原个性化结果。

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
