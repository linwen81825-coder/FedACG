
# Communication-Efficient Federated Learning with Accelerated Client Gradient


<p align="center">
    <a href="https://cvpr.thecvf.com/virtual/2024/poster/31583"><img src="https://img.shields.io/badge/-CVPR%202024-4D6B54"></a>
    <a href="https://arxiv.org/abs/2201.03172"><img src="https://img.shields.io/badge/arXiv-2201.03172-b31c1c"></a>
    <a href="http://cvlab.snu.ac.kr/research/FedACG/"><img src="https://img.shields.io/badge/Project-Website-blue"></a>

[//]: # (  <a href="https://github.com/CVMI-Lab/SlotCon/blob/master/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg"></a>)
</p>
<p align="center">
	Official pytorch implementation of Communication-Efficient Federated Learning <br>with Accelerated Client Gradient (CVPR 2024)<br>
  By
  <a href="https://geehokim.github.io./">Geeho Kim</a>*, 
  <a href="https://jinkyu032.vercel.app/">Jinkyu Kim</a>*, and 
  <a href="https://cv.snu.ac.kr/index.php/bhhan/">Bohyung Han</a>
  (* equal contribution).
    
</p>


<center>
<img src="assets/teaser.png" alt="teaser" width="1000"/>
</center>

Federated learning often suffers from slow and unstable convergence due to the heterogeneous characteristics of participating client datasets.
Such a tendency is aggravated when the client participation ratio is low since the information collected from the clients has large variations.
To address this challenge, we propose a simple but effective federated learning framework, which improves the consistency across clients and facilitates the convergence of the server model.
This is achieved by making the server broadcast a global model with a lookahead gradient.
This strategy enables the proposed approach to convey the projected global update information to participants effectively without additional client memory and extra communication costs.
We also regularize local updates by aligning each client with the overshot global model to reduce bias and improve the stability of our algorithm.
We provide the theoretical convergence rate of our algorithm and demonstrate remarkable performance gains in terms of accuracy and communication efficiency compared to the state-of-the-art methods, especially with low client participation rates.

## 🌈 News 
**[2024. 06. 15]** 🚀 We have added the code for the existing algorithms: FedDyn, FedLC, FedMLB, FedNTD and FedDecorr.

**[2024. 06. 14]** 🛗 We now can perform FL training in parallel and have released the code for the existing algorithms: FedAvg, FedProx, FedAvgM, and FedAdam. 

**[2024. 04. 29]** ☀️ We are thrilled to present our official PyTorch implementation for FedACG.


## 🏃 Running

   ### Dependencies
   We tested the codes in the following environments but other versions may also be compatible
   
   - CUDA 11.3
   - Python 3.7
   - PyTorch 1.11.0
   - Torchvision 0.12.0
   - [hydra-core](https://hydra.cc/) 1.3.2
   ~~~
   conda env create -f FedACG_environment.yaml -n FedACG
   conda activate fedACG
   ~~~
   
   ### Datasets
   
   1. Download three generic object recognition datasets:
      
      * [CIFAR-10/100](https://pytorch.org/vision/stable/datasets.html)
      * [Tiny-ImageNet](https://www.kaggle.com/c/tiny-imagenet)
   
   2. Extract the tgz or zip file into `./data/`

### Client data generation

- We have provided {i.i.d, dir0.3, dir0.6} data splits for {100, 500} clients in the `./client_data/` directory.
- You can simulate diverse non-i.i.d. FL settings by adjusting the total number of total clients (`trainer.num_clients`), the degree of data heterogeneity (`split.alpha`), and the participation rates (`trainer.participation_rate`).
   
   
### FedACG training
   
   **CIFAR-100, 100 clients, Dirichlet (0.3) split, 5% participation:**
   ~~~
   CUDA_VISIBLE_DEVICES=0 python federated_train.py server=FedACG client=ACG exp_name=FedACG dataset=cifar100 trainer.num_clients=100 split.alpha=0.3 trainer.participation_rate=0.05 batch_size=50 wandb=True trainer.local_lr_decay=0.995 
   ~~~

   **CIFAR-100, 500 clients, Dirichlet (0.3) split, 2% participation:**
   ~~~
   CUDA_VISIBLE_DEVICES=0 python federated_train.py server=FedACG client=ACG exp_name=FedACG dataset=cifar100 trainer.num_clients=500 split.alpha=0.3 trainer.participation_rate=0.02 batch_size=10 wandb=True trainer.local_lr_decay=0.995 
   ~~~

   **Tiny-ImageNet, 100 clients, Dirichlet (0.3) split, 5% participation:**
   ~~~
   CUDA_VISIBLE_DEVICES=0 python federated_train.py server=FedACG client=ACG exp_name=FedACG dataset=tinyimagenet trainer.num_clients=100 split.alpha=0.3 trainer.participation_rate=0.05 batch_size=100 wandb=True
   ~~~

   **Tiny-ImageNet, 500 clients, Dirichlet (0.3) split, 2% participation:**
   ~~~
   CUDA_VISIBLE_DEVICES=0 python federated_train.py server=FedACG client=ACG exp_name=FedACG dataset=tinyimagenet trainer.num_clients=500 split.alpha=0.3 trainer.participation_rate=0.02 batch_size=20 wandb=True
   ~~~
   
   ### Parallel training
   
   We use multiprocessing in Pytorch. To train 5 clients for each training round with 3 GPUs:
   
   **CIFAR-100, 100 clients, Dirichlet (0.3) split, 5% participation:**
   ~~~
   CUDA_VISIBLE_DEVICES=0,1,2 python federated_train.py multiprocessing=True main_gpu=0 server=FedACG client=ACG exp_name=FedACG dataset=cifar100 trainer.num_clients=100 split.alpha=0.3 trainer.participation_rate=0.05 wandb=True trainer.local_lr_decay=0.995
   ~~~


### Other methods training

[//]: # (   We also provide code to run FedAvg, FedProx, FedAdam, FedAvgM, FedDyn, FedDecorr, FedLC, FedNTD, FedMLB algorithms.)
   We also provide code to run FedAvg, FedProx, FedAdam, FedAvgM, FedDyn, FedLC, FedMLB, FedNTD, FedDecorr algorithms. <br>

   **CIFAR-100, 100 clients, Dirichlet (0.3) split, 5% participation:**

 - **FedAvg** -- [Communication-Efficient Learning of Deep Networks from Decentralized Data](https://arxiv.org/abs/1602.05629), in *AISTATS*, 2017.
    ~~~
    python federated_train.py client=base server=base exp_name=FedAvg dataset=cifar100 trainer.num_clients=100 split.alpha=0.3 trainer.participation_rate=0.05 batch_size=50 wandb=True 
    ~~~
 - **FedProx** -- [Federated Optimization in Heterogeneous Networks](https://arxiv.org/abs/1602.05629), in *MLSys*, 2020.
    ~~~
    python federated_train.py client=Prox server=base exp_name=FedProx dataset=cifar100 trainer.num_clients=100 split.alpha=0.3 trainer.participation_rate=0.05 batch_size=50 wandb=True
    ~~~
 - **FedAdam** -- [Adaptive Federated Optimization](https://arxiv.org/pdf/2003.00295), in *ICLR*, 2021.
    ~~~
    python federated_train.py client=base server=FedAdam exp_name=FedAdam dataset=cifar100 trainer.num_clients=100 split.alpha=0.3 trainer.participation_rate=0.05 batch_size=50 wandb=True trainer.global_lr=0.01
    ~~~
 - **FedAvgM** -- [Measuring the Effects of Non-Identical Data Distribution for Federated Visual Classification](https://arxiv.org/abs/1602.05629), in *ArXiv*, 2019.
    ~~~
    python federated_train.py client=base server=FedAvgM exp_name=FedAvgM dataset=cifar100 trainer.num_clients=100 split.alpha=0.3 trainer.participation_rate=0.05 batch_size=50 wandb=True
    ~~~

 - **FedDyn** -- [Federated Learning Based on Dynamic Regularization](https://openreview.net/forum?id=B7v4QMR6Z9w), in *ICLR*, 2021.
    ~~~
    python federated_train.py client=Dyn server=FedDyn exp_name=FedDyn dataset=cifar100 trainer.num_clients=100 split.alpha=0.3 trainer.participation_rate=0.05 batch_size=50 wandb=True 
    ~~~

- **FedLC** -- [Federated Learning with Label Distribution Skew via Logits Calibration](https://arxiv.org/abs/2209.00189), in *ICML*, 2022.
    ~~~
    python federated_train.py client=LC server=base exp_name=FedLC dataset=cifar100 trainer.num_clients=100 split.alpha=0.3 trainer.participation_rate=0.05 batch_size=50 wandb=True 
    ~~~

- **FedMLB** -- [Multi-Level Branched Regularization for Federated Learning](https://arxiv.org/abs/2207.06936), in, *ICML*, 2022.
    ~~~
    python federated_train.py client=MLB server=base exp_name=FedMLB dataset=cifar100 trainer.num_clients=100 split.alpha=0.3 trainer.participation_rate=0.05 batch_size=50 wandb=True model=resnet18_MLB
    ~~~

- **FedNTD** -- [Preservation of the Global Knowledge by Not-True Distillation in Federated Learning](https://arxiv.org/abs/2106.03097), in *NeurIPS*, 2022.
    ~~~
    python federated_train.py client=NTD server=base exp_name=FedNTD dataset=cifar100 trainer.num_clients=100 split.alpha=0.3 trainer.participation_rate=0.05 batch_size=50 wandb=True 
    ~~~

- **FedDecorr** -- [Towards Understanding and Mitigating Dimensional Collapse in Heterogeneous Federated Learning](https://arxiv.org/abs/2210.00226), in *ICLR*, 2023.
    ~~~
    python federated_train.py client=Decorr server=base exp_name=FedDecorr dataset=cifar100 trainer.num_clients=100 split.alpha=0.3 trainer.participation_rate=0.05 batch_size=50 wandb=True 
    ~~~
 

## Active-expert FedACG (Switch Transformer)

The default `server.expert_aggregation=equal` retains the original FedACG.
Use `server.expert_aggregation=active server.expert_momentum_mode=fixed`
to aggregate each expert over only the clients that dispatched tokens to it
during at least one successful local optimizer step. Expert identities include
the MoE layer name (including optional attention-output MoE) and expert index;
all FFN/projection/classifier tensors of the same expert share its client cohort.
Routing frequency itself does not weight clients.

For an active expert, average the returned expert parameters and the
lookahead-relative deltas over that cohort, then update its momentum as in
FedACG. If the cohort is empty, restore its pre-lookahead parameters and
retain its previous momentum unchanged. The shared parameters, including
routers, follow the original FedACG over all selected clients. The fixed beta
defaults to the shared beta (0.85); no adaptive beta is used.

Run an otherwise identical paired experiment (GPU IDs are optional):

```bash
bash scripts/run_expert_active_fedacg.sh equal 0
bash scripts/run_expert_active_fedacg.sh active 1
```

The script uses the same settings as the fixed-expert-beta experiment.
The cohort summary is logged every 50 rounds (and the first/last round).
If all selected clients activate every expert, both methods are equivalent.
Start both experiments from scratch: the original checkpoint format saves
model weights but does not restore server momentum.

## Switch-Base-8 image variants (Top-2)

The default scratch model uses Plan B with width 384, FFN size 1536 and
six 64-dimensional attention heads. It retains 12 encoder layers, six MoE
layers and eight experts per MoE layer. For CIFAR-10 this gives 70,854,346
parameters. Append `model.scratch_width=768` to reproduce the original
283,266,442-parameter model. Pretrained runs use the checkpoint dimensions.
Start new runs for Plan B. Width-768 checkpoints are incompatible with it.
Use distinct experiment names when calling federated_train.py directly.

Install `pip install transformers==4.48.3` alongside the project dependencies
(tested with PyTorch 2.6). Use the existing CIFAR input pipeline:

```bash
# One round, two clients, one local epoch
bash scripts/run_switch_base8_vision.sh equal 0 trainer.global_rounds=1 trainer.local_epochs=1 trainer.participation_rate=0.02
# Full runs, choose one
bash scripts/run_switch_base8_vision.sh equal 0
bash scripts/run_switch_base8_vision.sh active 0
```

The default is training from scratch (model.pretrained=False, load_model_path=False).
No Hugging Face download is needed. Set DATA_ROOT to the CIFAR directory
(default ./data). For optional transfer learning append model.pretrained=True
and optionally set SWITCH_CHECKPOINT to a local google/switch-base-8 directory.
Extra Hydra overrides follow the GPU ID. Use a distinct exp_name for saved runs.
The example keeps 100 clients, 5% participation and alpha=0.1, with train/eval
batches of 8/16. These are starting settings, not tuned hyperparameters.
Full training is memory intensive. Clients are instantiated on demand,
but each participant still adds a model and a delta to server RAM.

In transfer mode only the text-pretrained encoder is transferred. A new 4x4 RGB patch projection,
learned 2D position grid and linear head are trained with the backbone.
All patches are mean-pooled. Each sparse layer has a router and eight FFNs, dispatches each patch to two experts without capacity dropping,
and normalizes the selected logits with softmax. The original vision model
remains available as model=switch_transformer. No text tokenizer is required.

## 📝 Citation 

If you use this code in a publication, please cite our paper.

```
@inproceedings{kim2024communication,
  author = {Kim, Geeho and Kim, Jinkyu and Han, Bohyung},
  title = {Communication-Efficient Federated Learning with Accelerated Client Gradient},
  booktitle = {CVPR},
  year = {2024},
 }
 ```
