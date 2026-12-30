## 简介

基于stablebaseline3强化学习框架和gym-super-mario-bros马里奥游戏包，使用PPO算法, 训练马里奥通关。

本项目是按照b站主播【算法路飞】的教程 https://www.bilibili.com/video/BV1CERYY3EjA/?p=2&share_source=copy_web&vd_source=dbb60edcfbcee053b3e3e7aa16ec24be 完成的项目，但实际代码和教程中的略有不同。

在原本的框架基础上，修改了奖励函数机制，调整了超参数，目前500w步的训练可以通关第一关。

## 第一大关训练与评估

在项目根目录运行，使用原有 RL_mario 环境和本地权重。旧的 `train_model.py` 仍用于从头训练。新流程用 `train_twice.py`，支持 1-1 至 1-4、完整游戏 full 和多关卡 mixed。

### 从真实入口训练 1-4 城堡

`relay4` 用完整游戏依次回放 `models/demos/first-two.npz` 和 `models/demos/relay-1-3.npz`。每个进程仅在初始化时执行这 1250 步。首次进入 1-4 后保存模拟器、四帧观测和进度状态，每次丢命结束本局。只有进入 2-1 才算成功。接力评估和独立 1-4 评估分别记录。

首轮从 1-3 接力模型 `models/relay/20261230-213637-827007/best_model.zip` 开始，使用本地 206 步城堡示范。先检查，正式训练时去掉末尾的 `--check`。训练结果单独写入 `models/relay4/<时间戳>/`。

```powershell
python train_twice.py --stage relay4 --demo models/demos/relay-1-4.npz --bc-warmup 100 --bc-hard-mix 0.75 --landing-share 0.8 --lr-start 0.00005 --lr-end 0.00001 --timesteps 300000 --eval-freq 10000 --n-eval-episodes 3 --patience 10 --check
```

第 0 步分别记录初始模型（`baseline`）和 BC 预热后（`bc_warmup`）的表现。排名依次比较无延迟接力成功次数、全部接力成功次数、接力中 1-4 最远安全坐标之和、单独 1-4 成功次数。三个评估起手的延迟是 0、1、2 个决策。固定入口的结果只适用于该路线。

训练后，从起点实时验证三个模型的接力。此命令不使用示范或读档，去掉 `--headless` 可观看。把路径中的时间戳替换为本轮输出目录名。

```powershell
$checkpoint = 'models/relay4/替换为实验时间戳/best_model.zip'
python train_twice.py --stage relay4 --eval --resume $checkpoint --lead-model models/full/best_model.zip --third-model models/relay/20261230-213637-827007/best_model.zip --headless
```

#### 离线示范验证与搜索

`models/` 由 Git 忽略。仅有前三关动作文件和本地 1-3 接力权重时，可在项目根目录运行以下 Python 片段重建城堡示范。下列动作来自分段搜索，仅用于离线生成训练数据。输出文件必须不存在，回放需通过实际进入 2-1 的校验。

```python
from pathlib import Path
import torch
from stable_baselines3 import PPO
from mario_demo import replay

torch.set_num_threads(1)
path = "models/relay/20261230-213637-827007/best_model.zip"
model = PPO.load(path, device="cpu")
# 每组为连续向右跑的决策数和紧接着按住向右跑跳的决策数。
runs = [(18, 4), (11, 6), (3, 6), (48, 6), (6, 6), (8, 6), (23, 6), (4, 6), (28, 6)]
actions = [a for run, jump in runs for a in [3]*run + [4]*jump] + [3]*5
replay("relay4", actions, 0, 0, (True, 2261), None,
       Path("models/demos/relay-1-4.npz"), path, model=model, baseline_x=117)
```

第一条命令逐帧验证示范。第二条可选命令另行搜索候选路线，尝试不同起跳点、连续跳、等待和后退。搜索可能只找到部分路线，检查输出中的 `success` 和 `end_level`。

```powershell
python mario_demo.py --replay models/demos/relay-1-4.npz --headless
python mario_demo.py --stage relay4 --model models/relay/20261230-213637-827007/best_model.zip --auto --horizon 60 --rounds 12 --out models/demos/castle-candidate.npz
```

### 从 1-2 真实切关状态练习 1-3

`relay` 使用完整游戏。每个进程初始化时从 1-1 回放 `models/demos/first-two.npz` 的 1011 步动作，检查无损顺序进入 1-3 后保存模拟器状态、四帧画面和奖励起点。每次重试直接恢复，第一次掉命即结束，实际进入 1-4 才算成功。前两关只用于重建入口，不参与梯度更新。当前固定入口对应 `models/full/best_model.zip` 的无延迟路线。

默认从 `models/1-3/20261230-161152-292662/best_model.zip` 微调。以下检查仅做前向计算，去掉末尾的 `--check` 才会训练。

```powershell
python train_twice.py --stage relay --demo models/demos/relay-1-3.npz --bc-hard-mix 0.75 --landing-share 0.8 --lr-start 0.00003 --lr-end 0.000005 --timesteps 150000 --eval-freq 10000 --n-eval-episodes 3 --patience 8 --check
```

每轮在接力入口和独立 1-3 分别测试延迟 0、1、2 个决策的表现。接力排名依次比较无延迟进入 1-4 的次数、全部接力成功次数、接力的 1-3 安全进度总和、独立 1-3 成功次数。最佳权重和记录写入 `models/relay/<时间戳>/`。单个入口的延迟测试不能代表不同前两关路线的成功率。

训练后可先从存档评估，再由两个模型从 1-1 实时接力。第二条评估命令不使用示范或中途读档。去掉 `--headless` 可以观看。

```powershell
$checkpoint = 'models/relay/替换为实验时间戳/best_model.zip'
python train_twice.py --stage relay --eval --resume $checkpoint --episodes 3 --headless
python train_twice.py --stage relay --eval --resume $checkpoint --lead-model models/full/best_model.zip --headless
```

需要重新生成接力示范时，使用以下命令。输出文件必须是新文件。示范回放只验证动作序列，策略表现以 `--eval` 为准。

```powershell
python mario_demo.py --stage relay --model models/1-3/20261230-161152-292662/best_model.zip --auto --horizon 60 --rounds 10 --out models/demos/relay-1-3.npz
python mario_demo.py --replay models/demos/relay-1-3.npz --headless
```

### 1-3 第三轮实验：单份完整示范与困难采样

用第二轮最佳权重和 239 步完整示范。以下命令只检查输入，正式训练时去掉末尾的 `--check`。

```powershell
python train_twice.py --stage 1-3 --resume models/1-3/20261228-231019-559258/best_model.zip --demo models/demos/1-3-route.npz --bc-hard-mix 0.75 --bc-probe-step 119 --probe-x 1292 --landing-share 0.8 --timesteps 300000 --eval-freq 25000 --n-eval-episodes 3 --patience 8 --check
```

行为克隆（BC）按画面预测示范动作。对示范第 $i$ 步，令 $p_i=\pi_\theta(a_i^*|s_i)$，单样本交叉熵为 $-\log p_i$。每次有放回地抽 64 个样本，取损失均值。预热默认更新 20 次，之后每批 PPO 采样前再做一次 BC 更新。

困难采样先计算原文件内的抽样概率 $b_i=w_i/\sum_j w_j$，再计算难度 $h_i=(1-p_i)^2$。设置 `--bc-hard-mix` 为 $\lambda$ 后，文件内的抽样概率为

$$
q_i=(1-\lambda)b_i+\lambda\frac{h_i}{\sum_j h_j}.
$$

默认 $\lambda=0$ 保留原采样方式。推荐试验值 0.75，剩下的 25% 仍按文件权重采样。总难度接近零时回退到原权重。多文件仍先等概率选文件。每批 PPO 采样前重新评分，BC 预热中每 5 次更新刷新一次。评分不参与反向传播。损失不再乘难度，也不做重要性校正，因此会更重视当前学得不好的动作。

`--bc-probe-step 119` 只监测示范第 119 步，不修改权重。TensorBoard 的 `bc/demo0_action_prob` 表示模型对示范动作的预测概率，`bc/demo0_base_prob` 和 `bc/demo0_sample_prob` 分别记录原始和实际抽样概率。`--probe-x 1292` 记录自主评估中该坐标附近的跳跃概率。第 119 步需要先松开 A，判断结果时重点看 `eval/1-3/1-3_landed_1480` 和通关率。

如需比较困难采样的效果，保持相同的起点权重、完整示范、种子和其他超参数，仅将 `--bc-hard-mix` 改为 0。执行 `python -m unittest -v test_mario_bc test_mario_pipeline` 可以检查评分刷新与游戏回放。

### 1-3 第二轮准备

第一轮最佳权重在 `models/1-3/20261227-021224-879964/best_model.zip`。它在固定起点最远落到 x=1160。离线搜索从 x=1040 重新起跳，在 x=1136 开始第二跳。单轮生成的 `1-3-jump2.npz` 终点为 x=1304。多轮搜索生成的 `1-3-route.npz` 共 239 步，最后在 x=2425 举旗。两份文件均已生成，完整轨迹包含第二份局部轨迹。以下回放使用记录的按键，检验策略自主表现请使用 `train_twice.py --eval`。

```powershell
python mario_demo.py --replay models/demos/1-3-route.npz
```

加 `--headless` 可关闭窗口。已在开局延迟 0 至 9 个决策步的情况下分别重放同一序列，10 次均举旗。这项检查不能代表策略通关率。

第二轮训练配置检查如下。3 个文件等概率采样，保留两个局部示范以加强前半程。每次评估分别测试起手延迟 0、1、2 步，记录越过两个难点后落地的比例和真实通关率。

```powershell
python train_twice.py --stage 1-3 --resume models/1-3/20261227-021224-879964/best_model.zip --demo models/demos/1-3-jump.npz --demo models/demos/1-3-jump2.npz --demo models/demos/1-3-route.npz --probe-x 1040 --landing-share 0.8 --timesteps 300000 --eval-freq 25000 --n-eval-episodes 3 --patience 8 --check
```

确认训练时才移除末尾的 `--check`。训练过程不会自动调用搜索，评估不会注入示范动作。TensorBoard 中 `eval/1-3/1-3_landed_1292` 为至少在 x=1292 落地或已通关的局数占比。

如需重新搜索，请给输出文件使用新名称。默认 `--auto` 只推进一轮，`--rounds 10` 最多连续推进十轮。每轮从上次最远落地附近回退，试不同的起跳时机、按住 A 的时长和连续跳跃组合，找到新落点后继续探索。无改进时停止，已有进展但还未举旗时保存局部结果。只有从开头重新验证通过的轨迹才会写入文件。

```powershell
python mario_demo.py --stage 1-3 --model models/1-3/20261227-021224-879964/best_model.zip --auto --out models/demos/1-3-jump2.npz
python mario_demo.py --stage 1-3 --model models/1-3/20261227-021224-879964/best_model.zip --auto --rounds 10 --out models/demos/1-3-route.npz
```

### 只检查或回放

```powershell
conda activate RL_mario
python train_twice.py --stage 1-3 --demo models/demos/1-3-jump.npz --landing-share 0.8 --patience 8 --check
python train_twice.py --stage 1-3 --eval --headless
python test_model.py --headless
python -m unittest -v test_mario_pipeline
```

- `--check` 只加载权重、检查向量环境和示范、执行前向计算，不更新参数。去掉 `--check` 且不加 `--eval` 就会训练。
- `--eval` 使用确定性策略。去掉 `--headless` 观看游戏，`--show-x` 打印坐标。第一局从零延迟开始，额外的 `--episodes N` 按 1 到 N−1 个 NOOP 步依次延迟。训练期间用 `--n-eval-episodes` 设置相同的评估方式。每步对应 4 个游戏帧。
- `test_model.py` 默认回放 `models/full/best_model.zip`。新实验请传入 `--resume` 指定具体 zip。完整游戏只有按顺序经过 1-1、1-2、1-3、1-4 并进入 2-1 才算成功。
- `x` 是各关最远横坐标，`safe` 是落地或过关时确认的进度。用 `--probe-x 597` 记录 1-3 指定位置附近的跳跃概率。死亡位置在自动重生时可能是重生前最后可见坐标。

### 离线生成示范

本机已有下列两个文件，模型和示范都在 Git 忽略的 `models/` 中。需要重建时使用下列命令，已有文件不会被覆盖。

```powershell
python mario_demo.py --stage 1-3 --model models/1-3/best_model.zip --x 597 --out models/demos/1-3-jump.npz
python mario_demo.py --stage full --model models/full/best_model.zip --teacher-through 1-2 --out models/demos/first-two.npz
```

局部搜索从策略首次到达指定坐标及其右侧的落地状态分支，比较不同助跑和按跳时长，默认观察后续 45 步。仅保存能超过原策略最远落地进度且从开头重放成功的轨迹。新卡点可改 `--model`、`--x`、`--horizon` 和输出文件。教师模式要求到目标关卡结束都没有损失生命。示范只用于训练，评估时不注入动作。

### 正式训练命令

以下命令会更新参数。首轮建议使用已有 1-3 权重做 30 万步实验，保留从关卡起点出发的四个环境。

```powershell
python train_twice.py --stage 1-3 --resume models/1-3/best_model.zip --demo models/demos/1-3-jump.npz --landing-share 0.8 --timesteps 300000 --eval-freq 25000 --patience 8
```

- `--landing-share 0.8` 将每像素 0.1 分拆为即时 0.02、落地补 0.08。默认 0 保持原进度奖励。评估始终使用统一的原进度奖励和 0.01 时间惩罚。
- 传入 `--demo` 时，第一次采样前做 20 次行为克隆更新，后续每批 PPO 采样前做 1 次，学习率从 3e-5 线性衰减。可用 `--bc-warmup`、`--bc-steps`、`--bc-lr` 调整。多个示范文件等概率抽样，局部干预动作的采样权重为普通动作的 8 倍。去掉所有 `--demo` 即关闭 BC。
- 可选单关检查点 `--start-x 489 --frontier-prob 0.75` 会让 4 个环境中的 3 个从首次达到要求的落地点和当时的帧栈重启。注意存档保留惯性。随机起手、检查点与 RND 默认关闭。RND 网络和归一化统计不随 PPO 权重续载。
- 每次训练写入独立的 `models/<stage>/<时间戳>/`，内含 config.json、eval.jsonl、best_model.zip、final.zip 和 checkpoints。TensorBoard 日志在 `logs/<stage>/<时间戳>/`。默认起点仍为旧权重，后续续训、评估请显式指定新模型。
- 训练开始先评估基线。选模依次比较完整游戏通关数、完整游戏过关总数、总通关数、无损通关数、累计安全进度。连续 8 次未改善时上述命令会早停，默认 `--patience 0` 关闭。PPO 以整批采样为单位，最终步数可能略超预算。

验证单关后可以混合采样。下面以 PowerShell 手动指定已验证的权重，`--mix` 每一项对应一个 worker，允许重复关卡。mixed 评估会额外回放完整游戏。

```powershell
$checkpoint = 'models/1-3/替换为实验时间戳/best_model.zip'
python train_twice.py --stage mixed --mix 1-1,1-2,1-3,1-3 --resume $checkpoint --demo models/demos/first-two.npz --demo models/demos/1-3-jump.npz --check
python train_twice.py --stage 1-4 --resume $checkpoint --check
python train_twice.py --stage mixed --mix full,full,1-3,1-4 --resume $checkpoint --check
```


## 初次安装与原始训练方法

1、环境（Python 3.8.8）

```
conda create -n RL_mario python=3.8 -y
conda activate RL_mario
```

2、依赖

```python
pip install torch  # 我选择的是torch-2.2.2+cu121-cp38-cp38-win_amd64.whl，建议选择合适的torch版本下载到本地，再进行安装
# 有3个要单独安装的旧版本库
pip install setuptools==65.5.0
pip install wheel==0.38.4
pip install pip==20.2.4
# 完整下载依赖
pip install -r requirements.txt
```

3、训练

```
python train_model.py
```

4、查看训练曲线

```
tensorboard --logdir logs
```

5、测试效果

```
python test_model.py
```
