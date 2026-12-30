"""每次 PPO 采样前做少量 BC 更新，避免在同一批 rollout 中途改变策略。"""
import json

import numpy as np
import torch as th
from stable_baselines3.common.callbacks import BaseCallback


def sampling_probs(base, confidence, hard_mix):
    """文件内分布。base 已归一化，confidence 是当前策略分给示范动作的概率。"""
    p = np.asarray(confidence, dtype=np.float64)
    if p.shape != base.shape or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("示范动作概率异常")
    difficulty = (1.0 - p) ** 2
    total = difficulty.sum()
    if total < 1e-12 or not hard_mix:
        return base.copy()
    return (1 - hard_mix) * base + hard_mix * difficulty / total


def inputs(model, images, actions):
    x = th.as_tensor(images, device=model.device).permute(0, 3, 1, 2)
    y = th.as_tensor(actions, device=model.device)
    return x, y


class Demonstrations:
    def __init__(self, paths, seed, hard_mix=0.0, probe_step=0):
        if not 0 <= hard_mix < 1 or probe_step < 0:
            raise ValueError("需要 0 <= hard_mix < 1，probe_step >= 0")
        self.hard_mix = hard_mix
        self.probe_step = probe_step
        self.rng = np.random.default_rng(seed)
        self.sets = []
        self.probs = []
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                obs, actions, weights = data["obs"], data["actions"], data["weights"]
                meta = json.loads(str(data["metadata"]))
            n = len(actions)
            if (not n or obs.shape != (n, 84, 84, 4) or obs.dtype != np.uint8
                    or actions.shape != (n,) or actions.dtype != np.int64
                    or actions.min() < 0 or actions.max() >= 7
                    or weights.shape != (n,) or not np.isfinite(weights).all()
                    or weights.min() <= 0):
                raise ValueError(f"示范格式不兼容: {path}")
            if probe_step > n:
                raise ValueError(f"第 {probe_step} 步超出示范长度 {n}: {path}")
            print(f"[示范] {path}  样本数={n}  终点={meta.get('end_x')}  困难采样比例={hard_mix}")
            weights = weights.astype(np.float64)
            base = weights / weights.sum()
            self.sets.append((obs, actions, base))
            self.probs.append(base.copy())

    @th.no_grad()
    def refresh(self, model):
        """分块打分，单独更新采样分布。BC 梯度不会经过难度评分。"""
        policy = model.policy
        was_training = policy.training
        policy.set_training_mode(False)
        metrics = {}
        try:
            for i, (obs, actions, base) in enumerate(self.sets):
                scores = []
                for j in range(0, len(actions), 128):
                    x, y = inputs(model, obs[j:j+128], actions[j:j+128])
                    scores.append(policy.get_distribution(x).log_prob(y).exp())
                p = th.cat(scores).cpu().numpy()
                self.probs[i] = sampling_probs(base, p, self.hard_mix)
                metrics[f"bc/demo{i}_mean_prob"] = float(p.mean())
                if self.probe_step:
                    k = self.probe_step - 1
                    metrics[f"bc/demo{i}_action_prob"] = float(p[k])
                    metrics[f"bc/demo{i}_base_prob"] = float(base[k]) / len(self.sets)
                    metrics[f"bc/demo{i}_sample_prob"] = float(self.probs[i][k]) / len(self.sets)
        finally:
            policy.set_training_mode(was_training)
        return metrics

    def loss(self, model, batch=64):
        # 每个文件等权，避免短跳跃示范被整关轨迹淹没。
        images, labels = [], []
        for i in self.rng.integers(len(self.sets), size=batch):
            obs, actions, _ = self.sets[i]
            j = self.rng.choice(len(actions), p=self.probs[i])
            images.append(obs[j])
            labels.append(actions[j])
        x, y = inputs(model, np.stack(images), np.asarray(labels))
        return -model.policy.get_distribution(x).log_prob(y).mean()


class ImitationCallback(BaseCallback):
    def __init__(self, demos, warmup, steps, lr):
        super().__init__()
        self.demos, self.warmup, self.steps, self.lr = demos, warmup, steps, lr

    def _on_rollout_start(self):
        n = self.warmup if self.model.num_timesteps == 0 else self.steps
        if n == 0:
            return
        model = self.model
        policy = model.policy
        policy.set_training_mode(True)
        opt = policy.optimizer
        old_lr = [group["lr"] for group in opt.param_groups]
        # 复用 PPO 的 Adam 状态，更新后恢复各参数组的学习率。
        try:
            for group in opt.param_groups:
                group["lr"] = self.lr * max(0., 1 - model.num_timesteps / model._total_timesteps)
            for update in range(n):
                # 每批 PPO 采样前重算，较长的 BC 预热每 5 次更新刷新一次。
                if update % 5 == 0 and (self.demos.hard_mix or self.demos.probe_step):
                    for key, value in self.demos.refresh(model).items():
                        self.logger.record(key, value)
                loss = self.demos.loss(model)
                opt.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(policy.parameters(), model.max_grad_norm)
                opt.step()
            self.logger.record("train/bc_loss", loss.item())
        finally:
            for group, lr in zip(opt.param_groups, old_lr):
                group["lr"] = lr
            policy.set_training_mode(False)

    def _on_step(self):
        return True
