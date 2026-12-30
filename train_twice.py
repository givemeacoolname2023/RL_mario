"""第一大关 PPO 训练。--check 只验证环境和输入，--eval 只做策略回放。"""
import argparse
import json
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import torch as th
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.utils import get_linear_fn
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnvWrapper, VecMonitor

from mario_bc import Demonstrations, ImitationCallback
from mario_env import make_stage, STAGES, RELAYS, PREFIXES
from mario_eval import ProgressEval, evaluate, summary

DEFAULTS = {
    "1-1": "models/full/best_model.zip",
    "1-2": "best_model/best_model.zip",
    "1-3": "models/1-3/best_model.zip",
    "1-4": "models/1-3/best_model.zip",
    "full": "models/full/best_model.zip",
    "mixed": "models/full/best_model.zip",
    "relay": "models/1-3/20261230-161152-292662/best_model.zip",
    "relay4": "models/relay/20261230-213637-827007/best_model.zip",
}

# RND 仅用于训练，评估始终使用外部奖励。


class RNDNet(nn.Module):
    """把 (C, 84, 84) 的帧栈压成 128 维特征。输入是 CHW。"""

    def __init__(self, in_channels=4, out_dim=128):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(),
            nn.Flatten(),
        )
        with th.no_grad():
            n_flat = self.cnn(th.zeros(1, in_channels, 84, 84)).shape[1]
        self.fc = nn.Sequential(nn.Linear(n_flat, out_dim), nn.ReLU())

    def forward(self, x):
        return self.fc(self.cnn(x))


class RunningMeanStd:
    """滑动均值/方差, 用来归一化内在奖励(论文强调必须归一化)。"""

    def __init__(self, eps=1e-4):
        self.mean = 0.0
        self.var = 1.0
        self.count = eps

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        b_mean, b_var, b_count = float(x.mean()), float(x.var()), x.size
        delta = b_mean - self.mean
        tot = self.count + b_count
        self.mean += delta * b_count / tot
        m2 = self.var * self.count + b_var * b_count + delta ** 2 * self.count * b_count / tot
        self.var = m2 / tot
        self.count = tot


class RNDReward(VecEnvWrapper):
    """在 VecEnv 层把内在奖励加到 extrinsic reward 上。

    必须放在这里而不是环境 wrapper 里: 环境 wrapper 跑在 SubprocVecEnv 的
    子进程里, 没法方便地维护神经网络和优化器。
    """

    def __init__(self, venv, beta=0.01, lr=1e-3, update_every=4,
                 buf_size=256, batch=32):
        super().__init__(venv)
        in_ch = venv.observation_space.shape[-1]      # channels_order="last"
        self.device = th.device("cuda" if th.cuda.is_available() else "cpu")
        self.target = RNDNet(in_ch).to(self.device)
        for p in self.target.parameters():
            p.requires_grad_(False)                   # 目标网络冻结, 否则两边一起变
        self.predictor = RNDNet(in_ch).to(self.device)
        self.opt = th.optim.Adam(self.predictor.parameters(), lr=lr)
        self.beta = beta
        self.ret_rms = RunningMeanStd()
        self.int_return = np.zeros(venv.num_envs, dtype=np.float64)
        self.buf, self.buf_size, self.batch = [], buf_size, batch
        self.update_every, self._t = update_every, 0

    def _prep(self, obs):
        x = th.as_tensor(np.asarray(obs), device=self.device).float()
        return x.permute(0, 3, 1, 2) / 255.0          # NHWC -> NCHW

    def reset(self):
        # 内在回报按 episode 累积, 换局要清零(但预测网络不回滚, 去过就是去过)
        self.int_return[:] = 0.0
        return self.venv.reset()

    def step_wait(self):
        obs, rew, dones, infos = self.venv.step_wait()
        # VecEnv 在 done 时已自动重置，取最后一帧计算新奇度。
        frames = obs.copy()
        for i in np.flatnonzero(dones):
            frames[i] = infos[i]["terminal_observation"]
        x = self._prep(frames)
        with th.no_grad():
            target_f = self.target(x)
        err = ((target_f - self.predictor(x)) ** 2).mean(dim=1).detach()

        # 每步都反传太慢, 攒一小批隔几步更新一次
        self.buf.append(x.detach())
        if len(self.buf) > self.buf_size:
            self.buf.pop(0)
        self._t += 1
        if self._t % self.update_every == 0 and len(self.buf) >= self.batch:
            batch = th.cat(self.buf[-self.batch:], dim=0)
            with th.no_grad():
                tb = self.target(batch)
            loss = ((tb - self.predictor(batch)) ** 2).mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()

        intr = err.cpu().numpy().astype(np.float64)
        # 按"内在回报"的滑动标准差归一化: 否则早期爆表、后期归零, beta 没法固定
        self.int_return += intr
        self.ret_rms.update(self.int_return)
        norm = intr / np.sqrt(self.ret_rms.var + 1e-8)
        rew = rew + self.beta * norm
        self.int_return[np.asarray(dones, dtype=bool)] = 0.0
        for i, info in enumerate(infos):
            info["rnd_intrinsic"] = float(intr[i])
        return obs, rew, dones, infos



def build_vec_env(args):
    factories = []
    for i, stage in enumerate(args.stages):
        frontier = args.start_x if i / len(args.stages) < args.frontier_prob else 0
        factories.append(partial(make_stage, stage, args.time_penalty, args.death_penalty,
                                 args.landing_share, frontier, args.random_noop, args.seed + i))
    env = DummyVecEnv(factories) if len(factories) == 1 else SubprocVecEnv(factories)
    env = VecMonitor(env)
    if args.rnd_beta:
        env = RNDReward(env, beta=args.rnd_beta, lr=args.rnd_lr)
    return env


def build_model(args, env, log=None):
    options = dict(learning_rate=get_linear_fn(args.lr_start, args.lr_end, 0.8),
                   gamma=args.gamma, ent_coef=args.ent_coef, seed=args.seed,
                   tensorboard_log=log, verbose=1, device=args.device)
    if args.resume:
        # SB3 1.6.0 需要在创建 rollout_buffer 前覆盖原来的 n_envs 与 gamma。
        return PPO.load(args.resume, env=env, n_envs=env.num_envs, **options)
    return PPO("CnnPolicy", env, n_steps=1024, batch_size=256, n_epochs=4, **options)


def check_inputs(model, demos, args):
    # 不调用 learn、反向传播或 optimizer.step，RND 也不采样更新。
    env = model.get_env()
    model.policy.set_training_mode(False)
    with th.no_grad():
        obs = env.reset()
        actions, _ = model.predict(obs, deterministic=True)
        if obs.shape != (len(args.stages), 4, 84, 84) or not np.isfinite(obs).all():
            raise ValueError(f"观测异常 {obs.shape}")
        if model.rollout_buffer.n_envs != len(args.stages):
            raise ValueError("rollout_buffer 与环境数不匹配")
        if not args.rnd_beta:
            _, reward, _, infos = env.step(actions)
            if not np.isfinite(reward).all() or not all("safe_x" in i for i in infos):
                raise ValueError("奖励或进度信息错误")
        if demos:
            if demos.hard_mix or demos.probe_step:
                for key, value in demos.refresh(model).items():
                    print(f"[检查] {key}={value:.6%}")
            loss = demos.loss(model)
            if not th.isfinite(loss):
                raise ValueError("BC 前向计算异常")
            print(f"[检查] BC 前向损失={loss.item():.4f}")
    print(f"[检查通过] {args.stages} 输入={obs.shape} 动作={actions} 未启动训练")


def run(args):
    demos = (Demonstrations(args.demo, args.seed, args.bc_hard_mix, args.bc_probe_step)
             if args.demo else None)
    env = build_vec_env(args)
    progress = None
    try:
        if args.check:
            check_inputs(build_model(args, env), demos, args)
            return
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        folder = Path("models") / args.stage / run_id
        log = Path("logs") / args.stage / run_id
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
        print(f"[训练] {args.stages} 起点={args.resume} 输出={folder}")
        model = build_model(args, env, str(log))
        targets = list(dict.fromkeys(args.stages))
        if args.stage in RELAYS:
            targets.append(RELAYS[args.stage][0])
        if args.stage == "mixed" and "full" not in targets:
            targets.append("full")
        progress = ProgressEval(folder, targets, args)
        callbacks = [progress,
                     CheckpointCallback(save_freq=max(1, args.save_freq // env.num_envs),
                                        save_path=str(folder / "checkpoints"),
                                        name_prefix=args.stage)]
        if demos:
            callbacks.insert(0, ImitationCallback(demos, args.bc_warmup, args.bc_steps, args.bc_lr))
        model.learn(total_timesteps=int(args.timesteps), callback=callbacks,
                    tb_log_name="PPO", reset_num_timesteps=True)
        model.save(folder / "final")
    finally:
        if progress is not None:
            progress.close()
        env.close()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="只做输入检查和前向计算")
    mode.add_argument("--eval", action="store_true", help="只使用已有权重评估")
    p.add_argument("--stage", choices=list(DEFAULTS), default="1-2")
    p.add_argument("--lead-model", help="接力评估时从 1-1 实时控制前两关")
    p.add_argument("--third-model", help="relay4 实时评估时控制 1-3 的策略")
    p.add_argument("--mix", default="1-1,1-2,1-3,1-3", help="mixed 模式下每个 worker 的环境")
    resume = p.add_mutually_exclusive_group()
    resume.add_argument("--resume")
    resume.add_argument("--no-resume", action="store_true")
    p.add_argument("--timesteps", type=float, default=300000)
    p.add_argument("--n-envs", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--lr-start", type=float, default=1e-4)
    p.add_argument("--lr-end", type=float, default=1e-5)
    p.add_argument("--ent-coef", type=float, default=0.015)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--time-penalty", type=float, default=0.01)
    p.add_argument("--death-penalty", type=float, default=15.)
    p.add_argument("--landing-share", type=float, default=0., help="落地结算比例，0 保留原进度奖励")
    p.add_argument("--random-noop", type=int, default=0)
    p.add_argument("--start-x", type=int, default=0)
    p.add_argument("--frontier-prob", type=float, default=0.)
    p.add_argument("--rnd-beta", type=float, default=0.)
    p.add_argument("--rnd-lr", type=float, default=1e-3)
    p.add_argument("--demo", action="append", default=[], help="可重复传入多个 npz 文件")
    p.add_argument("--bc-warmup", type=int, default=20, help="首次采样前的 BC 更新次数")
    p.add_argument("--bc-steps", type=int, default=1, help="后续每批 PPO 采样前的 BC 更新次数")
    p.add_argument("--bc-lr", type=float, default=3e-5)
    p.add_argument("--bc-hard-mix", type=float, default=0.,
                   help="困难采样比例 [0,1)，0 使用原示范权重，建议实验值 0.75")
    p.add_argument("--bc-probe-step", type=int, default=0,
                   help="记录示范第几步的动作和采样概率，从 1 开始，0 关闭")
    p.add_argument("--eval-freq", type=int, default=25000)
    p.add_argument("--save-freq", type=int, default=100000)
    p.add_argument("--patience", type=int, default=0, help="连续多少次评估未改善后早停，0 关闭")
    p.add_argument("--n-eval-episodes", type=int, default=1, help="训练中评估局数，起手延迟依次为 0,1,...")
    p.add_argument("--episodes", type=int, default=1, help="单独回放局数，起手延迟依次为 0,1,...")
    p.add_argument("--probe-x", type=int, default=597)
    p.add_argument("--show-x", action="store_true")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--delay", type=float, default=0.05)
    a = p.parse_args(argv)
    if a.lead_model and not (a.eval and a.stage in RELAYS and Path(a.lead_model).is_file()):
        p.error("--lead-model 需要已有权重且仅支持 relay 或 relay4 的 --eval")
    if bool(a.third_model) != bool(a.stage == "relay4" and a.lead_model):
        p.error("relay4 实时评估须同时指定 --lead-model 和 --third-model")
    if a.third_model and not Path(a.third_model).is_file():
        p.error(f"找不到 1-3 权重 {a.third_model}")
    if a.stage in RELAYS and not a.lead_model:
        for path in PREFIXES[a.stage]:
            if not path.is_file():
                p.error(f"缺少接力示范 {path}")
        a.prefix = str(PREFIXES[a.stage][0])
        if a.stage == "relay4":
            a.third_prefix = str(PREFIXES[a.stage][1])
    if not 0 <= a.bc_hard_mix < 1 or a.bc_probe_step < 0:
        p.error("--bc-hard-mix 需要在 [0,1) 内，--bc-probe-step 不能为负")
    if (a.bc_hard_mix or a.bc_probe_step) and (not a.demo or a.eval):
        p.error("困难采样和示范探针需要 --demo，且仅用于训练或 --check")
    if a.stage == "mixed":
        a.stages = [s.strip() for s in a.mix.split(",")]
        if not all(s in STAGES for s in a.stages) or a.n_envs not in (None, len(a.stages)):
            p.error("--mix 必须每个 worker 对应一个合法关卡")
        a.n_envs = len(a.stages)
    else:
        if a.n_envs is None:
            a.n_envs = 4
        a.stages = [a.stage] * a.n_envs
    if min(a.n_envs, a.eval_freq, a.save_freq, a.n_eval_episodes, a.episodes, a.timesteps) < 1:
        p.error("环境数、步数、评估次数和间隔必须为正")
    if min(a.patience, a.random_noop, a.start_x, a.bc_warmup, a.bc_steps, a.rnd_beta) < 0:
        p.error("步数和奖励权重不能为负")
    if not (0 <= a.landing_share <= 1 and 0 <= a.frontier_prob <= 1 and 0 < a.gamma <= 1):
        p.error("请检查落地比例、检查点比例和 gamma")
    if bool(a.start_x) != bool(a.frontier_prob) or (a.start_x and a.stage in ("mixed", "full", *RELAYS)):
        p.error("检查点仅用于单关，请同时指定 --start-x 和 --frontier-prob")
    if a.eval and a.no_resume:
        p.error("评估需要已有权重")
    if not a.no_resume and not a.resume:
        old = Path("models") / a.stage / "best_model.zip"
        a.resume = str(old) if a.eval and old.exists() else DEFAULTS[a.stage]
    if a.resume and not Path(a.resume).is_file():
        p.error(f"找不到权重 {a.resume}，请指定 --resume 或 --no-resume")
    return a


def main(argv=None):
    args = parse_args(argv)
    th.set_num_threads(1)
    if args.eval:
        print(f"[评估] {args.resume}")
        model = PPO.load(args.resume, device=args.device)
        lead = PPO.load(args.lead_model, device=args.device) if args.lead_model else None
        third = PPO.load(args.third_model, device=args.device) if args.third_model else None
        stages = args.stages + (["full"] if args.stage == "mixed" else [])
        rows = evaluate(model, stages, args.episodes, lead=lead, third=third, render=not args.headless,
                        delay=args.delay, show_x=args.show_x, probe_x=args.probe_x)
        for row in rows:
            print(json.dumps(row))
        print(json.dumps(summary(rows), indent=2))
    else:
        run(args)


if __name__ == "__main__":
    main()
