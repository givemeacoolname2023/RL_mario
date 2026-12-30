"""只使用策略推理。统计每关进度，完整游戏以顺序进入 2-1 为成功条件。"""
import json
import time
from collections import Counter

import numpy as np
import torch as th
from stable_baselines3.common.callbacks import BaseCallback

from mario_env import make_stage, STAGES, RELAYS
from my_wrapper import level_key


def episode(env, model, stage, noop=0, render=False, delay=0, show_x=False,
            probe_x=597, max_steps=12000, lead=None, third=None):
    if (third is not None) != (stage == "relay4" and lead is not None):
        raise ValueError("从 1-1 实时接力至 2-1 需要前两关和 1-3 两份策略")
    obs = env.reset()
    source = RELAYS[stage][0] if stage in RELAYS else stage
    initial = "1-1" if stage == "full" or lead is not None else source
    if stage in RELAYS:
        expected = list(RELAYS[stage])
        if lead is not None:
            expected = list(STAGES[:STAGES.index(source)]) + expected
    waiting = noop
    reached, cleared, deaths, probes = [initial], [], [], []
    positions, safe = {}, {}
    total = 0.
    previous = None
    for step in range(1, max_steps + 1):
        if lead is not None and source not in reached:
            actor = third if reached[-1] == "1-3" else lead
            action = int(actor.predict(obs, deterministic=True)[0].item())
        elif waiting:
            action = 0
            waiting -= 1
        else:
            action = int(model.predict(obs, deterministic=True)[0].item())
            if (previous and level_key(previous) == "1-3" and previous["grounded"]
                    and abs(int(previous["x_pos"]) - probe_x) <= 6):
                with th.no_grad():
                    tensor = model.policy.obs_to_tensor(obs)[0]
                    p = model.policy.get_distribution(tensor).distribution.probs[0]
                    probes.append(dict(x=int(previous["x_pos"]), action=action,
                                       jump_prob=float(p[[2, 4, 5]].sum())))
        obs, reward, done, info = env.step(action)
        total += reward
        level = level_key(info)
        x = int(info["x_pos"])
        if level not in reached:
            reached.append(level)
        positions[level] = max(x, positions.get(level, 0))
        safe[level] = max(int(info["safe_x"]), safe.get(level, 0))
        for key in info["cleared"]:
            if key not in cleared:
                cleared.append(key)
        if info["died"]:
            deaths.append([level, info["death_x"]])
        previous = info
        if show_x:
            print(f"{step:5} {level} x={x} y={info['y_pos']} safe={safe[level]} action={action}")
        if render:
            env.render()
            time.sleep(delay)
        success = (level == "2-1" and reached[:5] == list(STAGES[:4]) + ["2-1"]
                   if stage == "full" else stage in cleared)
        if stage in RELAYS:
            success = reached == expected and level == expected[-1] and not deaths
            done = done or bool(deaths) or level != reached[-1] or reached != expected[:len(reached)]
        if success or done or level == "2-1":
            break
    return dict(stage=stage, noop=noop, success=success, flawless=success and not deaths,
                reached=reached, cleared=cleared, deaths=deaths, x=positions, safe=safe,
                steps=step, reward=round(total, 4), probes=probes)


def evaluate(model, stages, count=1, lead=None, relay_env=None, **options):
    rows = []
    for stage in dict.fromkeys(stages):
        if lead is not None and stage not in RELAYS:
            raise ValueError("实时接力仅适用于 relay 或 relay4")
        env = relay_env if stage in RELAYS and relay_env is not None and lead is None else make_stage(
            "full" if lead is not None else stage)
        try:
            # 第一局无延迟，额外的评估局用同一组固定延迟，保证跨轮可比。
            for noop in range(count):
                rows.append(episode(env, model, stage, noop, lead=lead, **options))
        finally:
            if env is not relay_env:
                env.close()
    return rows


def summary(rows):
    metrics = {}
    for mode in sorted(set(r["stage"] for r in rows)):
        group = [r for r in rows if r["stage"] == mode]
        for field in ("success", "flawless", "steps", "reward"):
            metrics[f"{mode}/{field}"] = float(np.mean([r[field] for r in group]))
        for stage in (STAGES[:4] if mode == "full" or mode in RELAYS else [mode]):
            for field in ("cleared", "reached"):
                metrics[f"{mode}/{stage}_{field}"] = float(np.mean([stage in r[field] for r in group]))
            for field in ("x", "safe"):
                metrics[f"{mode}/{stage}_{field}"] = float(np.mean([r[field].get(stage, 0) for r in group]))
        if mode == "relay4":
            metrics["relay4/2-1_reached"] = float(np.mean(["2-1" in r["reached"] for r in group]))
        if mode in ("1-3", "full", "relay"):
            # 统一按最远落地统计。成功举旗也视为已越过检查位置。
            for mark in (808, 1160, 1292, 1480, 1900, 2100):
                passed = [r["safe"].get("1-3", 0) >= mark or "1-3" in r["cleared"]
                          for r in group]
                metrics[f"{mode}/1-3_landed_{mark}"] = float(np.mean(passed))
        ps = [q["jump_prob"] for r in group for q in r["probes"]]
        if ps:
            metrics[f"{mode}/jump_prob"] = float(np.mean(ps))
    return metrics


def rank(rows):
    relay = [r for r in rows if r["stage"] in RELAYS]
    if relay:
        source = RELAYS[relay[0]["stage"]][0]
        # 首要目标是接手后立即过关，再比较延迟下的表现和单关保留情况。
        return (sum(r["success"] for r in relay if r["noop"] == 0),
                sum(r["success"] for r in relay),
                sum(r["safe"].get(source, 0) for r in relay),
                sum(r["success"] for r in rows if r["stage"] == source))
    # 优先完整通关、顺序进度和独立通关，最后才比较安全落地距离。
    full = [r for r in rows if r["stage"] == "full"]
    return (sum(r["success"] for r in full),
            sum(len(r["cleared"]) for r in full),
            sum(r["success"] for r in rows),
            sum(r["flawless"] for r in rows),
            sum(sum(r["safe"].values()) for r in rows))


class ProgressEval(BaseCallback):
    def __init__(self, path, stages, args):
        super().__init__()
        self.path, self.stages, self.args = path, stages, args
        self.best, self.stale, self.last_eval = None, 0, -1
        self.next_eval = args.eval_freq
        self.deaths = Counter()
        self.relay_env = None

    def measure(self, phase="ppo"):
        rows = evaluate(self.model, self.stages, self.args.n_eval_episodes,
                        probe_x=self.args.probe_x, relay_env=self.relay_env)
        scores = summary(rows)
        for k, v in scores.items():
            self.logger.record("eval/" + k, v)
        key = rank(rows)
        if self.best is None or key > self.best:
            self.best, self.stale = key, 0
            self.model.save(self.path / "best_model")
        elif phase == "ppo":
            self.stale += 1
        self.last_eval = self.model.num_timesteps
        entry = dict(steps=self.last_eval, phase=phase, rank=key, scores=scores, episodes=rows,
                     rollout_deaths=dict(self.deaths), stale=self.stale)
        with (self.path / "eval.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps(entry), file=f)
        self.deaths.clear()
        print(f"[评估] 阶段={phase} 步数={self.last_eval} 排名={key} 连续未改善={self.stale}")
        if "relay" in self.stages:
            print(f"[接力] 无延迟进入 1-4={bool(key[0])} 所有起手成功={scores['relay/success']:.0%} "
                  f"1-3 平均落地 x={scores['relay/1-3_safe']:.1f}")
        if "relay4" in self.stages:
            print(f"[城堡接力] 无延迟进入 2-1={bool(key[0])} 接力成功={scores['relay4/success']:.0%} "
                  f"1-4 平均落地 x={scores['relay4/1-4_safe']:.1f} 独立通关={scores['1-4/success']:.0%}")
        if "1-3" in self.stages:
            print(f"[1-3] 平均落地 x={scores['1-3/1-3_safe']:.1f} "
                  f"到达 x≥808 {scores['1-3/1-3_landed_808']:.0%} "
                  f"到达 x≥1292 {scores['1-3/1-3_landed_1292']:.0%} "
                  f"通关 {scores['1-3/success']:.0%}")

    def _on_training_start(self):
        for stage in self.stages:
            if stage in RELAYS:
                self.relay_env = make_stage(stage)
                break
        self.measure("baseline")

    def _on_rollout_start(self):
        # 回调顺序保证 BC 预热已完成，此时尚未采集第一个 PPO rollout。
        if ("relay4" in self.stages and self.model.num_timesteps == 0
                and self.args.demo and self.args.bc_warmup):
            self.measure("bc_warmup")

    def close(self):
        if self.relay_env is not None:
            self.relay_env.close()
            self.relay_env = None

    def _on_step(self):
        for info in self.locals["infos"]:
            if info["died"]:
                self.deaths[f"{level_key(info)}@{info['death_x'] // 25 * 25}"] += 1
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.args.eval_freq
            self.measure()
            if self.args.patience and self.stale >= self.args.patience:
                print("[早停] 连续评估未改善")
                return False
        return True

    def _on_training_end(self):
        if self.model.num_timesteps != self.last_eval:
            self.measure()
