"""只使用现有策略推理和模拟器回放生成示范，不进行参数更新。"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch as th
from stable_baselines3 import PPO

from mario_env import make_stage, STAGES, RELAYS
from mario_search import auto_search
from my_wrapper import level_key


def choose(model, obs):
    return int(model.predict(obs, deterministic=True)[0].item())


def explore(env, model, forced, horizon):
    obs = env.reset()
    best = (False, 0)
    actions, end = [], 0
    for t in range(horizon):
        a = forced[t] if t < len(forced) else choose(model, obs)
        obs, _, done, info = env.step(a)
        actions.append(a)
        if info["grounded"] or info["flag_get"]:
            result = (bool(info["flag_get"]), int(info["x_pos"]))
            if result > best:
                best, end = result, len(actions)
        if done:
            break
    return best, actions[:end]


def search(model, stage, x, horizon):
    env = make_stage(stage)
    try:
        obs = env.reset()
        prefix = []
        for _ in range(2500):
            a = choose(model, obs)
            prefix.append(a)
            obs, _, done, info = env.step(a)
            if done:
                break
            if info["grounded"] and info["x_pos"] >= x:
                env.capture()
                break
        if done or not info["grounded"] or info["x_pos"] < x:
            raise ValueError("策略未到达指定落脚点，请调低 --x 或更换权重")
        print(f"分支起点 x={info['x_pos']}, y={info['y_pos']}, 已执行 {len(prefix)} 步")
        baseline, _ = explore(env, model, [], horizon)
        best = baseline
        # 只替换短前缀，余下动作交还给策略。先试跑跳，再试减速或推迟起跳。
        for wait in ([], [3], [0], [6], [3, 3]):
            for duration in (3, 4, 5, 2, 6):
                forced = wait + [4] * duration
                score, tail = explore(env, model, forced, horizon)
                if score > best:
                    best, winner, intervention = score, tail, len(forced)
        if best <= baseline:
            raise ValueError(f"未超过原策略 {baseline}，未写入示范。请调整 --x 或 --horizon")
        print(f"局部搜索，原策略 {baseline}，改进后 {best}")
        return prefix + winner, len(prefix), intervention, best
    finally:
        env.close()


def collect(model, stage, target):
    env = make_stage(stage)
    try:
        obs = env.reset()
        actions = []
        for _ in range(10000):
            a = choose(model, obs)
            obs, _, done, info = env.step(a)
            actions.append(a)
            if info["died"]:
                break
            if target in info["cleared"]:
                return actions, len(actions), 0, None
            if done:
                break
        raise ValueError(f"教师未能无损通过 {target}，未写入示范")
    finally:
        env.close()


def replay(stage, actions, start, duration, expected, target, out, model_path,
           model=None, baseline_x=None):
    # 从真正的关卡开头重新跑，决策前的四帧与对应动作成对写入。
    env = make_stage(stage)
    observations = []
    corrections = []
    try:
        obs = env.reset()
        for i, a in enumerate(actions):
            observations.append(obs)
            if model is not None and a != choose(model, obs):
                corrections.append(i)
            obs, _, done, info = env.step(a)
            if info["died"] or (done and i != len(actions) - 1):
                raise ValueError("回放提前结束，不保存")
        if expected is not None:
            # 接力过关后 x 已切换到下一关起点，按关卡校验。
            if stage in RELAYS and expected[0]:
                if not info["flag_get"] or level_key(info) != RELAYS[stage][1]:
                    raise ValueError(f"接力回放未能进入 {RELAYS[stage][1]}")
            elif (bool(info["flag_get"]), int(info["x_pos"])) != expected or not (
                    info["grounded"] or info["flag_get"]):
                raise ValueError("从头重放未复现改进，拒绝保存")
        elif target not in info["cleared"]:
            raise ValueError("未能复现教师通关")
        meta = dict(stage=stage, source=model_path, start=start, forced=duration,
                    end_level=level_key(info), end_x=int(info["x_pos"]), target=target)
        weights = np.ones(len(actions), np.float32)
        weights[start:start + duration] = 8.0
        if model is not None:
            if not corrections:
                raise ValueError("没有发现需要示范的动作差异")
            # 只提高与原策略决策不同的样本权重，避免把整段助跑全算成干预。
            weights[corrections] = 8.0
            meta.update(start=corrections[0], forced=len(corrections),
                        corrections=corrections, baseline_x=baseline_x,
                        success=bool(info["flag_get"]))
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("xb") as f:
            np.savez_compressed(f, obs=np.stack(observations),
                                actions=np.asarray(actions, np.int64),
                                weights=weights, metadata=json.dumps(meta))
        print(f"验证通过，已写入 {out}，共 {len(actions)} 个决策，{meta}")
    finally:
        env.close()


def play_demo(path, headless=False):
    """只重放存档内动作，逐步比对示范画面，不加载策略。"""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        images, actions = data["obs"], data["actions"]
    if not len(actions) or len(images) != len(actions):
        raise ValueError("示范长度无效")
    env = make_stage(meta["stage"])
    try:
        obs = env.reset()
        for t, action in enumerate(actions):
            if not np.array_equal(obs, images[t]):
                raise ValueError(f"第 {t+1} 步画面与示范不一致")
            obs, _, done, info = env.step(action)
            if info["died"] or (done and t + 1 != len(actions)):
                raise ValueError("示范提前结束")
            if not headless:
                env.render()
                time.sleep(0.055)
        if (int(info["x_pos"]) != meta["end_x"] or level_key(info) != meta["end_level"]
                or (meta.get("success") and not info["flag_get"])):
            raise ValueError("示范终点校验失败")
        print(f"[动作回放] {len(actions)} 步，关卡={level_key(info)}，x={info['x_pos']}，通关={info['flag_get']}")
        return info
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=(*STAGES, *RELAYS), default="1-3")
    p.add_argument("--model", default="models/1-3/best_model.zip")
    p.add_argument("--x", type=int, default=597)
    p.add_argument("--horizon", type=int, default=45)
    p.add_argument("--auto", action="store_true", help="自动定位末次落地并回溯搜索连续跳跃")
    p.add_argument("--rounds", type=int, default=1, help="自动搜索最多推进几次")
    p.add_argument("--teacher-through", choices=STAGES[:-1], help="导出教师无损通关轨迹，不做搜索")
    output = p.add_mutually_exclusive_group(required=True)
    output.add_argument("--out", type=Path)
    output.add_argument("--replay", type=Path, help="只回放 npz 示范，逐帧验证")
    p.add_argument("--headless", action="store_true", help="示范回放时不显示游戏窗口")
    args = p.parse_args()
    if args.replay:
        play_demo(args.replay, args.headless)
        return
    if args.out.exists():
        p.error("输出文件已存在，请更换文件名")
    if args.auto and args.teacher_through:
        p.error("自动搜索和教师导出不能同时启用")
    if args.stage == "full" and not args.teacher_through:
        p.error("局部搜索需要单关环境")
    source = RELAYS[args.stage][0] if args.stage in RELAYS else args.stage
    if args.teacher_through and source not in ("full", args.teacher_through):
        p.error("教师目标与环境不匹配")
    th.set_num_threads(1)
    model = PPO.load(args.model, device="cpu")
    if args.auto:
        route, baseline_x = auto_search(model, args.stage, args.horizon, args.rounds)
        replay(args.stage, route.actions, 0, 0, route.score, None, args.out,
               args.model, model=model, baseline_x=baseline_x)
        return
    if args.teacher_through:
        result = collect(model, args.stage, args.teacher_through)
    else:
        result = search(model, args.stage, args.x, args.horizon)
    replay(args.stage, *result, args.teacher_through, args.out, args.model)


if __name__ == "__main__":
    main()
