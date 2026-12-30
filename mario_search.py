"""离线从末次落地向前回溯。每一轮只接受更远的落地或过关。"""
from dataclasses import dataclass

from mario_env import make_stage


@dataclass
class Route:
    actions: list
    landings: list  # (完成动作数, x)，保留各个平台上的候选分支
    success: bool = False

    @property
    def score(self):
        return self.success, max((x for _, x in self.landings), default=0)


def advance(env, model, obs, actions, landings, forced, limit):
    actions, landings = actions.copy(), landings.copy()
    for t in range(limit):
        a = forced[t] if t < len(forced) else int(model.predict(obs, deterministic=True)[0].item())
        obs, _, done, info = env.step(a)
        actions.append(a)
        success = bool(info["flag_get"])
        if info["grounded"] or success:
            landings.append((len(actions), int(info["x_pos"])))
        if success:
            return Route(actions, landings, True)
        if done:
            break
    if not landings:
        return Route([], [])
    end, _ = max(landings, key=lambda point: point[1])
    return Route(actions[:end], [(t, x) for t, x in landings if t <= end])


def anchors(route, count=6):
    # 每隔至少两个决策步取一个候选，回退到上一跳之前也能重新探索。
    selected = []
    for t, x in reversed(route.landings):
        if not selected or selected[-1][0] - t >= 2:
            selected.append((t, x))
            if len(selected) == count:
                break
    return selected


def maneuvers():
    # SIMPLE_MOVEMENT: 3=右+B，4=右+A+B。松开 A 后才能再次起跳。
    for hold in (4, 8, 2, 6, 3):
        yield [4] * hold
    for gap in (9, 8, 7, 10, 11):
        for second in (8, 4):
            yield [4] * 4 + [3] * (gap - 4) + [4] * second
    for wait in ([3], [0], [6], [6, 6], [0] * 4):
        yield wait + [4] * 7


def improve(model, stage, route, horizon):
    best = route
    for t, x in anchors(route):
        # 单槽模拟器在新分支重新创建，避免把上一次备份当作关卡开头。
        env = make_stage(stage)
        try:
            obs = env.reset()
            prefix = route.actions[:t]
            for a in prefix:
                obs, _, done, info = env.step(a)
                if done:
                    raise ValueError("回退时轨迹提前终止")
            if not info["grounded"] or int(info["x_pos"]) != x:
                raise ValueError("无法复现分支起点")
            env.capture()
            history = [(i, p) for i, p in route.landings if i <= t]
            for forced in maneuvers():
                trial = advance(env, model, env.reset(), prefix, history, forced, horizon)
                if trial.score > best.score:
                    best = trial
                    print(f"[搜索] 从 x={x} 分支，落地 x={best.score[1]}，通关={best.success}", flush=True)
                    if best.success or best.score[1] >= route.score[1] + 128:
                        return best
        finally:
            env.close()
    return best


def auto_search(model, stage, horizon=45, rounds=1):
    if stage == "full" or rounds < 1 or horizon < 1:
        raise ValueError("自动搜索需要单关环境、正的轮数和搜索步数")
    env = make_stage(stage)
    try:
        baseline = advance(env, model, env.reset(), [], [], [], 2500)
    finally:
        env.close()
    if baseline.success:
        raise ValueError("原策略已经通关，请使用 --teacher-through 导出")
    route = baseline
    print(f"[基线] 最远落地 x={route.score[1]}", flush=True)
    for _ in range(rounds):
        candidate = improve(model, stage, route, horizon)
        if candidate.score <= route.score:
            break
        route = candidate
        if route.success:
            break
    if route.score <= baseline.score:
        raise ValueError("没有找到优于整局基线的路线，未写入示范")
    return route, baseline.score[1]
