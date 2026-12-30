"""所有新训练、回放、示范共用的环境。"""
import json
from pathlib import Path

import gym
import gym_super_mario_bros
import numpy as np
from gym.wrappers import GrayScaleObservation, ResizeObservation
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace

from my_wrapper import MarioRewardWrapper, SkipFrameWrapper, level_key

STAGES = ("1-1", "1-2", "1-3", "1-4", "full")
RELAY_PREFIX = Path("models/demos/first-two.npz")


def prepare_relay(env):
    """用现有无损动作重建 full 的真实入口，模拟器存档只在本进程有效。"""
    with np.load(RELAY_PREFIX, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        actions = data["actions"]
    if (meta.get("stage") != "full" or meta.get("target") != "1-2"
            or actions.ndim != 1 or not actions.size or actions.dtype.kind not in "iu"
            or actions.min() < 0 or actions.max() >= env.action_space.n):
        raise ValueError(f"前两关示范格式错误: {RELAY_PREFIX}")
    env.reset()
    visited = ["1-1"]
    for t, action in enumerate(actions, 1):
        _, _, done, info = env.step(action)
        level = level_key(info)
        if done or info["died"] or (level == "1-3" and t != len(actions)):
            raise ValueError(f"前两关示范在第 {t} 步异常，未保存入口")
        if level != visited[-1]:
            visited.append(level)
    if visited != ["1-1", "1-2", "1-3"] or info["x_pos"] != 40 or not info["grounded"]:
        raise ValueError("未能无损顺序进入 1-3 起点，请重新生成 first-two.npz")
    env.relay = True
    env.capture()


class MarioStack(gym.Wrapper):
    """每个 worker 自己堆帧，方便与单槽模拟器存档同步恢复。"""

    def __init__(self, env, start_x=0, random_noop=0, seed=0, full=False):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(0, 255, (84, 84, 4), dtype=np.uint8)
        self.start_x = start_x
        self.random_noop = random_noop
        self.rng = np.random.default_rng(seed)
        self.saved_stack = None
        self.full = full
        self.relay = False

    def capture(self):
        self.unwrapped._backup()
        self.saved_stack = self.stack.copy()
        if self.relay:
            self.env.save_progress()

    def reset(self):
        frame = self.env.reset()
        if self.saved_stack is None:
            self.stack = np.zeros(self.observation_space.shape, np.uint8)
            self.stack[:, :, -1:] = frame
        else:
            self.stack = self.saved_stack.copy()
        for _ in range(self.rng.integers(self.random_noop + 1)):
            _, _, done, _ = self.step(0)
            if done:
                # 不递归随机重试，防止有惯性的检查点反复跌落。
                frame = self.env.reset()
                if self.saved_stack is not None:
                    self.stack = self.saved_stack.copy()
                else:
                    self.stack.fill(0)
                    self.stack[:, :, -1:] = frame
                break
        return self.stack.copy()

    def step(self, action):
        frame, reward, done, info = self.env.step(int(action))
        if self.full and info["world"] > 1:
            done = True
        if self.relay:
            # full 会自动重生。接力训练只给一次机会，必须实际进入 1-4。
            success = level_key(info) == "1-4" and not info["died"]
            done = done or info["died"] or level_key(info) != "1-3"
            info["flag_get"] = success
            info["cleared"] = ["1-3"] if success else []
        self.stack = np.concatenate((self.stack[:, :, 1:], frame), axis=2)
        if (self.start_x and self.saved_stack is None and info["grounded"]
                and not info["died"] and info["x_pos"] >= self.start_x):
            self.capture()
            print(f"[检查点] x={info['x_pos']} y={info['y_pos']}", flush=True)
        return self.stack, reward, done, info


def make_stage(stage, time_penalty=0.01, death_penalty=15., landing_share=0.,
               start_x=0, random_noop=0, seed=0):
    if stage not in (*STAGES, "relay") or (stage in ("full", "relay") and start_x):
        raise ValueError(f"无效关卡或检查点设置: {stage}, {start_x}")
    full = stage in ("full", "relay")
    suffix = "" if full else "-" + stage
    env = gym_super_mario_bros.make(f"SuperMarioBros{suffix}-v2")
    env = SkipFrameWrapper(JoypadSpace(env, SIMPLE_MOVEMENT), skip=4)
    env = MarioRewardWrapper(env, time_penalty=time_penalty, death_penalty=death_penalty,
                             landing_share=landing_share, single_stage=not full)
    env = ResizeObservation(GrayScaleObservation(env, keep_dim=True), (84, 84))
    env = MarioStack(env, start_x, 0, seed, full=full)
    if stage == "relay":
        try:
            prepare_relay(env)
        except Exception:
            env.close()
            raise
    env.random_noop = random_noop
    return env
