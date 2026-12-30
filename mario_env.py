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
THIRD_PREFIX = Path("models/demos/relay-1-3.npz")
RELAYS = {"relay": ("1-3", "1-4"), "relay4": ("1-4", "2-1")}
PREFIXES = {"relay": (RELAY_PREFIX,), "relay4": (RELAY_PREFIX, THIRD_PREFIX)}


def prefix_actions(path, n_actions):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        actions = data["actions"]
    valid = (meta.get("stage") == "full" and meta.get("target") == "1-2"
             if path == RELAY_PREFIX else
             meta.get("stage") == "relay" and meta.get("success"))
    if (not valid
            or actions.ndim != 1 or not actions.size or actions.dtype.kind not in "iu"
            or actions.min() < 0 or actions.max() >= n_actions):
        raise ValueError(f"接力示范格式错误: {path}")
    return actions


def prepare_relay(env, stage):
    """按顺序回放各段动作，段间不 reset，保留 full 的真实帧栈。"""
    env.reset()
    visited = ["1-1"]
    for index, path in enumerate(PREFIXES[stage], 3):
        actions = prefix_actions(path, env.action_space.n)
        target = STAGES[index - 1]
        for t, action in enumerate(actions, 1):
            _, _, done, info = env.step(action)
            level = level_key(info)
            if done or info["died"] or (level == target and t != len(actions)):
                raise ValueError(f"{path} 在第 {t} 步异常，未保存入口")
            if level != visited[-1]:
                visited.append(level)
        if visited != list(STAGES[:index]) or info["x_pos"] != 40 or not info["grounded"]:
            raise ValueError(f"{path} 未能无损顺序进入 {target} 起点")
    env.relay = RELAYS[stage]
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
        self.relay = None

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
            source, target = self.relay
            success = level_key(info) == target and not info["died"]
            done = done or info["died"] or level_key(info) != source
            info["flag_get"] = success
            info["cleared"] = [source] if success else []
        self.stack = np.concatenate((self.stack[:, :, 1:], frame), axis=2)
        if (self.start_x and self.saved_stack is None and info["grounded"]
                and not info["died"] and info["x_pos"] >= self.start_x):
            self.capture()
            print(f"[检查点] x={info['x_pos']} y={info['y_pos']}", flush=True)
        return self.stack, reward, done, info


def make_stage(stage, time_penalty=0.01, death_penalty=15., landing_share=0.,
               start_x=0, random_noop=0, seed=0):
    full = stage == "full" or stage in RELAYS
    if stage not in (*STAGES, *RELAYS) or (full and start_x):
        raise ValueError(f"无效关卡或检查点设置: {stage}, {start_x}")
    suffix = "" if full else "-" + stage
    env = gym_super_mario_bros.make(f"SuperMarioBros{suffix}-v2")
    env = SkipFrameWrapper(JoypadSpace(env, SIMPLE_MOVEMENT), skip=4)
    env = MarioRewardWrapper(env, time_penalty=time_penalty, death_penalty=death_penalty,
                             landing_share=landing_share, single_stage=not full)
    env = ResizeObservation(GrayScaleObservation(env, keep_dim=True), (84, 84))
    env = MarioStack(env, start_x, 0, seed, full=full)
    if stage in RELAYS:
        try:
            prepare_relay(env, stage)
        except Exception:
            env.close()
            raise
    env.random_noop = random_noop
    return env
