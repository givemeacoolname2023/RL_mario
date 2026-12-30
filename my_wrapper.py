"""旧版 Gym API。保留四帧内的事件，用 RAM 只做奖励和诊断。"""
import gym


def level_key(info):
    return f"{info['world']}-{info['stage']}"


def grounded(env):
    # SMB 运动状态 0=在地面，1=跳跃，2=跌落。排除过场、垂死和屏外。
    ram = env.unwrapped.ram
    return bool(ram[0x0E] == 8 and ram[0x1D] == 0 and ram[0xB5] == 1)


class SkipFrameWrapper(gym.Wrapper):
    def __init__(self, env, skip=4):
        super().__init__(env)
        self._skip = skip

    def step(self, action):
        total = 0.0
        flags = []
        death_x = None
        for _ in range(self._skip):
            obs, reward, done, info = self.env.step(action)
            total += reward
            if self.unwrapped._is_dying or self.unwrapped._is_dead:
                death_x = int(info["x_pos"])
            if info["flag_get"] and level_key(info) not in flags:
                flags.append(level_key(info))
            if done:
                break
        info["flag_levels"] = flags
        info["flag_get"] = bool(flags)
        info["grounded"] = grounded(self) and not done
        # 1-4 落入岩浆时 y 从 0 回绕到画面外，重生帧也不能记作落地。
        if level_key(info) == "1-4" and (info["y_pos"] >= 240 or death_x is not None):
            info["grounded"] = False
        info["death_x"] = death_x
        return obs, total, done, info


class MarioRewardWrapper(gym.Wrapper):
    """每关分别维护空中和落地最远进度，重生不能重复得分。"""

    def __init__(self, env, progress_scale=0.1, death_penalty=15.0,
                 flag_bonus=50.0, time_penalty=0.01, landing_share=0.0,
                 single_stage=False):
        super().__init__(env)
        self.progress_scale = progress_scale
        self.death_penalty = death_penalty
        self.flag_bonus = flag_bonus
        self.time_penalty = time_penalty
        self.landing_share = landing_share
        self.single_stage = single_stage
        self.checkpoint = None
        self._reset_state()

    def _reset_state(self):
        self._best_x = self._safe_x = 0
        self._level = self._prev_life = None
        self._cleared = set()
        self._prev_x = 0

    def reset(self):
        obs = self.env.reset()
        self._reset_state()
        if self.checkpoint is not None:
            self._level, self._prev_life, self._prev_x = self.checkpoint
            self._best_x = self._safe_x = self._prev_x
        return obs

    def save_progress(self):
        self.checkpoint = (self._level, self._prev_life, self._prev_x)

    def step(self, action):
        obs, _, done, info = self.env.step(action)
        x, life = int(info["x_pos"]), int(info["life"])
        level = level_key(info)
        flags = set(info["flag_levels"])
        previous = self._level
        if level != previous:
            # 换关时最后一帧可能已属于新关卡。只补记正常的顺序过关。
            if previous:
                w, s = map(int, previous.split("-"))
                if level == (f"{w}-{s+1}" if s < 4 else f"{w+1}-1"):
                    flags.add(previous)
            self._level = level
            self._best_x = self._safe_x = x

        new = flags - self._cleared
        self._cleared.update(new)
        died = (self._prev_life is not None and
                (life < self._prev_life or (life == 255 and self._prev_life != 255)))
        if self.single_stage and done and not info["flag_get"]:
            died = True
        if died and info.get("death_x") is None:
            info["death_x"] = max(self._prev_x, x)
        self._prev_x = x
        self._prev_life = life

        progress = max(0, x - self._best_x)
        self._best_x += progress
        landed = 0
        if info["grounded"] or level in new:
            landed = max(0, x - self._safe_x)
            self._safe_x += landed
        share = self.landing_share
        reward = self.progress_scale * ((1 - share) * progress + share * landed)
        reward += self.flag_bonus * len(new) - self.death_penalty * int(died)
        info.update(x_best=self._best_x, safe_x=self._safe_x, died=died,
                    cleared=sorted(new))
        return obs, reward - self.time_penalty, done, info
