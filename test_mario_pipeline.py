"""只检查事件、奖励和推理数据，不进行任何训练。"""
import json
import unittest
from pathlib import Path

import gym
import numpy as np

from mario_env import make_stage, RELAY_PREFIX
from mario_demo import play_demo
from mario_eval import episode, rank, summary
from mario_search import Route, anchors, advance
from my_wrapper import MarioRewardWrapper, SkipFrameWrapper


class Frames(gym.Env):
    _is_dying = _is_dead = False

    def __init__(self):
        self.ram = np.zeros(2048, np.uint8)
        self.ram[0x0E], self.ram[0xB5] = 8, 1
        self.t = 0

    def step(self, action):
        self.t += 1
        return None, 0, False, dict(world=1, stage=1 if self.t < 7 else 2,
                                    life=2, x_pos=40, flag_get=self.t == 5)


class Sequence(gym.Env):
    def __init__(self, rows):
        self.rows = iter(rows)

    def reset(self):
        return None

    def step(self, action):
        world, stage, x, grounded, done, life = next(self.rows)
        return None, 0., done, dict(world=world, stage=stage, x_pos=x,
                                   life=life, flag_levels=[], flag_get=False, grounded=grounded)


class AlwaysRight:
    def predict(self, obs, deterministic):
        return np.array([3]), None


class Pipeline(unittest.TestCase):
    def test_relay_requires_transition(self):
        for stages, expected in [([3], False), ([3, 4], True), ([3, 1, 4], False)]:
            frames = [(1, s, 40, True, i == len(stages)-1, 2)
                      for i, s in enumerate(stages)]
            row = episode(MarioRewardWrapper(Sequence(frames)), AlwaysRight(), "relay")
            self.assertEqual(row["success"], expected)
            self.assertEqual(rank([row])[0], int(expected))

    def test_live_relay_switch(self):
        class Policy:
            def __init__(self):
                self.calls = 0

            def predict(self, obs, deterministic):
                self.calls += 1
                return np.array([3]), None

        lead, target = Policy(), Policy()
        frames = [(1, s, 40, True, False, 2) for s in (1, 2, 3, 3, 4)]
        row = episode(MarioRewardWrapper(Sequence(frames)), target, "relay",
                      lead=lead, noop=1)
        self.assertEqual((lead.calls, target.calls), (3, 1))
        self.assertTrue(row["success"])
        self.assertEqual(rank([row])[:2], (0, 1))

    @unittest.skipUnless(RELAY_PREFIX.is_file(), "需要前两关动作")
    def test_relay_reset_after_death(self):
        env = make_stage("relay", landing_share=.8)
        try:
            initial = env.reset()
            results = []
            for _ in range(2):
                np.testing.assert_array_equal(env.reset(), initial)
                sequence = []
                for _ in range(400):
                    _, reward, done, info = env.step(3)
                    sequence.append((reward, info["safe_x"], info["life"]))
                    self.assertEqual(info["stage"], 3)
                    if done:
                        break
                self.assertTrue(done and info["died"])
                self.assertFalse(info["cleared"])
                results.append(sequence)
            self.assertEqual(results[0], results[1])
        finally:
            env.close()

    @unittest.skipUnless(RELAY_PREFIX.is_file() and Path("models/demos/relay-1-3.npz").exists(),
                         "需要接力示范")
    def test_relay_without_reset(self):
        # 在 full 里连续跑前两关和新示范，不调用 capture 或中途 reset。
        with np.load(RELAY_PREFIX) as p, np.load("models/demos/relay-1-3.npz") as demo:
            prefix, actions, images = p["actions"], demo["actions"], demo["obs"]
        env = make_stage("full")
        try:
            obs = env.reset()
            for action in prefix:
                obs, _, done, info = env.step(action)
                self.assertFalse(done or info["died"])
            self.assertEqual(info["stage"], 3)
            for t, action in enumerate(actions):
                np.testing.assert_array_equal(obs, images[t])
                obs, _, done, info = env.step(action)
                self.assertFalse(done or info["died"])
            self.assertEqual((info["world"], info["stage"]), (1, 4))
        finally:
            env.close()

    def test_castle_switch(self):
        from unittest.mock import Mock
        agents = [Mock(wraps=AlwaysRight()) for _ in range(3)]
        frames = [(1, s, 40, True, False, 2) for s in (1, 2, 3, 4, 4, 4)]
        frames.append((2, 1, 41, True, True, 2))
        row = episode(MarioRewardWrapper(Sequence(frames)), agents[2], "relay4",
                      lead=agents[0], third=agents[1], noop=1)
        self.assertEqual([agent.predict.call_count for agent in agents], [3, 1, 2])
        self.assertTrue(row["flawless"])
        self.assertEqual(rank([row]), (0, 1, 40, 0))
        self.assertEqual(summary([row])["relay4/2-1_reached"], 1)

    def test_castle_requires_live_transition(self):
        for frames in ([(1, 4, 1300, True, True, 2)],
                       [(1, 4, 40, True, False, 2), (2, 1, 41, True, True, 1)],
                       [(2, 2, 41, True, True, 2)]):
            row = episode(MarioRewardWrapper(Sequence(frames)), AlwaysRight(), "relay4")
            self.assertFalse(row["success"])

    def test_castle_rejects_skipped_stage(self):
        frames = [(1, 2, 40, True, False, 2), (1, 4, 40, True, False, 2),
                  (2, 1, 40, True, True, 2)]
        row = episode(MarioRewardWrapper(Sequence(frames)), AlwaysRight(), "relay4",
                      lead=AlwaysRight(), third=AlwaysRight())
        self.assertFalse(row["success"])
        self.assertEqual(row["steps"], 2)

    @unittest.skipUnless(all(Path(f"models/demos/{p}.npz").exists()
                             for p in ("first-two", "relay-1-3", "relay-1-4")), "需要城堡示范")
    def test_castle_replay_and_reset(self):
        with np.load("models/demos/relay-1-4.npz") as data:
            images, actions = data["obs"], data["actions"]
        env = make_stage("relay4")
        try:
            env.reset()
            for _ in range(100):
                _, _, done, info = env.step(3)
                if done:
                    break
            self.assertTrue(done and info["died"])
            obs = env.reset()
            for t, action in enumerate(actions):
                np.testing.assert_array_equal(obs, images[t])
                obs, _, done, info = env.step(action)
                self.assertFalse(info["died"])
                self.assertEqual(done, t == len(actions)-1)
            self.assertEqual(info["cleared"], ["1-4"])
            self.assertEqual((info["world"], info["stage"]), (2, 1))
            np.testing.assert_array_equal(env.reset(), images[0])
        finally:
            env.close()

    def test_backtrack(self):
        route = Route([3] * 107, [(97, 1040), (98, 1052), (99, 1064), (107, 1160)])
        self.assertEqual(anchors(route), [(107, 1160), (99, 1064), (97, 1040)])

    def test_fall_is_not_progress(self):
        frames = Sequence([(1, 3, 1200, True, False, 2), (1, 3, 1270, False, True, 2)])
        route = advance(frames, AlwaysRight(), None, [], [], [], 2)
        self.assertEqual(route.score, (False, 1200))
        self.assertEqual(route.actions, [3])

    def test_landing_metrics(self):
        frames = Sequence([(1, 3, 1160, True, False, 2), (1, 3, 1305, False, True, 2)])
        row = episode(MarioRewardWrapper(frames, single_stage=True), AlwaysRight(), "1-3")
        scores = summary([row])
        self.assertEqual(scores["1-3/1-3_landed_808"], 1.)
        self.assertEqual(scores["1-3/1-3_landed_1292"], 0.)

    @unittest.skipUnless(Path("models/demos/1-3-jump2.npz").exists(), "请先生成连续跳跃示范")
    def test_second_demo(self):
        with np.load("models/demos/1-3-jump2.npz", allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
            actions, images = data["actions"], data["obs"]
            self.assertEqual(np.flatnonzero(data["weights"] > 1).tolist(), meta["corrections"])
        env = make_stage("1-3")
        try:
            obs = env.reset()
            for i, a in enumerate(actions):
                np.testing.assert_array_equal(obs, images[i])
                obs, _, done, info = env.step(a)
                self.assertFalse(done)
            self.assertTrue(info["grounded"])
            self.assertGreater(info["x_pos"], meta["baseline_x"])
            self.assertEqual(info["x_pos"], meta["end_x"])
        finally:
            env.close()

    @unittest.skipUnless(Path("models/demos/1-3-route.npz").exists(), "请先生成全程示范")
    def test_full_route(self):
        info = play_demo("models/demos/1-3-route.npz", headless=True)
        self.assertTrue(info["flag_get"])
        self.assertIn("1-3", info["cleared"])

    def test_flag_between_frames(self):
        env = MarioRewardWrapper(SkipFrameWrapper(Frames()), time_penalty=0.)
        env.step(0)
        _, reward, _, info = env.step(0)
        self.assertTrue(info["flag_get"])
        self.assertEqual(info["cleared"], ["1-1"])
        self.assertEqual(reward, 50)
        self.assertEqual(env.step(0)[1], 0.)

    def test_reward(self):
        frames = Sequence([(1, 3, 40, True, False, 2), (1, 3, 140, False, False, 2),
                           (1, 3, 140, True, False, 2), (1, 3, 140, True, False, 2),
                           (1, 3, 240, False, True, 1)])
        env = MarioRewardWrapper(frames, landing_share=.8, single_stage=True, time_penalty=0.)
        results = [env.step(0) for _ in range(5)]
        np.testing.assert_allclose([r[1] for r in results], [0, 2, 8, 0, -13])
        self.assertEqual(results[-1][-1]["safe_x"], 140)

    def test_full_requires_sequential_levels(self):
        for stages, expected in [([1, 2, 3, 4], True), ([1, 2], False)]:
            frames = [(1, s, 40, True, False, 2) for s in stages]
            frames.append((2, 1, 40, True, True, 2))
            row = episode(MarioRewardWrapper(Sequence(frames)), AlwaysRight(), "full")
            self.assertEqual(row["success"], expected)
            self.assertEqual(rank([row])[0], int(expected))

    @unittest.skipUnless(Path("models/demos/1-3-jump.npz").exists(), "请先生成局部示范")
    def test_replay_and_snapshot(self):
        with np.load("models/demos/1-3-jump.npz") as archive:
            actions, obs = archive["actions"], archive["obs"]
        env = make_stage("1-3", start_x=597)
        try:
            frame = env.reset()
            for i, action in enumerate(actions):
                np.testing.assert_array_equal(frame, obs[i])
                frame, _, done, info = env.step(action)
                self.assertFalse(done)
            self.assertEqual(info["safe_x"], 808)
            self.assertTrue(info["grounded"])
            frame = env.reset()
            np.testing.assert_array_equal(frame, obs[50])
            for i in range(50, len(actions)):
                frame, _, _, info = env.step(actions[i])
            self.assertEqual(info["safe_x"], 808)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
