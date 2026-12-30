"""困难采样回归测试，无需启动游戏或更新模型。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch as th

from mario_bc import Demonstrations, sampling_probs


class TinyPolicy(th.nn.Module):
    def set_training_mode(self, enabled):
        self.train(enabled)

    def get_distribution(self, x):
        assert x.shape[1:] == (4, 84, 84)
        assert not th.is_grad_enabled()
        p = x[:, 0, 0, 0].float() / 255
        return th.distributions.Categorical(probs=th.stack([p, 1 - p], dim=1))


class HardSampling(unittest.TestCase):
    def test_mixture(self):
        base = np.array([0.8, 0.2])
        # 难度比为 1:9，保留四分之一旧权重。
        actual = sampling_probs(base, [0.75, 0.25], 0.75)
        np.testing.assert_allclose(actual, [0.275, 0.725])
        np.testing.assert_allclose(base, [0.8, 0.2])

    def test_static_and_perfect(self):
        base = np.array([0.8, 0.2])
        np.testing.assert_array_equal(sampling_probs(base, [0, 1], 0), base)
        np.testing.assert_array_equal(sampling_probs(base, [1, 1], 0.75), base)
        with self.assertRaises(ValueError):
            sampling_probs(base, [np.nan, 0.3], 0.75)

    def test_refresh(self):
        # 129 个样本跨两个评分批次，首尾的正确标签相反。
        obs = np.full((129, 84, 84, 4), 230, dtype=np.uint8)
        labels = np.zeros(129, dtype=np.int64)
        labels[-1] = 1
        with TemporaryDirectory() as folder:
            path = Path(folder) / "demo.npz"
            np.savez(path, obs=obs, actions=labels, weights=np.ones(129),
                     metadata=json.dumps({}))
            demos = Demonstrations([path], 42, 0.75, 129)
            with self.assertRaises(ValueError):
                Demonstrations([path], 42, 0.75, 130)
        model = SimpleNamespace(policy=TinyPolicy(), device="cpu")
        metrics = demos.refresh(model)
        self.assertTrue(model.policy.training)
        self.assertAlmostEqual(metrics["bc/demo0_action_prob"], 25/255, places=6)
        self.assertGreater(demos.probs[0][-1], demos.probs[0][0])
        self.assertAlmostEqual(demos.probs[0].sum(), 1.)
        demos.sets[0][0].fill(25)
        demos.refresh(model)
        self.assertLess(demos.probs[0][-1], demos.probs[0][0])
        with th.no_grad():
            self.assertTrue(th.isfinite(demos.loss(model)))


if __name__ == "__main__":
    unittest.main()
