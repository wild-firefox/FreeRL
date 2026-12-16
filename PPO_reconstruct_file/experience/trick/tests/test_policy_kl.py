"""在 PPO_reconstruct_file 下运行 python -m unittest experience.trick.tests.test_policy_kl。"""
import unittest
from types import SimpleNamespace

from experience.trick.PPO2 import PPO
import torch
from torch.distributions import Categorical, Normal, kl_divergence


def track(old, new, actions):
    """固定一次更新前后的分布，用真实的 track_update 记录 KL 和调整学习率。"""
    metrics = {}
    discrete = isinstance(old, Categorical)
    actor = {'lr': 3e-4}
    agent = SimpleNamespace(
        config={'discrete': discrete, 'PPO': {'clip_epsilon': 0.2}},
        pi=lambda states, return_dist: new,
        writer=SimpleNamespace(add_scalar=lambda tag, value, step: metrics.update({tag: value})),
        optim=SimpleNamespace(param_groups=[actor]),
        learn_iterations=1,
        tricks={'adaptive_kl': {'target': 0.01, 'factor': 2, 'min_lr': 1e-6, 'max_lr': 1e-3}},
    )
    old_log_probs = old.log_prob(actions)
    if not discrete:
        old_log_probs = old_log_probs.sum(-1)
    zeros = torch.zeros(len(actions))
    PPO.track_update(agent, None, actions, old, old_log_probs, zeros, zeros, torch.zeros(2))
    return metrics['Policy/KL_old_new'], actor['lr']


class PolicyKLTest(unittest.TestCase):
    def test_unselected_action_underflows(self):
        # 动作 2 都未被采样。第一行模拟两个极小概率，第二行检验有明显 KL 贡献的项也不能丢掉。
        p = Categorical(logits=torch.tensor([[0., 0., -96.], [0., 1., -10.]]))
        q = Categorical(logits=torch.tensor([[0., 0., -105.], [0., 1.1, -105.]]))
        self.assertGreater(p.probs[0, 2].item(), 0)
        self.assertTrue((q.probs[:, 2] == 0).all())
        actual, lr = track(p, q, torch.tensor([0, 1]))
        expected = kl_divergence(Categorical(logits=p.logits.double()),
                                 Categorical(logits=q.logits.double())).mean()
        self.assertAlmostEqual(actual, expected.item(), delta=1e-7)
        self.assertEqual(lr, 6e-4)

    def test_finite_discrete_kl_matches_torch(self):
        p = Categorical(logits=torch.tensor([[0., 1.], [1., 2.]]))
        q = Categorical(logits=torch.tensor([[0., -2.], [1., 3.]]))
        actual, lr = track(p, q, torch.tensor([1, 0]))
        self.assertEqual(actual, kl_divergence(p, q).mean().item())
        self.assertEqual(lr, 1.5e-4)

    def test_true_zero_probability_still_raises(self):
        p = Categorical(logits=torch.zeros(2, 2))
        q = Categorical(logits=torch.tensor([[0., -torch.inf], [0., 0.]]))
        with self.assertRaisesRegex(FloatingPointError, 'Non-finite policy KL'):
            track(p, q, torch.tensor([0, 0]))

    def test_gaussian_sums_action_dimensions(self):
        p = Normal(torch.zeros(2, 3), 1.)
        q = Normal(torch.ones(2, 3), 0.5)
        actual, _ = track(p, q, torch.zeros(2, 3))
        self.assertEqual(actual, kl_divergence(p, q).sum(-1).mean().item())


if __name__ == '__main__':
    unittest.main()
