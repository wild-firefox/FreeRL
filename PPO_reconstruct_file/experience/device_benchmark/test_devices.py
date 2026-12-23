"""在 PPO_reconstruct_file 下用 python -m unittest experience.device_benchmark.test_devices 运行。"""
from contextlib import redirect_stdout, ExitStack
from copy import deepcopy
import json
from io import StringIO
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from config import PPO_COBFIG
from PPO2 import PPO
from PPO2_utils import device_mode, get_devices, prepare_update, training_env, validate_resume
from experience.trick.PPO2 import PPO as Trick
from experience.trick.trick_config import BASE_SWITCHES
from experience.tcn_ppo.PPO2 import PPO as TCN
from experience.tcn_ppo.plan import TCN as TEMPORAL
import torch


def config(env, mode):
    cfg = deepcopy(PPO_COBFIG)
    cfg.update(id=env, seed=42, num_envs=1, use_speed=True, device_mode=mode, final_eval_seeds=[])
    cfg['PPO'].update(horizon=32, mini_batch_size=16, K_epochs=2)
    return cfg


class TestModes(TestCase):
    def test_device_mode_for_saved_configs(self):
        # 报告脚本只解析设置，即使在无 GPU 的机器上也能读取 CUDA 训练记录。
        with patch('torch.cuda.is_available', return_value=False):
            self.assertEqual(device_mode({}), 'cpu')
            self.assertEqual(device_mode({'use_gpu': False}), 'cpu')
            self.assertEqual(device_mode({'use_gpu': True}), 'cuda')
            self.assertEqual(device_mode({'device_mode': 'hybrid', 'use_gpu': False}), 'hybrid')
            with self.assertRaisesRegex(ValueError, 'device_mode'):
                device_mode({'device_mode': 'auto', 'use_gpu': True})

    def test_selection_and_legacy(self):
        for mode, expected in [('cpu', ('cpu', 'cpu')), ('cuda', ('cuda', 'cuda')), ('hybrid', ('cpu', 'cuda'))]:
            with patch('torch.cuda.is_available', return_value=True):
                self.assertEqual(tuple(d.type for d in get_devices({'device_mode': mode})), expected)
        with patch('torch.cuda.is_available', return_value=False):
            for mode in ['hybrid', 'cuda']:
                with self.assertRaises(RuntimeError):
                    get_devices({'device_mode': mode})
        with self.assertRaises(ValueError):
            get_devices({'device_mode': 'cdua'})
        cfg = config('CartPole-v1', 'cpu')
        old = dict(cfg, use_gpu=False)
        old.pop('device_mode')
        validate_resume(cfg, old, 0)
        with self.assertRaisesRegex(ValueError, 'device_mode'):
            validate_resume(dict(cfg, device_mode='hybrid'), old, 0)
        with training_env(cfg):
            agent = PPO(cfg)
            self.assertIs(agent.rollout_model, agent.P_model)


@skipUnless(torch.cuda.is_available(), '需要 CUDA')
class TestHybrid(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.enterContext(redirect_stdout(StringIO()))

    def run_batch(self, kind, env, speed, mode='hybrid'):
        cfg = config(env, mode)
        cfg.update(use_speed=speed, TCN=dict(TEMPORAL, enabled=kind is TCN),
                   tricks=dict(BASE_SWITCHES, obs_rms=True, reward_rms=True))
        with training_env(cfg) as wrapper:
            agent = kind(cfg)
            agent._init_logging = Mock()
            agent.writer = Mock()
            agent.train_env = wrapper
            agent.train_init(wrapper, None)
            batch = agent.explore_env(wrapper)
            self.assertEqual(batch['states'].device.type, 'cpu')
            self.assertEqual(next(agent.P.parameters()).device.type, 'cuda')
            self.assertEqual(next(agent.rollout_model.parameters()).device.type, 'cpu')
            with torch.no_grad():
                last = agent.rollout_model.value(agent.state.unsqueeze(0)).squeeze()
                old = agent.rollout_model.pi(batch['states'], return_dist=True)
                expected = agent.action_log_prob(old, batch['actions'])
                actual, _ = prepare_update(agent, batch, last)
                torch.testing.assert_close(actual['old_log_probs'].cpu(), expected, rtol=0, atol=0)
                before = [p.clone() for p in agent.rollout_model.P.parameters()]
            agent.PPO_learn(batch, last)
            self.assertTrue(any(not torch.equal(x, y) for x, y in zip(before, agent.rollout_model.P.parameters())))
            if kind in (Trick, TCN):
                self.assertGreater(agent.P.obs_rms.count.item(), 32)
                self.assertGreater(agent.V.reward_rms.count.item(), 32)
            for key, x in agent.P_model.state_dict().items():
                self.assertTrue(torch.equal(x.cpu(), agent.rollout_model.state_dict()[key]), key)
            self.assertEqual(agent.speed.enabled, speed)
            return batch['actions'], agent.P_model.state_dict()

    def test_rollout_speed_and_weights(self):
        for kind in (PPO, Trick, TCN):
            for env in ('CartPole-v1', 'Pendulum-v1'):
                with self.subTest(kind=kind.__module__, env=env):
                    normal = self.run_batch(kind, env, False)
                    fast = self.run_batch(kind, env, True)
                    torch.testing.assert_close(normal, fast, rtol=0, atol=0)

    def test_rms_saved_before_first_update(self):
        cfg = config('CartPole-v1', 'hybrid')
        cfg['tricks'] = dict(BASE_SWITCHES, obs_rms=True)
        with TemporaryDirectory() as directory, training_env(cfg) as wrapper:
            agent = Trick(cfg)
            agent._init_logging = Mock()
            agent.train_init(wrapper, None)
            path = Path(directory)/'initial.pth'
            agent.save_model(path=path)
            weights = torch.load(path, map_location='cpu', weights_only=False)['P_state_dict']
            self.assertGreater(weights['obs_rms.count'].item(), 1)
            self.assertTrue(torch.equal(weights['obs_rms.mean'], agent.rollout_model.P.obs_rms.mean))

    def test_final_evaluation(self):
        from PPO2_utils import evaluate_fixed_seeds
        cfg = config('CartPole-v1', 'hybrid')
        with TemporaryDirectory() as folder:
            cfg.update(log_dir=folder, collect_eval_data=False, final_eval_seeds=[91000, 91001])
            with training_env(cfg) as wrapper:
                agent = PPO(cfg)
                agent.train(wrapper, num_iterations=2)
            run = Path(cfg['log_dir'])
            actual = json.loads((run/'config.json').read_text(encoding='utf8'))
            self.assertEqual(actual['device_mode'], 'hybrid')
            self.assertNotIn('use_gpu', actual)
            metrics = json.loads((run/'ppo_metrics.json').read_text(encoding='utf8'))
            agent.load_model(run/'model_final.pth')
            self.assertEqual(metrics['fixed_seed_returns'],
                             evaluate_fixed_seeds(agent, cfg, cfg['final_eval_seeds']))

    def test_other_updates(self):
        for name, algo in [('PPO2_trpo', 'TRPO'), ('PPO2_trpo', 'TRPO_minibatch'),
                           ('PPO2_trgppo', 'TRGPPO'), ('PPO2_trgppo_lookup', 'TRGPPO_LOOKUP'),
                           ('PPO2_sapo_fipo', 'PPO'), ('experience.walker.PPO2_walker', 'PPO')]:
            cfg = config('Pendulum-v1', 'hybrid')
            cfg.update(algo=algo, use_speed=False)
            with self.subTest(algo=algo, module=name), training_env(cfg):
                if name == 'PPO2_trgppo_lookup' and find_spec(name) is None:
                    self.skipTest('本仓库忽略的可选 TRGPPO 查表实现未安装')
                agent = import_module(name).PPO(cfg)
                states = torch.randn(32, 3)
                with torch.no_grad():
                    actions = agent.rollout_model.pi(states)
                batch = dict(states=states, actions=actions, rewards=torch.randn(32),
                             masks_1=torch.ones(32), masks_2=torch.ones(32))
                agent.PPO_learn(batch, torch.zeros(()))
                for key, value in agent.P_model.state_dict().items():
                    self.assertTrue(torch.equal(value.cpu(), agent.rollout_model.state_dict()[key]))

    def test_team_updates(self):
        from experience.multi_ppo.study_config import make_config
        from experience.multi_ppo.team import create_members, independent_round, member_rng
        from experience.multi_ppo import eppo
        from experience.multi_ppo.distill import Distillation
        from functools import partial
        for mode in ('hybrid', 'cuda'):
            for group in ('B', 'C1', 'C2', 'D', 'E1', 'E2', 'F', 'G', 'H'):
                cfg = make_config('lunar', group, 0, 'trick', members=2, smoke=True)
                cfg.update(device_mode=mode)
                with self.subTest(mode=mode, group=group), TemporaryDirectory() as d, ExitStack() as stack:
                    agents, streams = create_members(cfg, Path(d), stack)
                    if group == 'G':
                        leader = agents[0]
                        with member_rng(streams, 0):
                            batch = leader.explore_env(leader.train_env, ensemble_sample=partial(eppo.sample_member, agents))
                            eppo.update(agents, batch, 1.)
                    else:
                        independent_round(agents, streams, Distillation(agents), 0)
                    for a in agents:
                        self.assertEqual(a.learn_iterations, 1)
                        for key, value in a.P_model.state_dict().items():
                            self.assertTrue(torch.equal(value.cpu(), a.rollout_model.state_dict()[key].cpu()))
