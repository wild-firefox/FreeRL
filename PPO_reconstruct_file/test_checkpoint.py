"""只使用临时目录。验证连续训练与重建环境、模型后继续训练完全一致。"""
import copy
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from config import PPO_COBFIG
import numpy as np
import torch
from PPO2 import PPO
from PPO2_utils import training_env, atomic_torch_save, checkpoint_interval, validate_resume
from experience.benchmark.benchmark_envs import make_env_from_config
from experience.trick.PPO2 import PPO as TrickPPO
from experience.trick.trick_config import BASE_SWITCHES, ADAPTIVE_KL
from experience.multi_ppo.study_config import make_config
from experience.multi_ppo.team import train_team
from experience.multi_ppo import team


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


class Interrupted(Exception):
    pass


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        torch.set_num_threads(1)
        self.enterContext(redirect_stdout(StringIO()))

    def equal(self, a, b):
        if torch.is_tensor(a):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        elif isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a, b)
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for k in a:
                self.equal(a[k], b[k])
        elif isinstance(a, (list, tuple)):
            for x, y in zip(a, b, strict=True):
                self.equal(x, y)
        else:
            self.assertEqual(a, b)

    def check_ppo(self, env, kind=PPO, n=1, device_mode='cpu', **options):
        cfg = copy.deepcopy(PPO_COBFIG)
        cfg.update(id=env, seed=3, num_envs=n, final_eval_seeds=[], collect_eval_data=False, device_mode=device_mode)
        cfg['PPO'].update(horizon=64, mini_batch_size=32, K_epochs=2)
        cfg['checkpoint']['interval'] = 2
        if env == 'ALE/Seaquest-v5':
            cfg['seaquest_frame_size'] = 84
        if kind is TrickPPO:
            cfg['tricks'] = dict(BASE_SWITCHES, num_envs=n, **options)

        case_dir = self.base / env / f'{device_mode}_{n}'
        def run(label, resume=None, stop=False):
            c = copy.deepcopy(cfg)
            c['log_dir'] = str(case_dir / label)
            c['checkpoint']['resume_path'] = str(resume) if resume else None
            random.seed(111 if resume else 33)
            with training_env(c, make_env_from_config) as wrapper:
                agent = kind(c)
                if stop:
                    save = agent.save_latest
                    def interrupt():
                        save()
                        if agent.learn_iterations == 2:
                            raise Interrupted()
                    agent.save_latest = interrupt
                with patch.object(agent, 'train_post', lambda ev: agent.save_model(
                        name='final', iteration=agent.episode_num)):
                    agent.train(wrapper, num_iterations=4, make_eval_env=make_env_from_config)
                return load(Path(c['log_dir']) / 'model_latest.pth')

        full = run('full')
        with self.assertRaises(Interrupted):
            run('split', stop=True)
        checkpoint, = (case_dir/'split').rglob('model_latest.pth')
        self.assertEqual(load(checkpoint)['learn_iterations'], 2)
        resumed = run('split', checkpoint)
        for key in ('P_state_dict', 'V_state_dict', 'optim_state_dict', 'training_env_steps',
                    'cpu_rng_state', 'numpy_rng_state', 'learn_iterations', 'max_reward'):
            self.equal(full[key], resumed[key])
        if device_mode != 'cpu':
            self.equal(full['cuda_rng_state'], resumed['cuda_rng_state'])
        x, y = full['training_state'], resumed['training_state']
        for key in ('eval_history','python_rng'):
            self.equal(x[key], y[key])
        for k in x['rollout']:
            if k != 'env':
                self.equal(x['rollout'][k],y['rollout'][k])
        self.assertEqual([step for step,_ in y['eval_history']], list(range(5)))

    @unittest.skipUnless(torch.cuda.is_available(), '需要 CUDA')
    def test_device_resume(self):
        self.check_ppo('CartPole-v1', device_mode='cuda')
        self.check_ppo('CartPole-v1', device_mode='hybrid', n=2)
        self.check_ppo('Pendulum-v1', TrickPPO, device_mode='hybrid',
                       obs_rms=True, reward_rms=True, adaptive_kl=ADAPTIVE_KL)

    def test_main(self):
        for name in ('CartPole-v1','Pendulum-v1','BipedalWalker-v3','LunarLander-v3','Humanoid-v5'):
            with self.subTest(name=name):
                self.check_ppo(name)

    def test_trick(self):
        self.check_ppo('Pendulum-v1', TrickPPO, obs_rms=True, reward_rms=True, adaptive_kl=ADAPTIVE_KL)
        self.check_ppo('MiniGrid-MultiRoom-N6-v0', TrickPPO, count_beta=0.05)
        self.check_ppo('MiniGrid-DistShift1-v0', TrickPPO, count_beta=0.05, count_global=True)

    def test_vector(self):
        self.check_ppo('Pendulum-v1', PPO, n=2)
        self.check_ppo('MiniGrid-DistShift1-v0', TrickPPO, n=2, count_beta=0.05, count_global=True)

    def test_seaquest(self):
        self.check_ppo('ALE/Seaquest-v5', TrickPPO, cnn=True)

    def test_team(self):
        for group in ('B','C1','D','E1','C2','E2','F','G','H'):
            with self.subTest(group=group):
                cfg = make_config('grid',group,0,'trick',members=2,smoke=True,total_batches=8)
                cfg['checkpoint']['interval'] = 2
                if group == 'E1':
                    cfg.update(id='BipedalWalker-v3')
                full, split = (self.base / group / name for name in ('full', 'split'))
                full.mkdir(parents=True)
                split.mkdir(parents=True)
                train_team(copy.deepcopy(cfg),full)
                save = team.save_team_checkpoint
                def interrupt(*args):
                    save(*args)
                    if args[4]['learn_iterations'] == 2:
                        raise Interrupted()
                with self.assertRaises(Interrupted), patch.object(team,'save_team_checkpoint',interrupt):
                    train_team(copy.deepcopy(cfg),split)
                path = split/'team_latest.pth'
                cfg['checkpoint']['resume_path'] = str(path)
                with (split/'rounds.jsonl').open('a') as journal:
                    journal.write('partial')
                train_team(cfg,split)
                a, b = load(full/'team_latest.pth'), load(path)
                for k in ('models','optimizers','streams','records','penalty','auxiliary','learn_iterations'):
                    self.equal(a[k],b[k])
                self.assertEqual((split/'rounds.jsonl').read_bytes(),(full/'rounds.jsonl').read_bytes())

    def test_invalid_resume(self):
        cfg = make_config('shift', 'D', 1, 'trick', smoke=True)
        self.assertTrue(cfg['tricks']['linear_lr'])
        # 相同总预算可恢复，LinearLR 改变终点会改变此前所有轮次的学习率。
        validate_resume(cfg, copy.deepcopy(cfg), 1)
        for override in (dict(seed=3), dict(num_iterations=4), dict(num_iterations=0),
                         dict(checkpoint={'enabled': False}), dict(num_envs=2)):
            with self.subTest(override=override), self.assertRaises(ValueError):
                validate_resume(dict(cfg, **override), cfg, 1)
        with self.assertRaises(ValueError):
            checkpoint_interval(dict(checkpoint={'enabled': True, 'interval': 0}))
        with self.assertRaises(ValueError):
            checkpoint_interval(dict(checkpoint={'enabled': False, 'resume_path': 'model_latest.pth'}))
        cfg['checkpoint']['resume_path'] = str(self.base / 'legacy.pth')
        torch.save({'learn_iterations': 2}, cfg['checkpoint']['resume_path'])
        with self.assertRaisesRegex(ValueError, 'model_latest'):
            PPO(cfg).load_model(cfg['checkpoint']['resume_path'], resume_training=True)

    def test_failed_write_keeps_previous_checkpoint(self):
        path = self.base/'model_latest.pth'
        atomic_torch_save({'good': 1},path)
        with patch('torch.save', side_effect=OSError('disk full')), self.assertRaises(OSError):
            atomic_torch_save({},path)
        self.assertEqual(load(path), {'good': 1})


if __name__ == '__main__':
    unittest.main()
