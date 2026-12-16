"""在临时目录核对调度器的旧命名、新批次、追加种子和历史消融检索。"""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from train_batch import run_batch
from experience.trick.experiments import log_paths


# 调度子进程会按模块名导入 PPO。这里仅记录传入的日志路径，不启动模型。
PPO = object


def record_path(env, algo, seed, *, log_root, agent_class, num_iterations):
    print(log_root)


class LogPathTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = Path(tmp.name).resolve()
        self.logs = self.project / 'logs'
        override = patch.object(log_paths, 'LOGS', self.logs)
        override.start()
        self.addCleanup(override.stop)

    def launch(self, seed, **options):
        return run_batch(record_path, {'probe': __name__}, {'dummy': 1}, [seed], 1,
                         project_dir=self.project, by_iteration=True, **options)

    def test_old_name_and_new_batch_extension(self):
        self.assertTrue(self.launch(0, batch_name='existing'))
        old, = self.logs.glob('existing_*')
        self.assertTrue((old / 'batch.log').is_file())
        batch = log_paths.new_batch_dir('VecEnv')
        self.assertEqual(batch.parent, self.logs / 'VecEnv')
        self.assertTrue(self.launch(0, batch_dir=batch))
        self.assertTrue(self.launch(3, batch_name='vecenv', extend_batch=batch))
        for directory, seed in [(batch, 0), (batch / 'added_seeds_3', 3)]:
            log = directory / 'jobs' / f'dummy_probe_seed{seed}.log'
            self.assertEqual(log.read_text(encoding='utf8').strip(), batch.relative_to(self.project).as_posix())
        with self.assertRaises(FileExistsError):
            self.launch(0, batch_dir=batch)

    def test_smoke_and_rejected_paths(self):
        batch = log_paths.new_batch_dir('DistShift', smoke=True)
        self.assertEqual(batch.parent, self.logs / 'smoke_tests/DistShift')
        with self.assertRaises(ValueError):
            self.launch(0, batch_dir=self.project / 'unrelated')
        with self.assertRaises(ValueError):
            self.launch(0, batch_dir=batch, batch_name='ambiguous')
        self.assertFalse(batch.exists())

    def test_campaign_numbers(self):
        old = self.logs / 't1211234406_0_20261211-234406-204390'
        old.mkdir(parents=True)
        new = log_paths.new_batch_dir('Ablation')
        for i in (1, 0):
            (new / f'batch_{i}').mkdir(parents=True)
        self.assertEqual(log_paths.ablation_batches('1211234406'), [old])
        self.assertEqual(log_paths.ablation_batches(new.name), [new/'batch_0', new/'batch_1'])
        with self.assertRaises(ValueError):
            log_paths.ablation_batches('../*')
