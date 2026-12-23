"""Seaquest P4 + CNN 分两段训练。默认延长原来三个种子，--extra-seeds 从头补跑 3 和 4。仅加载自己生成的可信断点。"""
import argparse
from functools import partial
import sys
import json
from pathlib import Path
import shutil
import subprocess
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experience.trick.train_tricks import HERE, train_one
from train_batch import run_batch
from experience.benchmark.benchmark_config import SEAQUEST_FRAME_SIZE
from experience.trick.experiments.log_paths import LOGS, new_batch_dir
from experience.benchmark.benchmark_envs import make_env_from_config
from experience.trick.PPO2 import PPO
from PPO2_utils import gymEnvWrapper, device_mode
import ale_py
import gymnasium
import numpy as np
import torch

from experience.trick.experiments.experiment_config import SEA as ENV, FOLLOWUP_BUDGETS, SEAQUEST_END as END, SEEDS, EXTRA_SEEDS, ALL_SEEDS

START = FOLLOWUP_BUDGETS[ENV]
SOURCE = HERE / 'logs/sea_humanoid_20261213_1652' / ENV
LEGACY_BATCH = LOGS / 'seaquest_10m_20261214'
VERSIONS = dict(ale=ale_py.__version__, gym=gymnasium.__version__, torch=str(torch.__version__))


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def publish(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def original(seed, source_dir=SOURCE):
    file, = (source_dir / f'seed_{seed}' / 'CNN84').glob('*/config.json')
    return file.parent


class EpisodeEnv(gymEnvWrapper):
    """保存本局第一帧、模拟器、随机状态和已提交动作。重放时不经策略，避免额外消耗随机数。"""
    def reset(self):
        obs = super().reset()
        game = self.env.unwrapped
        self.start = (game.clone_state(include_rng=True), game.np_random.bit_generator.state,
                      list(self.env.env.obs_queue))
        self.actions = []
        self.last = obs
        return obs

    def step(self, state, action):
        result = super().step(state, action)
        self.actions.append(int(action.item()))
        self.last = result[0]
        return result

    def snapshot(self):
        return self.start, self.actions, self.last

    def restore(self, record):
        self.start, self.actions, expected = record
        game = self.env.unwrapped
        state, rng, frames = self.start
        game.restore_state(state)
        game.np_random.bit_generator.state = rng
        queue = self.env.env.obs_queue
        queue.clear()
        queue.extend(frames)
        obs = np.stack(frames).reshape(-1)
        for i, action in enumerate(self.actions):
            obs, _, term, trunc, _ = self.env.step(action)
            if (term or trunc) and i + 1 < len(self.actions):
                raise RuntimeError('ALE episode ended early during replay')
        self.last = torch.as_tensor(obs)
        if not torch.equal(self.last, expected):
            raise RuntimeError('ALE observation mismatch after replay')
        return self.last


class EpisodeCheckpoint:
    """每十次更新覆盖一份完整断点，同时记录有效训练秒数。"""
    def __init__(self, folder, model, previous_minutes):
        self.folder = folder
        self.model = model
        self.elapsed = previous_minutes * 60
        self.latest = folder / 'model_latest.pth'

    def restore(self, agent):
        record = torch.load(self.model, map_location='cpu', weights_only=False)
        if agent.learn_iterations * 2048 != agent.step:
            raise ValueError('Mismatch between steps and updates')
        if self.model == self.latest:
            data = record['episode_state']
            if data['versions'] != VERSIONS or data['seed'] != agent.config['seed']:
                raise ValueError('Wrong runtime or training seed for this checkpoint')
            agent.state = agent.train_env.restore(data['training'])
            agent.eval_env.reset()
            agent.eval_env.restore(data['evaluation'])
            agent.episode_reward = data['episode_reward']
            self.elapsed = data['elapsed']
        elif agent.learn_iterations == START:
            # 旧断点只有网络和优化器。独立的新一局，后续断点可以复原到帧。
            publish(self.folder/'resume_timing.json', dict(completed_updates=START, restart_time=time.time()))
        else:
            raise ValueError('Expected the 2442-update starting model')
        self.started = time.monotonic()
        print('START', agent.config['seed'], agent.learn_iterations, self.model.name, flush=True)

    def after_update(self, agent):
        iteration = agent.learn_iterations
        elapsed = self.elapsed + time.monotonic() - self.started
        if iteration % 10 == 0 or iteration in (START+1, END):
            data = dict(training=agent.train_env.snapshot(), evaluation=agent.eval_env.snapshot(),
                        episode_reward=agent.episode_reward, elapsed=elapsed,
                        versions=VERSIONS, seed=agent.config['seed'])
            agent.writer.flush()
            tmp = self.latest.with_suffix('.tmp')
            agent.save_model(path=tmp, iteration=agent.episode_num, episode_state=data)
            tmp.replace(self.latest)
        publish(self.folder/'progress.json', dict(seed=agent.config['seed'], updates=iteration,
                steps=agent.step, last=float(agent.eval_history[-1][1]), minutes=elapsed/60,
                target=END, time=time.strftime('%Y-%m-%d %H:%M:%S')))


def prepare(seed, folder, source_dir=SOURCE):
    source = original(seed, source_dir)
    cfg, old = read(source/'config.json'), read(source/'ppo_metrics.json')
    if (cfg['id'], cfg['algo'], cfg['seed'], cfg['num_iterations'], cfg['seaquest_frame_size'],
        cfg['cpu_threads'], device_mode(cfg), cfg['PPO']['horizon']) != (ENV,'CNN84',seed,START,84,1,'cpu',2048):
        raise ValueError(f'Incompatible source: {source}')
    if not cfg['tricks']['cnn'] or len(old['online_returns']) != START or old['eval_seeds'] != list(range(91000,91030)):
        raise ValueError('Incomplete original results')
    cfg.pop('kl_reference', None)  # 旧版 KL 下溢取证已完成，继续记录修复后的 KL。
    cfg.update(log_dir=str(folder), num_iterations=END, continuation_from=str(source),
               continuation_train_seed=20000+seed, continuation_eval_seed=30000+seed)
    initial = folder/'model_initial.pth'
    if not initial.exists():
        folder.mkdir(parents=True, exist_ok=True)
        files = list(source.glob('events.out.tfevents.*'))
        if not files:
            raise FileNotFoundError('Missing TensorBoard prefix')
        for file in files:
            shutil.copy2(file, folder/file.name)
        tmp = initial.with_suffix('.tmp')
        shutil.copy2(source/'model_final.pth', tmp)
        tmp.replace(initial)
    latest = folder/'model_latest.pth'
    model = latest if latest.exists() else initial
    return cfg, EpisodeCheckpoint(folder, model, old['minutes'])


def train(seed, cfg, checkpoint):
    with make_env_from_config(cfg) as env, make_env_from_config(cfg) as ev:
        env.reset(seed=cfg['continuation_train_seed'])
        ev.reset(seed=cfg['continuation_eval_seed'])
        agent = PPO(cfg)
        agent.train(EpisodeEnv(env, cfg), model_path=str(checkpoint.model), num_iterations=END,
                    eval_env_wrapper=EpisodeEnv(ev, cfg), make_eval_env=make_env_from_config,
                    episode_checkpoint=checkpoint)


def folder_for(root, seed):
    return root / ENV / f'seed_{seed}' / 'CNN84'


def validate(root, seed, source_dir=SOURCE):
    folder = folder_for(root, seed)
    metrics = read(folder/'ppo_metrics.json')
    prior = read(original(seed, source_dir)/'ppo_metrics.json')
    if (metrics['training_seed'] != seed or metrics['online_returns'][:START] != prior['online_returns']
            or len(metrics['online_returns']) != END or metrics['eval_seeds'] != prior['eval_seeds']
            or len(metrics['fixed_seed_returns']) != 30 or not (folder/'model_final.pth').is_file()):
        raise ValueError('Continuation prefix, budget or evaluation mismatch')
    # 可能有多次中断。断点中累计的用时排除所有关机或暂停间隔。
    report = read(folder/'progress.json')
    if report['updates'] != END or report['steps'] != END * 2048:
        raise ValueError('Incomplete progress file')
    metrics['minutes'] = report['minutes']
    publish(folder/'ppo_metrics.json',metrics)
    publish(folder/'verified.json', dict(seed=seed, steps=END*2048, prefix=START,
                                         score=metrics['fixed_seed_mean'], minutes=metrics['minutes']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--extra-seeds', action='store_true', help='同时训练 seed 3、4，在 500 万步复评后延长至千万步')
    mode.add_argument('--resume', type=Path, nargs='?', const=LEGACY_BATCH, metavar='BATCH',
                        help='恢复指定批次。省略目录只恢复历史 seaquest_10m_20261214')
    parser.add_argument('--seed', type=int, choices=ALL_SEEDS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.resume is None:
        if args.seed is not None:
            parser.error('子进程必须指定所属批次')
        root = new_batch_dir('Seaquest10M')
        root.mkdir(parents=True, exist_ok=False)
        if args.extra_seeds:
            # 保留两份独立的最终权重和评估。续训子进程只从本批次 5M 目录读取前半程。
            options = dict(diagnostics=True, seaquest_frame_size=SEAQUEST_FRAME_SIZE, collect_eval_data=False)
            with (root / 'batch.log').open('x', encoding='utf8') as log:
                print('CNN84 seeds 3, 4: see 5M/batch.log for the first stage', file=log)
            ok = run_batch(partial(train_one, run_options=options), {'CNN84': 'experience.trick.PPO2'},
                           {ENV: START}, EXTRA_SEEDS, len(EXTRA_SEEDS), by_iteration=True,
                           batch_dir=root / '5M', project_dir=HERE, report_all=True)
            if not ok:
                raise SystemExit('500 万步阶段未全部成功，未开始续训')
    else:
        root = args.resume.resolve(strict=True)
        if root != LEGACY_BATCH and root.parent != LOGS / 'Seaquest10M':
            parser.error('请选择 logs/Seaquest10M 下的批次目录或历史续训目录')
        if not (root / 'batch.log').is_file():
            parser.error('指定目录没有 batch.log，不能恢复')
    if (root / '5M').is_dir():
        seeds, source_dir = EXTRA_SEEDS, root / '5M' / ENV
    else:
        seeds, source_dir = SEEDS, SOURCE
    if args.seed is not None:
        if args.seed not in seeds:
            parser.error('指定种子不属于这个批次')
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        folder = folder_for(root, args.seed)
        if not (folder/'ppo_metrics.json').exists():
            cfg, checkpoint = prepare(args.seed, folder, source_dir)
            train(args.seed, cfg, checkpoint)
        validate(root, args.seed, source_dir)
        return
    print('Seaquest 续训目录', root, flush=True)
    workers = {}
    with (root/'batch.log').open('a',encoding='utf8',buffering=1) as batch:
        def report(message):
            print(time.strftime('%Y-%m-%d %H:%M:%S'), message, file=batch)
            print(message, flush=True)
        for seed in seeds:
            if (folder_for(root, seed)/'verified.json').is_file():
                validate(root, seed, source_dir)
                continue
            with (root/f'seed_{seed}.log').open('a',encoding='utf8') as log:
                workers[seed] = subprocess.Popen([sys.executable, '-B','-X','utf8','-u',__file__,'--resume',str(root),'--seed',str(seed)],
                                stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            report(f'START seed {seed} pid={workers[seed].pid}')
        failed = []
        while workers:
            for seed, proc in list(workers.items()):
                if proc.poll() is None:
                    continue
                report(f'END seed {seed} exit={proc.returncode}')
                if proc.returncode: failed.append(seed)
                del workers[seed]
            if workers: time.sleep(5)
        report(f'FINISHED failed={failed}')
        if failed: raise SystemExit(1)


if __name__ == '__main__':
    main()
