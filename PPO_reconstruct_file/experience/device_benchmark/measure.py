"""单进程、单环境 PPO 设备对照。只写测速数据，不读取或续跑正式实验。"""
import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experience.tcn_ppo.plan import BUDGET, LUNAR, make_config
from experience.tcn_ppo.train import hardware
from experience.benchmark.benchmark_envs import make_env_from_config
from PPO2_utils import training_env
from PPO2 import PPO
from experience.tcn_ppo.PPO2 import PPO as TemporalPPO
import psutil
import torch

MODES = ('cpu', 'hybrid', 'cuda')
MIB = 1024 ** 2


def cases():
    # 同一实现的 P4 和 TCN，各自与自身的 CPU 版本比较。
    for env in BUDGET:
        yield env, 'P4', 2, 128
        yield env, 'TCN', 4, 32
    for env in ('CartPole-v1', 'Pendulum-v1'):
        yield env, 'P4', 2, 128
    for width in (128, 256, 512):
        for depth in (1, 2, 4, 8):
            if (depth, width) != (2, 128):
                yield LUNAR, 'P4', depth, width
    for depth in (1, 2, 6, 8):
        yield LUNAR, 'TCN', depth, 32
    for width in (16, 64, 128):
        yield LUNAR, 'TCN', 4, width
    for depth, width in ((2, 1024), (4, 1024), (2, 2048)):
        yield LUNAR, 'P4', depth, width
    yield 'ALE/Seaquest-v5', 'P4', 2, 128
    yield 'ALE/Seaquest-v5', 'CNN', 0, 0
    # 特意把单步矩阵放大，测试 CPU 推理搬运权重的代价何时超过逐步使用 GPU。
    yield LUNAR, 'P4', 2, 4096
    yield LUNAR, 'TCN', 4, 256
    for env in ('CartPole-v1', 'Pendulum-v1'):
        yield env, 'TCN', 4, 32


class NullWriter:
    def add_scalar(self, *args, **kwargs):
        pass


def measure(case, mode, seed, warmup=False):
    env, arch, depth, width = case
    cfg = make_config(env if env in BUDGET else LUNAR, 'B' if arch == 'TCN' else 'A', seed, HERE)
    cfg.update(id=env, device_mode=mode, seaquest_frame_size=84)
    if arch == 'P4':
        cfg['PPO'].update(policy_mlp_layers=depth, policy_mlp_dim=width)
    elif arch == 'TCN':
        cfg['TCN']['channels'] = [width] * depth
    else:
        cfg['tricks']['cnn'] = True
    if warmup:
        cfg['PPO'].update(horizon=256, K_epochs=1)
    assert cfg['num_envs'] == 1 and cfg['use_speed'] and cfg['cpu_threads'] == 1
    with training_env(cfg, make_env_from_config) as wrapper:
        agent = (PPO if arch == 'P4' else TemporalPPO)(cfg)
        agent.train_env = wrapper
        agent._init_logging = lambda **kwargs: None
        agent.writer = NullWriter()
        agent.train_init(wrapper, None)
        count = sum(p.numel() for p in agent.P_model.parameters())
        assert agent.device.type == ('cpu' if mode == 'cpu' else 'cuda')
        assert agent.rollout_device.type == ('cuda' if mode == 'cuda' else 'cpu')
        if not warmup:
            assert (agent.horizon, cfg['PPO']['K_epochs'], cfg['PPO']['mini_batch_size']) == (2048, 6, 256)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        psutil.cpu_percent()
        t0 = perf_counter()
        batch = agent.explore_env(wrapper)
        with torch.no_grad():
            last = agent.rollout_model.value(agent.state.unsqueeze(0)).squeeze()
        if mode == 'cuda':
            torch.cuda.synchronize()
        t1 = perf_counter()
        agent.PPO_learn(batch, last)
        if mode != 'cpu':
            torch.cuda.synchronize()
        t2 = perf_counter()
        used = psutil.cpu_percent()
        process = psutil.Process().memory_info()
        peak = torch.cuda.max_memory_allocated() / MIB
        assert agent.learn_iterations == 1 and agent.step == agent.horizon
        if not all(torch.isfinite(p).all() for p in agent.P_model.parameters()):
            raise FloatingPointError((case, mode, seed))
        if mode == 'hybrid':
            for a, b in zip(agent.P_model.parameters(), agent.rollout_model.parameters(), strict=True):
                assert torch.equal(a.cpu(), b)
        actions = hashlib.sha256(batch['actions'].cpu().numpy().tobytes()).hexdigest()[:16]
        return dict(env=env, arch=arch, depth=depth, width=width, mode=mode, seed=seed,
                    parameters=count, rollout_s=t1-t0, learn_s=t2-t1, total_s=t2-t0,
                    gpu_peak_mib=round(peak, 1), rss_end_mib=round(process.rss/MIB, 1),
                    system_cpu_pct=used, cpu_mhz=psutil.cpu_freq().current,
                    available_ram_gib=round(psutil.virtual_memory().available/1024**3, 1),
                    actions=actions, episodes=agent.episode_num,
                    recorded=datetime.now().astimezone().isoformat(timespec='seconds'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE/'results')
    parser.add_argument('--cases', type=int, nargs='+', help='从 1 开始的场景序号，默认全部')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('三方对照要求可用 CUDA')
    args.out.mkdir(parents=True, exist_ok=True)
    meta = args.out/'machine.json'
    info = hardware()
    info.pop('device')
    info.update(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                python=platform.python_version(), memory_gib=round(psutil.virtual_memory().total/1024**3, 1),
                driver=subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                                               text=True).strip())
    if meta.exists() and json.loads(meta.read_text('utf8')) != info:
        raise RuntimeError('硬件或版本变更，请另设 --out')
    meta.write_text(json.dumps(info, indent=2, ensure_ascii=False), 'utf8')
    path = args.out/'raw.csv'
    with path.open('a+', newline='', encoding='utf8') as f, open(os.devnull, 'w') as quiet:
        f.seek(0)
        seen = set()
        options = list(cases())
        for r in csv.DictReader(f):
            i = int(r['case'])
            key = i, r['mode'], int(r['seed'])
            if key in seen or options[i-1] != (r['env'], r['arch'], int(r['depth']), int(r['width'])):
                raise ValueError(f'历史记录不匹配 {key}，请另设 --out')
            seen.add(key)
        for i, case in enumerate(options, 1):
            if args.cases and i not in args.cases:
                continue
            warmed = set()
            for seed in range(3):
                k = (i + seed) % 3
                for mode in MODES[k:] + MODES[:k]:
                    if (i, mode, seed) in seen:
                        continue
                    with redirect_stdout(quiet):
                        if mode not in warmed:
                            measure(case, mode, 99, warmup=True)
                            warmed.add(mode)
                        gc.collect()
                        row = dict(case=i, **measure(case, mode, seed))
                    writer = csv.DictWriter(f, fieldnames=row)
                    if not f.tell():
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    print(i, case, mode, seed, round(row['total_s'], 3), flush=True)


if __name__ == '__main__':
    main()
