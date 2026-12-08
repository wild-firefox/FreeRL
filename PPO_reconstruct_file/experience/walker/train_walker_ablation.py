"""Walker PPO 控制变量实验。python train_walker_ablation.py --workers 2

筛选顺序：熵与学习率、动作均值与动作变换、GAE 分段与环境数。
后续阶段继承上一阶段优胜配置。每阶段的结果和选组依据写入同一批次。
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from itertools import product
import json
import multiprocessing
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parent  # Walker 实验根目录，含本实验的 logs/
sys.path.insert(0, str(PROJECT.parents[1]))  # 共享 config、train_batch 和 train_ppo_trpo
from config import PPO_COBFIG, TRAIN_ITERATIONS, WALKER_ABLATION
from train_batch import add_workers_argument
from train_ppo_trpo import SEEDS, train_one

ENV = "BipedalWalker-v3"
HISTORY = {"A": ("batch_by_iteration_20261201-161849-245311", "PPO"),
           "C": ("batch_by_iteration_20261201-193048-188047", "PPO_lr_decay")}
SELECTION_SEEDS = tuple(range(91000, 91030))
TEST_SEEDS = tuple(range(94000, 94030))


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def measure(checkpoint, settings, seed, budget, terrains):
    import gymnasium as gym
    import numpy as np
    import torch
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from PPO2_utils import gymEnvWrapper
    from experience.walker.PPO2_walker import PPO

    cfg = json.loads(checkpoint.with_name("config.json").read_text(encoding="utf-8"))
    assert (cfg['id'], cfg['seed'], cfg['num_iterations']) == (ENV, seed, budget)
    # 复用历史组前核对实际超参数，允许旧固定学习率批次缺少衰减表参数。
    for key, value in PPO_COBFIG['PPO'].items():
        if key == 'reference_lr_decay' and not settings['lr_decay']:
            continue
        assert cfg['PPO'][key] == (settings['ent_weight'] if key == 'ent_weight' else value), key
    assert all(cfg[k] == PPO_COBFIG[k] for k in ('iteration_eval', 'normalize_obs', 'use_gpu', 'cpu_threads'))
    assert not cfg['env_reproducible']
    walker = {k: settings[k] for k in WALKER_ABLATION}
    if 'walker' in cfg:
        assert cfg['walker'] == walker
    cfg['walker'] = walker
    model = PPO(cfg)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert saved['learn_iterations'] == budget
    steps = budget * cfg['PPO']['horizon']
    assert saved.get('training_env_steps', steps) == steps
    model.P.load_state_dict(saved['P_state_dict'])
    model.P.eval()
    events = EventAccumulator(str(checkpoint.parent), size_guidance={'scalars': 0}).Reload()
    points = events.Scalars('Eval/Average Return')
    assert [p.step for p in points] == list(range(budget + 1))
    returns = []
    with torch.inference_mode():
        for terrain in terrains:
            with gym.make(ENV) as env:
                wrapper = gymEnvWrapper(env, cfg)
                wrapper.seed = terrain
                returns.append(float(model.evaluate(wrapper, 1)))
    return dict(seed=seed, settings=settings, steps=steps, checkpoint=str(checkpoint),
                last100=float(np.mean([p.value for p in points[-100:]])),
                terrain_seeds=list(terrains), returns=returns, final_mean=float(np.mean(returns)),
                std=model.P.log_std.detach().clamp(cfg['PPO']['log_std_min'], cfg['PPO']['log_std_max']).exp().flatten().tolist())


def run_one(root, name, seed, settings, budget, confirm, *, checkpoint=None):
    import torch
    from experience.walker.PPO2_walker import PPO
    torch.set_num_threads(PPO_COBFIG['cpu_threads'])
    prefix = root / 'jobs' / f'{name}_seed{seed}'
    result_path = prefix.with_suffix('.json')
    terrains = TEST_SEEDS if confirm else SELECTION_SEEDS
    if result_path.exists():
        prior = json.loads(result_path.read_text(encoding='utf-8'))
        if (prior['settings'] != settings or prior['terrain_seeds'] != list(terrains)
                or prior['steps'] != budget * PPO_COBFIG['PPO']['horizon']
                or not Path(prior['checkpoint']).is_file()):
            raise ValueError(f"Incompatible cached run: {result_path}")
        return prior
    with prefix.with_suffix('.log').open('a', encoding='utf-8', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        if checkpoint is not None:
            path = None
        elif name in HISTORY and seed in SEEDS and not confirm:
            batch, algo = HISTORY[name]
            path = PROJECT / 'logs' / batch / ENV / f'seed_{seed}' / algo
        else:
            path = root / ENV / f'seed_{seed}' / name
            if not list(path.glob('*/model_final.pth')):
                def make_agent(cfg):
                    cfg['walker'] = {k: settings[k] for k in WALKER_ABLATION}
                    cfg['PPO']['ent_weight'] = settings['ent_weight']
                    return PPO(cfg)
                train_one(ENV, name, seed, agent_class=make_agent, num_iterations=budget,
                          log_root=root)
        if checkpoint is None:
            checkpoint, = path.glob('*/model_final.pth')
        result = measure(checkpoint, settings, seed, budget, terrains)
        save_json(result_path, result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_workers_argument(parser)
    parser.add_argument('--resume', type=Path, help='继续已有批次，跳过已完成的组')
    args = parser.parse_args()
    root = (args.resume.resolve(strict=True) if args.resume else
            PROJECT / 'logs' / f"walker_ablation_{datetime.now():%Y%m%d-%H%M%S-%f}")
    root.relative_to(PROJECT / 'logs')
    if args.resume and not (root / 'protocol.json').is_file():
        parser.error('Missing protocol.json in resume directory')
    (root / 'jobs').mkdir(parents=True, exist_ok=bool(args.resume))
    budget = TRAIN_ITERATIONS[ENV]
    base = dict(WALKER_ABLATION, ent_weight=PPO_COBFIG['PPO']['ent_weight'])
    groups = dict(A=base, B=dict(base, ent_weight=0.0), C=dict(base, lr_decay=True),
                  D=dict(base, ent_weight=0.0, lr_decay=True))
    protocol = dict(environment=ENV, budget=budget, ppo=PPO_COBFIG['PPO'], baseline=base, seeds=SEEDS,
                    selection_terrains=SELECTION_SEEDS, confirmation_seeds=[3, 4], confirmation_terrains=TEST_SEEDS,
                    historical=HISTORY, selection='largest mean final return, tie break by last100 then declared order',
                    stages=['A B C D', 'winner P2 P3 P4', 'winner V2 V3', 'A vs selected, seeds 3 and 4'])
    if args.resume:
        if json.loads((root / 'protocol.json').read_text(encoding='utf-8')) != json.loads(json.dumps(protocol)):
            raise ValueError('Current protocol differs from this batch')
    else:
        save_json(root / 'protocol.json', protocol)
    results, stages = {}, []
    with (root / 'batch.log').open('a', encoding='utf-8', buffering=1) as log, ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        def report(message):
            log.write(f'{datetime.now():%Y-%m-%d %H:%M:%S} {message}\n')

        def stage(title, names, seeds=SEEDS, confirm=False):
            report(f'{title} groups={names} seeds={list(seeds)} workers={args.workers}')
            futures = {pool.submit(run_one, root, name, seed, groups[name], budget, confirm): (name, seed)
                       for seed, name in product(seeds, names) if (name, seed) not in results}
            for future in as_completed(futures):
                name, seed = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    report(f'FAILED {name} seed={seed} {exc!r}')
                    raise
                results[name, seed] = result
                report(f"DONE {name} seed={seed} final={result['final_mean']:.2f} last100={result['last100']:.2f}")
            scores = {name: {metric: sum(results[name, s][metric] for s in seeds)/len(seeds)
                             for metric in ('final_mean', 'last100')} for name in names}
            best = max(names, key=lambda name: (scores[name]['final_mean'], scores[name]['last100']))
            stages.append(dict(stage=title, scores=scores, winner=best, seeds=list(seeds)))
            save_json(root / 'summary.json', {'groups': groups, 'stages': stages})
            report(f'{title} winner={best}')
            return best

        first = stage('entropy_lr', ['A', 'B', 'C', 'D'])
        groups.update(P2=dict(groups[first], tanh_mean=False),
                      P3=dict(groups[first], tanh_action=True),
                      P4=dict(groups[first], tanh_mean=False, tanh_action=True))
        second = stage('action', [first, 'P2', 'P3', 'P4'])
        groups.update(V2=dict(groups[second], gae_segment_steps=256),
                      V3=dict(groups[second], gae_segment_steps=256, num_envs=8))
        third = stage('sampling', [second, 'V2', 'V3'])
        # 若原基线胜出，在新种子上与筛选阶段最强的替代配置复核。
        challenger = third
        if third == 'A':
            challenger = max((n for n in groups if n != 'A'),
                             key=lambda n: sum(results[n, s]['final_mean'] for s in SEEDS))
        stage('confirmation', ['A', challenger], (3, 4), confirm=True)
        report('FINISHED')


if __name__ == '__main__':
    main()
