"""在独立 PPO2 副本上按环境依次做三种子的单因素实验。"""
import argparse
import json
from copy import deepcopy
from contextlib import ExitStack
from functools import partial
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[1]))
from config import PPO_COBFIG
from experience.benchmark.benchmark_envs import make_env_from_config
from experience.trick.trick_config import BASE_SWITCHES, VARIANTS, PPO_OVERRIDES
from experience.trick.experiments.experiment_config import ITERATIONS, SEEDS, variants_for
from train_batch import add_speed_arguments, run_batch
from experience.trick.experiments.log_paths import COMPARISONS, ablation_batches, new_batch_dir


def train_one(env_id, algo, seed, *, agent_class, log_root, num_iterations, run_options=None):
    import gymnasium as gym
    import torch
    from PPO2_utils import gymEnvWrapper

    cfg = deepcopy(PPO_COBFIG)
    if run_options:
        cfg.update(run_options)
    cfg['PPO'].update(PPO_OVERRIDES.get(algo, {}))
    cfg.update(id=env_id, algo=algo, seed=seed, tricks={**BASE_SWITCHES, **VARIANTS[algo]},
               log_dir=str(HERE / log_root / env_id / f'seed_{seed}'))
    # 保持历史消融协议。向量组的数量来自 VARIANTS，其余组保持单环境。
    cfg['num_envs'] = cfg['tricks'].get('num_envs', 1)
    torch.set_num_threads(cfg['cpu_threads'])
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    with ExitStack() as stack:
        if cfg['num_envs'] > 1:
            from experience.trick.components.vec_env import VectorEnv
            training = VectorEnv(cfg, make_env_from_config)
            stack.callback(training.close)
        else:
            env = stack.enter_context(make_env_from_config(cfg))
        # 训练用向量环境时，网络维度仍取单个环境的空间。在线评估独立运行。
        eval_env = stack.enter_context(make_env_from_config(cfg))
        if cfg['num_envs'] > 1:
            training.seed_once()
        else:
            cfg['env_seeds'] = [seed]
            env.reset(seed=seed)
            training = gymEnvWrapper(env, cfg)
        eval_env.reset(seed=seed)
        discrete = isinstance(eval_env.action_space, gym.spaces.Discrete)
        cfg.update(discrete=discrete, s_dim=eval_env.observation_space.shape[0],
                   a_dim=int(eval_env.action_space.n) if discrete else eval_env.action_space.shape[0])
        agent = agent_class(cfg)
        print(f"{env_id} {algo} seed={seed} device_mode={cfg['device_mode']} use_speed={cfg['use_speed']} num_envs={cfg['num_envs']}", flush=True)
        agent.train(training, num_iterations=num_iterations,
                    eval_env_wrapper=gymEnvWrapper(eval_env, cfg), make_eval_env=make_env_from_config)
        if cfg['use_speed']:
            print('采样优化', agent.speed.last_rollout_optimizations, flush=True)
    return agent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env', choices=ITERATIONS, nargs='+', default=list(ITERATIONS))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--tanh-vs', metavar='CAMPAIGN', help='仅补跑 Tanh，和指定批次已完成的 P4 配对')
    add_speed_arguments(parser)
    args = parser.parse_args()
    from experience.trick.analysis.analyze import analyze, write_overview
    campaign = new_batch_dir('Ablation')
    references = ablation_batches(args.tanh_vs) if args.tanh_vs else []
    print('消融批次', campaign, flush=True)
    failures = []
    completed = {}
    for i, env in enumerate(args.env):
        baseline_batch = None
        names = variants_for(env)
        if args.tanh_vs:
            from PPO2_utils import device_mode

            paths = [file for batch in references
                     for file in (batch / env / 'seed_0/P4').glob('*/ppo_metrics.json')]
            if len(paths) != 1:
                parser.error(f'{env}: expected one completed P4 baseline in campaign {args.tanh_vs}')
            baseline_batch = paths[0].parents[4]
            for seed in SEEDS:
                report, = (baseline_batch / env / f'seed_{seed}' / 'P4').glob('*/ppo_metrics.json')
                cfg = json.loads(report.with_name('config.json').read_text(encoding='utf-8'))
                if (device_mode(cfg) != args.device_mode or cfg['seed'] != seed or cfg['num_iterations'] != ITERATIONS[env]
                        or cfg['tricks'] != BASE_SWITCHES or cfg['PPO'] != PPO_COBFIG['PPO']
                        or cfg['final_eval_seeds'] != list(PPO_COBFIG['final_eval_seeds'])):
                    raise ValueError(f'Incompatible P4 baseline: {report}')
            names = ('Tanh',)
        batch = campaign / f'batch_{i}'
        modules = dict.fromkeys(names, 'experience.trick.PPO2')
        launch = partial(train_one, run_options={'use_speed': args.use_speed, 'device_mode': args.device_mode})
        ok = run_batch(launch, modules, {env: ITERATIONS[env]}, SEEDS, args.workers,
                       by_iteration=True, batch_dir=batch, project_dir=HERE, report_all=True)
        if ok:
            completed[env] = analyze(batch, env, baseline_batch=baseline_batch)
            COMPARISONS.mkdir(parents=True, exist_ok=True)
            write_overview(COMPARISONS / f'comparison_{campaign.name}.md', completed)
        else:
            failures.append(env)
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
