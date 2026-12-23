"""各训练入口共用的进程调度。直接运行本文件可恢复单个普通 PPO 或 Trick PPO。"""

import argparse
from collections import deque
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from importlib import import_module
from itertools import product
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import shutil
import traceback

from config import PPO_COBFIG, TRAIN_ITERATIONS, TRAIN_WORKERS


def resolve_agent_class(module_name):
    # 旧入口只提供模块名，也支持“模块名:类名”。加速由同一个 PPO 实例按配置启用。
    module, _, class_name = module_name.partition(':')
    return getattr(import_module(module), class_name or 'PPO')


def add_ppo_arguments(parser):
    """普通 PPO 的运行选项。命令行只覆盖本次任务，不修改主配置。"""
    parser.add_argument('--num-envs', type=int, default=PPO_COBFIG['num_envs'],
                        help='一个 PPO 策略的采样环境数，须整除 horizon')
    add_speed_arguments(parser)


def add_speed_arguments(parser):
    parser.add_argument('--device-mode', choices=('cpu', 'cuda', 'hybrid'), default=PPO_COBFIG['device_mode'],
                        help='cpu 全程 CPU，cuda 全程 GPU 推理与更新，hybrid 用 CPU 采样评估和 GPU 更新')
    speed = parser.add_mutually_exclusive_group()
    speed.add_argument('--use-speed', dest='use_speed', action='store_true', help='启用 PPO 共享加速')
    speed.add_argument('--baseline', '--no-use-speed', dest='use_speed', action='store_false',
                       help='关闭 PPO 加速，保留当前算法和 Trick')
    parser.set_defaults(use_speed=PPO_COBFIG['use_speed'])


def validate_ppo_arguments(parser, args, *, by_iteration=True):
    horizon = PPO_COBFIG['PPO']['horizon']
    if type(args.num_envs) is not int or args.num_envs < 1 or horizon % args.num_envs:
        parser.error(f'--num-envs 必须是能整除 {horizon} 的正整数')
    if args.num_envs > 1 and not by_iteration:
        parser.error('向量 PPO 请加 --by-iteration，按回合训练请用 --num-envs 1')


def apply_single_ppo_args(config, description):
    """只处理单次运行的命令行参数，训练入口负责建环境和模型。"""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--env', choices=TRAIN_ITERATIONS, default=config['id'])
    parser.add_argument('--seed', type=int, default=config['seed'])
    parser.add_argument('--iterations', type=int, help='默认使用 config.py 中的训练预算')
    add_ppo_arguments(parser)
    args = parser.parse_args()
    validate_ppo_arguments(parser, args)
    if args.iterations is not None and args.iterations < 1:
        parser.error('迭代次数必须大于 0')
    if args.env != config['id']:
        config['log_dir'] = f'logs/{args.env}'
    config.update(id=args.env, seed=args.seed, num_envs=args.num_envs, use_speed=args.use_speed, device_mode=args.device_mode,
                  num_iterations=args.iterations or TRAIN_ITERATIONS[args.env])


def add_workers_argument(parser, *, default=TRAIN_WORKERS):
    def positive_int(value):
        workers = int(value)
        if workers < 1:
            raise argparse.ArgumentTypeError("workers must be at least 1")
        return workers

    parser.add_argument("--workers", type=positive_int, default=default,
                        help=f"同时运行的训练进程数，默认 {default}")


def _train_job(train_one, job, module_name, budget, by_iteration, log_root, log_file):
    env, seed, algo = job
    with log_file.open("w", encoding="utf-8", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        try:
            agent_class = resolve_agent_class(module_name)
            budget_arg = {"num_iterations": budget} if by_iteration else {"num_episodes": budget}
            train_one(env, algo, seed, agent_class=agent_class, log_root=log_root, **budget_arg)
        except Exception:
            traceback.print_exc()
            raise SystemExit(1)


def run_batch(train_one, agent_modules, budgets, seeds, workers, *, by_iteration, batch_name=None, extend_batch=None,
              report_all=False, project_dir=None, batch_dir=None):
    """按环境、种子、算法排队，任一进程结束就补一组。返回该批是否全部成功。"""
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if PPO_COBFIG.get('checkpoint', {}).get('resume_path'):
        raise ValueError('批量训练不能共用一个 resume_path，请先清空 config.py 的单模型恢复路径')
    project = Path(project_dir).resolve() if project_dir is not None else Path(__file__).resolve().parent
    # 指定完整批次目录时，由调用方组织实验层级。其他入口保留原来的名称和时间戳。
    if batch_dir is not None:
        if not by_iteration or batch_name is not None or extend_batch is not None:
            raise ValueError("batch_dir requires a new iteration batch without batch_name or extend_batch")
        batch_dir = Path(batch_dir).resolve()
        batch_dir.relative_to(project / "logs")
        if batch_dir == project / "logs" or batch_dir.exists():
            raise FileExistsError(f"Expected a new batch directory: {batch_dir}")
    else:
        if batch_name is None:
            raise ValueError("A batch_name or batch_dir is required")
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        batch_dir = project / "logs" / f"{batch_name}_{stamp}"
    progress_dir = batch_dir
    if extend_batch is not None:
        batch_dir = extend_batch.resolve(strict=True)
        batch_dir.relative_to(project / "logs")
        if not by_iteration or not (batch_dir / "batch.log").is_file():
            raise ValueError(f"Expected an existing iteration batch: {batch_dir}")
        for env, seed, algo in product(budgets, seeds, agent_modules):
            if (batch_dir / env / f"seed_{seed}" / algo).exists():
                raise FileExistsError(f"Training already exists: {env}/{algo}/seed_{seed}")
        progress_dir = batch_dir / ("added_seeds_" + "_".join(map(str, seeds)))
    job_dir = progress_dir / "jobs"
    job_dir.mkdir(parents=True, exist_ok=False)
    # 按回合的旧画图脚本从 logs/<env> 读模型、从批次的 train.log 读回报。
    log_root = batch_dir.relative_to(project).as_posix() if by_iteration else "logs"
    pending = deque(product(budgets, seeds, agent_modules))
    total = len(pending)
    active = {}
    failures = []
    ctx = mp.get_context("spawn")

    with (progress_dir / "batch.log").open("w", encoding="utf-8", buffering=1) as batch_log:
        def report(message):
            line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}"
            print(line, file=batch_log)
            print(line, flush=True)

        report(f"jobs={total} workers={workers} batch={batch_dir}")
        try:
            while pending or active:
                while pending and len(active) < workers:
                    job = pending.popleft()
                    env, seed, algo = job
                    name = f"{env.replace('/', '_')}_{algo}_seed{seed}"
                    log_file = job_dir / f"{name}.log"
                    process = ctx.Process(target=_train_job, name=name, args=(
                        train_one, job, agent_modules[algo], budgets[env], by_iteration, log_root, log_file))
                    process.start()
                    active[process.sentinel] = (process, log_file)
                    report(f"START {name} pid={process.pid}")

                for handle in wait(active):
                    process, log_file = active[handle]
                    process.join()
                    if process.exitcode:
                        failures.append(process.name)
                    report(f"{'FAILED' if process.exitcode else 'DONE'} {process.name} exit={process.exitcode}")
                    del active[handle]
                    process.close()
                    if not by_iteration and log_file.exists():
                        # 子进程退出后整段追加，避免并发输出打乱旧画图脚本需要的回合顺序。
                        with log_file.open("rb") as source, (batch_dir / "train.log").open("ab") as dest:
                            shutil.copyfileobj(source, dest)
        finally:
            for process, _ in active.values():
                if process.is_alive():
                    process.terminate()
                process.join()
                process.close()
        ppo_algorithms = [algo for algo, module in agent_modules.items()
                          if report_all or module == 'PPO2']
        if (not failures and by_iteration and ppo_algorithms and PPO_COBFIG.get('final_eval_seeds')
                and PPO_COBFIG['iteration_eval']['interval'] == 1 and PPO_COBFIG['PPO']['eval_episodes'] == 1):
            from ppo_report import summarize_batch
            summarize_batch(batch_dir, budgets, ppo_algorithms, seeds, progress_dir)
            report(f"PPO results: {progress_dir / 'ppo_summary.csv'}")
        report(f"FINISHED completed={total - len(failures)}/{total} failed={failures}")
    return not failures


def resume_single():
    """按单个 run 的原始配置重建环境和算法，在该目录续写。"""
    import json
    import torch
    from PPO2_utils import training_env
    from experience.benchmark.benchmark_envs import make_env_from_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', type=Path, required=True, help='原训练目录中的 model_latest.pth')
    parser.add_argument('--iterations', type=int, help='累计目标迭代数，默认沿用原计划')
    args = parser.parse_args()
    path = args.resume.resolve(strict=True)
    if path.name != 'model_latest.pth':
        parser.error('单策略请提供 model_latest.pth，多策略实验请使用 multi_ppo/study.py')
    cfg = json.loads(path.with_name('config.json').read_text(encoding='utf-8'))
    if 'multi' in cfg:
        parser.error('multi_ppo 的 A 组也请用 study.py 恢复，以更新整组结果')
    if not cfg.get('checkpoint', {}).get('enabled') or 'continuation_train_seed' in cfg:
        parser.error('该目录没有启用通用断点。旧版 Seaquest 专项实验请用 train_seaquest_10m.py 恢复')
    if args.iterations is not None:
        if cfg['num_iterations'] is None or args.iterations < 1:
            parser.error('--iterations 只用于按迭代训练的正整数预算')
        cfg['num_iterations'] = args.iterations
    cfg['checkpoint']['resume_path'] = str(path)
    module = 'experience.trick.PPO2' if 'tricks' in cfg else 'PPO2'
    if 'TCN' in cfg:
        module = 'experience.tcn_ppo.PPO2'
    agent_class = resolve_agent_class(module)
    torch.set_num_threads(cfg['cpu_threads'])
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    with training_env(cfg, make_env_from_config) as training:
        agent = agent_class(cfg)
        agent.train(training, num_episodes=cfg['num_episodes'], num_iterations=cfg['num_iterations'],
                    make_eval_env=make_env_from_config)
        if cfg['id'] == 'MiniGrid-DistShift1-v0' and path.with_name('ppo_metrics.json').exists():
            from experience.benchmark.train_benchmark import report_distshift_transfer
            report_distshift_transfer(agent)


if __name__ == '__main__':
    resume_single()
