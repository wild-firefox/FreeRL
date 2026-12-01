"""两个训练入口共用的进程调度。每个子进程只训练一个环境、算法和种子。"""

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

from config import TRAIN_WORKERS


def add_workers_argument(parser):
    def positive_int(value):
        workers = int(value)
        if workers < 1:
            raise argparse.ArgumentTypeError("workers must be at least 1")
        return workers

    parser.add_argument("--workers", type=positive_int, default=TRAIN_WORKERS,
                        help=f"同时运行的训练进程数，默认 {TRAIN_WORKERS}")


def _train_job(train_one, job, module_name, budget, by_iteration, log_root, log_file):
    env, seed, algo = job
    with log_file.open("w", encoding="utf-8", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        try:
            agent_class = import_module(module_name).PPO
            budget_arg = {"num_iterations": budget} if by_iteration else {"num_episodes": budget}
            train_one(env, algo, seed, agent_class=agent_class, log_root=log_root, **budget_arg)
        except Exception:
            traceback.print_exc()
            raise SystemExit(1)


def run_batch(train_one, agent_modules, budgets, seeds, workers, *, by_iteration, batch_name, extend_batch=None):
    """按环境、种子、算法排队，任一进程结束就补一组。返回该批是否全部成功。"""
    if workers < 1:
        raise ValueError("workers must be at least 1")
    project = Path(__file__).resolve().parent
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
                    name = f"{env}_{algo}_seed{seed}"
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
        report(f"FINISHED completed={total - len(failures)}/{total} failed={failures}")
    return not failures
