"""旧训练进程和历史 checkpoint 的复评入口。统计和画图使用主目录的实现。"""
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[3]))
from PPO_reconstruct_file.ppo_report import plot_curves, summarize_batch, write_run_report as _write_run_report
from PPO_reconstruct_file.experience.benchmark.benchmark_envs import make_env_from_config


def write_run_report(run_dir, agent_class):
    return _write_run_report(run_dir, agent_class, make_eval_env=make_env_from_config)
