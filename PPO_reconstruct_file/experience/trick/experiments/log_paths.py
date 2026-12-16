"""trick 的新批次按实验和启动时间归档。历史批次保持原位。"""
from datetime import datetime
from pathlib import Path
import re

LOGS = Path(__file__).resolve().parents[1] / 'logs'
COMPARISONS = LOGS / 'comparisons'


def new_batch_dir(experiment, *, smoke=False):
    """只生成路径。由训练调度器在正式启动时独占创建该目录。"""
    root = LOGS / 'smoke_tests' if smoke else LOGS
    return root / experiment / datetime.now().strftime('%Y%m%d-%H%M%S-%f')


def ablation_batches(campaign):
    """一轮消融按环境分批运行。兼容原先的十位实验编号和新版时间戳。"""
    if re.fullmatch(r'[0-9]{10}', campaign):
        batches = sorted(LOGS.glob(f't{campaign}_*'))
    elif re.fullmatch(r'[0-9]{8}-[0-9]{6}-[0-9]{6}', campaign):
        batches = sorted((LOGS / 'Ablation' / campaign).glob('batch_*'))
    else:
        raise ValueError(f'无效的消融批次编号 {campaign!r}')
    if not batches:
        raise FileNotFoundError(f'找不到消融批次 {campaign}')
    return batches
