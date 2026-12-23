"""DistShift1 的独立消融入口。训练结束只用最终权重评估 DistShift2。"""
import argparse
import sys
import json
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from config import PPO_COBFIG
from experience.trick.train_tricks import HERE, train_one
from train_batch import run_batch
from experience.trick.experiments.log_paths import new_batch_dir
from experience.trick.experiments.experiment_config import (
    SHIFT as ENV, SHIFT_UPDATES as UPDATES, ALL_SEEDS as SEEDS, DISTSHIFT_VARIANTS as ALGORITHMS, SEEDS as BASE_SEEDS,
)
from experience.benchmark.train_benchmark import report_distshift_transfer
from experience.trick.trick_config import BASE_SWITCHES, VARIANTS, PPO_OVERRIDES

PREVIOUS = HERE.parent/'benchmark'/'logs'/'batch_P4_20261211-145710-796401'


def read(file):
    return json.loads(file.read_text(encoding='utf-8-sig'))


def validate(folder, algo, seed, n, previous=False):
    from PPO2_utils import device_mode

    cfg = read(folder/'config.json')
    cfg['device_mode'] = device_mode(cfg)
    metrics = read(folder/'ppo_metrics.json')
    transfer = read(folder/'extra_eval.json')
    expected = dict(id=ENV, algo='PPO' if previous else algo, seed=seed,
                    num_iterations=n, s_dim=984, a_dim=7, discrete=True,
                    PPO={**PPO_COBFIG['PPO'], **PPO_OVERRIDES.get(algo,{})})
    for k in ['device_mode','cpu_threads','iteration_eval','squash_gaussian_action']:
        expected[k] = PPO_COBFIG[k]
    for k,value in expected.items():
        if cfg[k]!=value:
            raise ValueError(f'{folder}: different {k}')
    if cfg.get('tricks',BASE_SWITCHES)!={**BASE_SWITCHES,**VARIANTS[algo]}:
        raise ValueError(f'{folder}: different switches')
    if not (cfg['final_eval_seeds']==metrics['eval_seeds']==transfer['eval_seeds']==list(range(91000,91030))
            and len(metrics['online_returns'])==n and len(transfer['returns'])==len(metrics['fixed_seed_returns'])==30
            and transfer['evaluation_environment']=='MiniGrid-DistShift2-v0' and (folder/'model_final.pth').exists()):
        raise ValueError(f'Incomplete evaluation: {folder}')


def baseline(seed):
    f, = (PREVIOUS/ENV/f'seed_{seed}'/'PPO').glob('*/ppo_metrics.json')
    validate(f.parent,'P4',seed,UPDATES,previous=True)
    return f.parent


def train_pair(env_id, algo, seed, *, agent_class, log_root, num_iterations):
    if num_iterations==UPDATES and algo=='P4' and seed in BASE_SEEDS:
        print('REUSE',baseline(seed),flush=True)
        return
    agent=train_one(env_id,algo,seed,agent_class=agent_class,log_root=log_root,
                    num_iterations=num_iterations,run_options={'diagnostics':True})
    report_distshift_transfer(agent)
    validate(Path(agent.config['log_dir']),algo,seed,num_iterations)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--smoke',action='store_true',help='单次更新，验证训练和跨图复评，单独保存')
    args=parser.parse_args()
    for seed in BASE_SEEDS:
        print('Verified baseline',baseline(seed),flush=True)
    methods=('Entropy01',) if args.smoke else ALGORITHMS
    ok=run_batch(train_pair,dict.fromkeys(methods,'experience.trick.PPO2'),
                 {ENV:1 if args.smoke else UPDATES},(0,) if args.smoke else SEEDS,
                 args.workers,by_iteration=True,batch_dir=new_batch_dir('DistShift', smoke=args.smoke),
                 project_dir=HERE)
    raise SystemExit(int(not ok))
