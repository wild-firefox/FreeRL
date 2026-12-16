"""用公开 SB3 2.8.0 的默认 PPO 在相同 DistShift 观测、评估和预算下复跑。"""
import argparse
import sys
import json
from pathlib import Path
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from config import PPO_COBFIG
from train_batch import run_batch
from experience.trick.experiments.log_paths import new_batch_dir
from experience.trick.train_tricks import HERE
from experience.trick.experiments.experiment_config import SHIFT as ENV, SHIFT_UPDATES as UPDATES, ALL_SEEDS as SEEDS
from experience.benchmark.benchmark_envs import make_env


def evaluate(model, env, seed=None):
    state, _ = env.reset(seed=seed)
    total=0.
    while True:
        action,_=model.predict(state,deterministic=True)
        state,reward,terminated,truncated,_=env.step(int(action.item()))
        total+=float(reward)
        if terminated or truncated:
            return total


def train_reference(env_id, algo, seed, *, agent_class, log_root, num_iterations):
    import torch
    import stable_baselines3 as sb3
    from stable_baselines3.common.callbacks import BaseCallback

    if sb3.__version__!='2.8.0':
        raise RuntimeError(f'Expected stable-baselines3 2.8.0, got {sb3.__version__}')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out=HERE/log_root/env_id/f'seed_{seed}'/algo
    out.mkdir(parents=True,exist_ok=False)
    def save(name,data):
        f=out/name
        tmp=f.with_suffix('.tmp')
        tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
        tmp.replace(f)

    with make_env(env_id) as train, make_env(env_id) as online:
        online.reset(seed=seed)
        model=agent_class('MlpPolicy',train,seed=seed,device='cpu')
        assert model.n_steps==2048 and model.n_envs==1
        cfg=dict(id=env_id,algo=algo,version=sb3.__version__,seed=seed,num_iterations=num_iterations,
                 cpu_threads=1,use_gpu=False,horizon=model.n_steps,mini_batch_size=model.batch_size,
                 K_epochs=model.n_epochs,gamma=model.gamma,lam=model.gae_lambda,
                 clip_epsilon=model.clip_range(1.0),p_lr=model.learning_rate,v_lr=model.learning_rate,
                 value_loss_coef=model.vf_coef,ent_weight=model.ent_coef,
                 state_dim=int(train.observation_space.shape[0]),action_dim=int(train.action_space.n),
                 policy_mlp_dim=64,activation=model.policy.activation_fn.__name__)
        save('config.json',cfg)
        scores=[]
        class AfterUpdate(BaseCallback):
            def _on_step(self):
                return True

            def record(self):
                step=self.num_timesteps//model.n_steps
                if self.num_timesteps%model.n_steps or step!=len(scores):
                    raise ValueError('Expected exactly one evaluation per completed rollout update')
                scores.append(evaluate(self.model,online))
                print(f'update={step} return={scores[-1]:.6f}',flush=True)

            def _on_rollout_start(self):
                # 新批采样开始时，上一批的所有优化已经结束。第 0 项是初始策略。
                self.record()

            def _on_training_end(self):
                self.record()

        start=perf_counter()
        model.learn(total_timesteps=num_iterations*model.n_steps,callback=AfterUpdate())
        minutes=(perf_counter()-start)/60
        assert len(scores)==num_iterations+1
        assert model.num_timesteps==2048*num_iterations
        model.save(out/'model_final.zip')
    frozen=agent_class.load(out/'model_final.zip',device='cpu')
    seeds=list(PPO_COBFIG['final_eval_seeds'])
    with make_env(env_id) as source,make_env('MiniGrid-DistShift2-v0') as target:
        fixed=[evaluate(frozen,source,i) for i in seeds]
        transfer=[evaluate(frozen,target,i) for i in seeds]
    save('results.json',dict(y=scores[1:],initial=scores[0],minutes=minutes,eval_seeds=seeds,
                             fixed=fixed,transfer=transfer,steps=model.num_timesteps,
                             target='MiniGrid-DistShift2-v0'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    ok=run_batch(train_reference,{'SB3':'stable_baselines3'},{ENV:2 if args.smoke else UPDATES},
                 (0,) if args.smoke else SEEDS,args.workers,by_iteration=True,
                 batch_dir=new_batch_dir('SB3_DistShift', smoke=args.smoke),project_dir=HERE)
    raise SystemExit(int(not ok))
