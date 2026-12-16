"""从项目自己训练的最终权重复查两张地图的终止原因。请勿用来加载不可信的模型。"""
import csv
import json
from pathlib import Path
import sys

import torch
from stable_baselines3 import PPO

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parents[1]))
from experience.benchmark.benchmark_envs import make_env
from experience.trick.PPO2 import PolicyModel

SOURCE='MiniGrid-DistShift1-v0'
TARGET='MiniGrid-DistShift2-v0'
TABLE=ROOT/'data/shift_replay.csv'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def policy(row):
    folder=ROOT/row['path']
    cfg=read(folder/'config.json')
    assert cfg['id']==SOURCE and cfg['seed']==row['seed']
    if row['algo']=='SB3':
        model=PPO.load(folder/'model_final.zip',device='cpu')
        assert model.num_timesteps==501760
        return lambda obs:int(model.predict(obs,deterministic=True)[0].item())
    model=PolicyModel(cfg).eval()
    state=torch.load(folder/'model_final.pth',map_location='cpu',weights_only=False)
    assert state['training_env_steps']==501760
    model.P.load_state_dict(state['P_state_dict'])
    return lambda obs:int(model.pi(torch.as_tensor(obs).unsqueeze(0),return_mean=True).item())


def rollout(env,act,seed):
    obs,_=env.reset(seed=seed)
    total=0.0
    actions=[]
    while True:
        a=act(obs)
        actions.append(a)
        obs,reward,terminated,truncated,_=env.step(a)
        total+=reward
        if terminated or truncated:
            cell=env.unwrapped.grid.get(*env.unwrapped.agent_pos)
            end=cell.type if terminated else 'timeout'
            assert end in ('goal','lava','timeout') and (end=='goal')==(total>0)
            return end,total,actions


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows=[r for r in read(ROOT/'data/runs.json')['runs'] if r['env']=='shift']
    output=[]
    with make_env(SOURCE) as src, make_env(TARGET) as dst:
        for r in rows:
            act=policy(r)
            rec=dict(algorithm=r['algo'],seed=r['seed'])
            for env,key in [(src,'fixed'),(dst,'transfer')]:
                # 确定性、无隐状态策略。相同观测只做一次前向，逐回合重置模拟器。
                cache={}
                def choose(obs):
                    signature=obs.tobytes()
                    if signature not in cache:
                        cache[signature]=act(obs)
                    return cache[signature]
                assert len(r[key])==30
                outcomes=set()
                for i,expected in enumerate(r[key]):
                    end,total,actions=rollout(env,choose,91000+i)
                    assert abs(total-expected)<1e-6,(rec,key,i,expected,total)
                    outcomes.add((end,total,tuple(actions)))
                assert len(outcomes)==1,(rec,key,'same layout, deterministic policy changed path')
                rec[key+'_end']=end
                rec[key+'_return']=total
                rec[key+'_steps']=len(actions)
                rec[key+'_actions']=' '.join(map(str,actions))
            output.append(rec)
    tmp=TABLE.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]))
        w.writeheader()
        w.writerows(output)
    tmp.replace(TABLE)
    print(f'核对 {len(rows)} 份最终权重，共 {60*len(rows)} 个回合。两张图各自的 30 条动作序列均相同。')


if __name__=='__main__':
    main()
