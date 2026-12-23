"""统一实验记录。每个训练目录只读一次，短重放只提供 488 次的独立评估。"""
import csv
import json
import os
import sys
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import numpy as np
from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]))
from PPO2_utils import device_mode
LOG = ROOT/'logs'
DATA = ROOT/'data'
FIG = ROOT/'figures'
WALK = ROOT.parent/'walker'
BENCH = ROOT.parent/'benchmark'/'logs'
# 仅使用正式单环境基线。后续测速短跑也以 batch_P4 开头，不能作为重复的训练种子。
BENCH_BASELINES = {
    ('sea', 'MLP42'): BENCH/'batch_P4_20261210-234900-451646',
    ('sea', 'P4'): BENCH/'batch_P4_Seaquest_84_20261211-134940-224125',
    ('shift', 'P4'): BENCH/'batch_P4_20261211-145710-796401',
}
VEC_BATCH = ROOT/'logs/vecenv_1214235649_20261214-235649-415406'
OLD = LOG/'followup_20261213-001228'
RECENT = LOG/'sea_humanoid_20261213_1652'
HUMAN_EXTRA = LOG/'humanoid_lr_kl_20261214_extra'
LUNAR = LOG/'lunar_kl_20261213_1627'
WALKER_EXTRA = ROOT/'logs/walker_reward_extra_20261214-151120-409462'
WALKER_OBS = ROOT/'logs/walker_obs_extra_20261214-173159-870266'
SEA_EXTRA = ROOT/'logs/seaquest_10m_20261214'
SEA_CNN_ADDED = ROOT/'logs/Seaquest10M/20261215-151649-813004'
GRID_EXTRA = LOG/'MultiRoomN6/20261216-152636-281511'
SHIFT = ROOT/'logs/distshift_20261213-235305-712055'
SB3 = ROOT/'logs/sb3shift_20261213-235742-845013'
SHIFT_ARMS = ('P4','Ortho','Tanh','LinearLR','AdaptiveKL','Count','CountGlobal','Entropy01')
HISTORY_LABELS = {
    'A':'A · 固定 LR · 熵 0.01', 'E':'E · 固定 LR · 熵 0.001', 'B':'B · 固定 LR · 熵 0',
    'C':'C · 衰减 LR · 熵 0.01', 'F':'F · 衰减 LR · 熵 0.001', 'D':'D · 衰减 LR · 熵 0',
    'P2':'P2 · 线性均值 + clip','P3':'P3 · tanh 均值 + tanh','P4':'P4 · 线性均值 + tanh',
    'P4_entropy_0001':'P4-E · P4 + 熵 0.001','V2':'V2 · 单环境 · GAE 256','V3':'V3 · 8 环境 × 256'
}
NAMES = dict(lunar='LunarLander-v3', walker='BipedalWalker-v3', human='Humanoid-v5',
             grid='MiniGrid-MultiRoom-N6-v0', sea='ALE/Seaquest-v5', shift='MiniGrid-DistShift1-v0',
             history='Walker 历史专题')
SHORT = dict(lunar='LunarLander', walker='BipedalWalker', human='Humanoid',
             grid='MultiRoom N6', sea='Seaquest', shift='DistShift', history='Walker 专题')
ORDER = ['P4','ObsRMS','RewardRMS','Ortho','LinearLR','Tanh','ActorHead','AdamEps','Std05',
         'LogStdM1','AdaptiveKL','ObsRMS_AdaptiveKL','ObsRMS_LR4e-5','ObsRMS_Std05','Count',
         'CountGlobal','CNN84','MLP42','Entropy01','SB3','VecEnv']
HIST = ['A','E','B','C','F','D','P2','P3','P4','P4_entropy_0001','V2','V3']
CONTROL = {'ObsRMS_AdaptiveKL':'ObsRMS','ObsRMS_LR4e-5':'ObsRMS','ObsRMS_Std05':'ObsRMS','CountGlobal':'Count'}
HCONTROL = {'E':'A','B':'E','C':'A','F':'C','D':'F','P2':'B','P3':'B','P4':'P2',
            'P4_entropy_0001':'P4','V2':'P4','V3':'V2'}
DISPLAY = {'Entropy01':'熵 0.01','SB3':'SB3 2.8.0 复跑','CNN84':'P4 + CNN','MLP42':'P4 · MLP42','ObsRMS_LR4e-5':'ObsRMS + LR 4e−5',
           'ObsRMS_AdaptiveKL':'ObsRMS + AdaptiveKL','ObsRMS_Std05':'ObsRMS + Std05',
           'P4_entropy_0001':'P4 + 熵 0.001'}
SEA_LABELS = {'P4': 'P4 · MLP84', 'VecEnv': 'VecEnv · MLP84'}
def label(env,name):
    if env=='history': return HISTORY_LABELS[name]
    if env=='sea' and name in SEA_LABELS: return SEA_LABELS[name]
    return DISPLAY.get(name,name)
def read(path):
    return path.read_text(encoding='utf-8-sig')
def obj(path):
    return json.loads(read(path))
def records(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def write_csv(name, rows):
    with (DATA/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
def dump(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf8')
def rel(path):
    return Path(os.path.relpath(path,ROOT)).as_posix()
def group(runs,env,complete=True):
    result = {}
    for name in HIST if env=='history' else ORDER:
        v=sorted([r for r in runs if r['env']==env and r['algo']==name and (r['done'] or not complete)],key=lambda r:r['seed'])
        if v: result[name]=v
    return result

def events(folder):
    values=defaultdict(list)
    for f in sorted(folder.glob('events.out.tfevents.*')):
        for ev in LegacyEventFileLoader(str(f)).Load():
            for v in ev.summary.value:
                if v.HasField('simple_value'):
                    values[v.tag].append((ev.step,v.simple_value,ev.wall_time))
    return values

def moments(rows):
    a=np.array(rows,float)
    return dict(mean=a.mean(),sd=a.std(ddof=1) if len(a)>1 else None,
                variance=a.var(ddof=1) if len(a)>1 else None)

def parse_run(folder,env,algo,seed):
    c=obj(folder/'config.json')
    assert c['seed']==seed and c['id']==NAMES[env] and c['iteration_eval']['interval']==1
    assert device_mode(c) == 'cpu' and c['cpu_threads']==1 and c['PPO']['eval_episodes']==1
    n=c['num_iterations']
    assert c['PPO']['horizon']==2048
    file=folder/'ppo_metrics.json'
    done=file.exists()
    data=obj(file) if done else None
    if not done and algo!='CNN84':
        raise ValueError(f'Incomplete run {folder}')
    tags=events(folder) if c.get('diagnostics') or env=='grid' or not done else {}
    if done:
        assert (folder/'model_final.pth').is_file()
        assert data['eval_seeds']==list(range(91000,91030)) and data['training_seed']==seed
        y=data['online_returns']
        fixed=data['fixed_seed_returns']
        assert len(y)==n and len(fixed)==30 and np.isfinite(y+fixed).all()
        np.testing.assert_allclose([y[-1],np.mean(y[-50:]),np.mean(fixed)],
                                   [data['last_update_return'],data['last_50_mean'],data['fixed_seed_mean']])
        minutes=data['minutes']
    else:
        pts=tags['Eval/Average Return']
        assert [p[0] for p in pts]==list(range(len(pts)))
        y=[p[1] for p in pts[1:]]
        minutes=(pts[-1][2]-pts[0][2])/60
        fixed=[]
    if tags:
        np.testing.assert_allclose([p[1] for p in tags['Eval/Average Return'] if p[0]>0],y)
    meta=dict(env=env,algo=algo,seed=seed,steps=n,done=done,minutes=minutes,y=y,fixed=fixed,
              path=rel(folder),ref=CONTROL.get(algo,'P4'),early=None)
    if env=='shift':
        extra=obj(folder/'extra_eval.json')
        assert extra['evaluation_environment']=='MiniGrid-DistShift2-v0' and extra['eval_seeds']==data['eval_seeds']
        assert len(extra['returns'])==30 and np.isfinite(extra['returns']).all()
        meta['transfer']=extra['returns']
    if env=='grid':
        train=[v[1] for v in tags['Episode Reward']]
        meta.update(train_wins=sum(x>0 for x in train),train_n=len(train))
    return meta,tags,c

def diagnostics(meta,tags):
    n=len(meta['y'])
    if 'Policy/KL_old_new' not in tags: return []
    names={'kl':'Policy/KL_old_new','approx':'Policy/ApproxKL','clip':'Policy/ClipFraction',
           'entropy':'Policy/Entropy','actor_grad':'Gradient/Actor','critic_grad':'Gradient/Critic',
           'ev':'Value/ExplainedVariance','lr':'LearningRate/Actor','bound':'Policy/NearBoundFraction'}
    names.update({t.split('/')[-1]:t for t in tags if t.startswith('Policy/Std_')})
    windows={'early':(1,min(488,n)), 'late':(max(1,n-49),n), 'full':(1,n)}
    result=[]
    for region,(left,right) in windows.items():
        summary={k:meta[k] for k in ('env','algo','seed','done')}
        summary.update(period=region,first=left,last=right)
        for key,tag in names.items():
            v=[value for step,value,_ in tags.get(tag,[]) if left<=step<=right]
            if v:
                summary[key]=float(np.mean(v) if key=='bound' else np.median(v))
                if key=='kl':
                    assert np.isfinite(v).all()
                    summary['kl_max']=max(v)
        std=[v for k,v in summary.items() if k.startswith('Std_')]
        if std: summary['std']=float(np.mean(std))
        result.append(summary)
    return result

def completed_shift():
    """读取同一批的增量记录。旧 seed 0–2 只从 benchmark 加载一次。"""
    extra={}
    for path in sorted(SHIFT.glob('*/seed_*/*/*/extra_eval.json')):
        cfg=obj(path.with_name('config.json'))
        name,seed=cfg['algo'],cfg['seed']
        assert cfg['id']==NAMES['shift'] and cfg['num_iterations']==245
        assert name in SHIFT_ARMS and seed in range(5) and (name,seed) not in extra
        extra[name,seed]=path.parent
    return extra


def sb3_shift(seed):
    path=SB3/NAMES['shift']/f'seed_{seed}'/'SB3'
    if not (path/'results.json').exists():
        return None
    c=obj(path/'config.json')
    data=obj(path/'results.json')
    n=c['num_iterations']
    assert c['algo']=='SB3' and c['seed']==seed and c['id']==NAMES['shift'] and c['version']=='2.8.0'
    assert c['state_dim']==984 and c['action_dim']==7 and (path/'model_final.zip').is_file()
    assert data['eval_seeds']==list(range(91000,91030)) and data['target']=='MiniGrid-DistShift2-v0'
    assert len(data['fixed'])==len(data['transfer'])==30 and len(data['y'])==n==245
    assert n*c['horizon']==data['steps']==501760
    assert np.isfinite(data['y']+data['fixed']+data['transfer']).all()
    run=dict(env='shift',algo='SB3',seed=seed,steps=n,done=True,minutes=data['minutes'],
             y=data['y'],fixed=data['fixed'],transfer=data['transfer'],path=rel(path),ref='P4',early=None)
    return run,dict(env='shift',**c,eval_interval=1,path=rel(path))


def attach_early(runs):
    """读取 Humanoid 所有保存了第 488 次评估的方案，并验证短重放的训练前缀。"""
    summary={(r['algorithm'],int(r['seed'])):r for batch in (RECENT, HUMAN_EXTRA)
             for r in records(batch/'humanoid_488.csv')}
    for meta in runs:
        if meta['env']!='human': continue
        algo,seed=meta['algo'],meta['seed']
        src=ROOT/meta['path']/'eval_488.json'
        short=False
        if not src.exists():
            paths=list((OLD/'replay488'/NAMES['human']/f'seed_{seed}'/algo).glob('*/ppo_metrics.json'))
            if not paths:
                assert (algo,seed) not in summary
                continue
            src,=paths
            short=True
        ev=obj(src)
        assert ev['iterations']==488 and ev['eval_seeds']==list(range(91000,91030))
        if short:
            assert ev['algorithm']==algo and ev['training_seed']==seed
            assert ev['online_returns']==meta['y'][:488]
        values=ev['fixed_seed_returns']
        assert len(values)==30 and np.isfinite(values).all()
        avg=float(np.mean(values))
        np.testing.assert_allclose(avg,ev['fixed_seed_mean'])
        if (algo,seed) in summary:
            saved=summary.pop((algo,seed))
            assert short==(saved['replayed']=='True')
            np.testing.assert_allclose(avg,float(saved['fixed_seed_mean']))
        meta.update(early=avg,fixed_488=values,path_488=rel(src))
    assert not summary


def effective_config(cfg):
    """每行表示实际的迭代训练配置，另存按回合训练时才读取的旧间隔。"""
    assert cfg['num_iterations'] is not None
    return {**cfg['PPO'], 'episode_eval_interval':cfg['PPO']['eval_interval'],
            'eval_interval':cfg['iteration_eval']['interval'], 'num_iterations':cfg['num_iterations'],
            'use_gpu':device_mode(cfg) != 'cpu', 'cpu_threads':cfg['cpu_threads'],
            'state_dim':cfg['s_dim'], 'action_dim':cfg['a_dim']}


def collect():
    folders={}
    def add(folder,env,algo,seed):
        key=env,algo,seed
        assert key not in folders,key
        folders[key]=folder
    for base in [*sorted(LOG.glob('t121*')),OLD,LUNAR,RECENT]:
        for path in sorted(base.glob('*/seed_*/*/*/ppo_metrics.json')):
            r=obj(path)
            key=next(k for k,v in NAMES.items() if r['environment']==v)
            add(path.parent,key,r['algorithm'],r['training_seed'])
    for (env,algo),folder in BENCH_BASELINES.items():
        for seed in range(3):
            path, = (folder/NAMES[env]/f'seed_{seed}'/'PPO').glob('*/ppo_metrics.json')
            r = obj(path)
            cfg = obj(path.with_name('config.json'))
            assert (r['environment'],r['training_seed'],r['algorithm']) == (NAMES[env],seed,'PPO'), path
            assert cfg['num_iterations'] == (2442 if env=='sea' else 245), path
            if env=='sea':
                assert cfg['s_dim'] == (7056 if algo=='MLP42' else 28224), path
            add(path.parent,env,algo,seed)
    for path in (RECENT/NAMES['sea']).glob('seed_*/CNN84/*/config.json'):
        add(path.parent,'sea','CNN84',obj(path)['seed'])
    # 两个新增种子在两个预算均复评并校验通过后，一并纳入报告。
    if all((SEA_CNN_ADDED / NAMES['sea'] / f'seed_{s}/CNN84/verified.json').is_file() for s in (3,4)):
        ref = obj(folders['sea','CNN84',0] / 'config.json')
        for seed in (3,4):
            path, = (SEA_CNN_ADDED / '5M' / NAMES['sea'] / f'seed_{seed}/CNN84').glob('*/ppo_metrics.json')
            cfg = obj(path.with_name('config.json'))
            for key in ('PPO','tricks','num_iterations','seaquest_frame_size','s_dim','a_dim',
                        'final_eval_seeds','iteration_eval','cpu_threads'):
                assert cfg[key] == ref[key], (path, key)
            assert device_mode(cfg) == device_mode(ref)
            assert cfg['algo'] == 'CNN84' and obj(path)['algorithm'] == 'CNN84'
            add(path.parent, 'sea', 'CNN84', seed)
    # 只读各批新增的训练目录，计划中复用的模型已经由上面的循环收录。
    supplements = [('walker','RewardRMS',WALKER_EXTRA), ('walker','ObsRMS',WALKER_OBS),
                   ('human','LinearLR',HUMAN_EXTRA), ('human','AdaptiveKL',HUMAN_EXTRA)]
    # 14 份最终复评全部齐备后一起入表。VecEnv 的两个追加种子来自原向量批次。
    grid_log=GRID_EXTRA/'batch.log'
    if grid_log.is_file() and 'FINISHED completed=14/14 failed=[]' in read(grid_log):
        single=[a for e,a,s in folders if e=='grid' and s==0]
        assert len(single)==7 and 'VecEnv' not in single
        supplements.extend(('grid',algo,GRID_EXTRA) for algo in single)
    for env,algo,batch in supplements:
        extra=sorted((batch/NAMES[env]).glob(f'seed_*/{algo}/*/ppo_metrics.json'))
        assert [obj(p)['training_seed'] for p in extra]==[3,4], (batch,algo)
        base=obj(folders[env,algo,0]/'config.json')
        for path in extra:
            result=obj(path)
            seed=result['training_seed']
            cfg=obj(path.parent/'config.json')
            assert (result['algorithm'], cfg['seed'])==(algo, seed)
            assert all(cfg[k]==base[k] for k in ('PPO','tricks','num_iterations','final_eval_seeds','iteration_eval'))
            if env=='human':
                assert cfg['checkpoint_eval']==488 and (path.parent/'eval_488.json').is_file()
            if env=='grid':
                assert cfg['env_seeds']==[seed] and cfg['num_envs']==1 and not cfg['use_speed']
                assert cfg['algo']==algo and cfg['diagnostics']==base.get('diagnostics',False)
                assert all(cfg[k]==base[k] for k in ('s_dim','a_dim'))
            add(path.parent,env,algo,seed)
    # 仅收录指定正式批次。追加的种子与前三个种子的模型都在同一目录树中。
    for env, name in NAMES.items():
        if env == 'history':
            continue
        for seed in range(5):
            file, = (VEC_BATCH / name / f'seed_{seed}' / 'VecEnv').glob('*/ppo_metrics.json')
            cfg = obj(file.with_name('config.json'))
            ref = obj(folders[env, 'P4', 0] / 'config.json')
            assert cfg['algo'] == 'VecEnv' and obj(file)['algorithm'] == 'VecEnv'
            assert cfg['tricks']['num_envs'] == 8
            assert cfg['env_seeds'] == [seed + 10_000*i for i in range(8)]
            for key in ('PPO', 'iteration_eval', 'num_iterations', 's_dim', 'a_dim',
                        'squash_gaussian_action', 'seaquest_frame_size'):
                assert cfg.get(key) == ref.get(key), (file, key)
            add(file.parent, env, 'VecEnv', seed)
    extras=completed_shift()
    for (name,seed),folder in extras.items():
        # 在训时只有所需的配对模型都已完成才展示。
        ref=CONTROL.get(name,'P4')
        if name!='P4' and (ref,seed) not in extras and ('shift',ref,seed) not in folders: continue
        if seed>=3 and ('P4',seed) not in extras: continue
        add(folder,'shift',name,seed)
    for s in range(3):
        a,b=[obj(folders['sea',k,s]/'config.json') for k in ('P4','CNN84')]
        assert a['PPO']==b['PPO'] and a['s_dim']==b['s_dim']==28224
        assert a['num_iterations']==b['num_iterations']==2442 and b['tricks']['cnn']
    runs,diag,configs=[],[],[]
    for (env,algo,seed),folder in folders.items():
        meta,tags,c=parse_run(folder,env,algo,seed)
        runs.append(meta)
        diag.extend(diagnostics(meta,tags))
        configs.append(dict(env=env,algo=algo,seed=seed,**effective_config(c),**c.get('tricks',{}),path=rel(folder)))
    attach_early(runs)
    print('主实验记录',len(runs),flush=True)
    for seed in range(5):
        pair=sb3_shift(seed)
        if pair and ('shift','P4',seed) in folders:
            runs.append(pair[0])
            configs.append(pair[1])
    sys.path.insert(0,str(WALK))
    from plot_walker_overview import load_runs
    settings,previous=load_runs()
    for (algo,seed),(job,series,mins) in previous.items():
        folder=Path(job['checkpoint']).parent
        runs.append(dict(env='history',algo=algo,seed=seed,steps=2000,done=True,minutes=mins,
                         y=series[1:].tolist(),fixed=job['returns'],path=rel(folder),early=None,
                         ref=HCONTROL.get(algo,'A')))
        configs.append(dict(env='history',algo=algo,seed=seed,**effective_config(obj(folder/'config.json')),
                            **{k:v for k,v in settings[algo].items() if k!='ent_weight'},path=rel(folder)))
    # 旧专题与主表共用 3、4，不创造新的独立训练。保留各批各自的线上回报。
    history=group(runs,'history')['P4']
    main=group(runs,'walker')['P4']
    assert [r['seed'] for r in history]==list(range(5))
    assert [r['seed'] for r in main]==[0,1,2]
    for current,old in zip(main,history):
        assert current['steps']==old['steps'] and current['fixed']==old['fixed']
    for old in history[3:]:
        runs.append(dict(old,env='walker',ref='P4',reused=True))
        cfg=next(r for r in configs if r['path']==old['path'])
        configs.append(dict(cfg,env='walker',reused=True))
    for env in NAMES:
        print(env,{k:len(v) for k,v in group(runs,env,False).items()},flush=True)
    write_csv('diagnostics.csv',diag)
    write_csv('hyperparameters.csv',configs)
    dump(DATA/'runs.json',dict(at=datetime.now().strftime('%Y-%m-%d %H:%M'),runs=runs,settings=settings,diag=diag))
    for filename in ('walker_outcomes.csv','boundary_models.csv'):
        (DATA/filename).write_bytes((OLD/filename).read_bytes())
    return runs

if __name__=='__main__':
    collect()
