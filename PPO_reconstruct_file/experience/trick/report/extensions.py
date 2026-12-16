"""补跑与旧批次的交界。主表保留相同步数，续训仅作为同一模型的第二个观测点。"""
from datetime import datetime

import numpy as np

from collect import DATA, records, NAMES, SHORT, SEA_EXTRA, SEA_CNN_ADDED, WALKER_EXTRA, group, events, obj, dump, rel, write_csv
from plots import plt, save, grid, rolling, ORANGE, TEAL, INK, PALETTE
from tables import table, fmt

START = 2442
END = 4883
STEP = 2048


def gpu_costs(runs):
    """汇总两段单进程短测和同卡三进程短测，不将计时副本计入训练种子数。"""
    samples=records(DATA/'seaquest_gpu_timing.csv')
    def segment(mode,first):
        return [s for s in samples if s['mode']==mode and int(s['update'])>=first]
    def mean_seconds(rows,field='total'):
        return np.mean([float(s[field]) for s in rows])
    start=segment('single_start',1)
    early=segment('single_start',6)
    late=segment('single_late',2445)
    parallel=segment('parallel',2443)
    assert (len(start),len(early),len(late),len(parallel))==(24,19,10,24)
    elapsed=max(float(s['wall_end']) for s in parallel)-min(float(s['wall_start']) for s in parallel)
    cnn=obj(DATA/'extensions.json')['sea']
    if all(r['done'] for r in cnn):
        cpu_seconds=np.mean([r['minutes'] for r in cnn])*60
        cpu_row=['FreeRL · 275HX CPU',f'{len(cnn)} 个种子各 {END*STEP:,} 步',
                 f'{END*STEP/cpu_seconds:.0f} / 种子',f'{cpu_seconds/3600:.2f} 小时 / 种子，实测']
    else:
        cpu_seconds=np.mean([r['minutes'] for r in group(runs,'sea')['CNN84']])*60
        cpu_row=['FreeRL · 275HX CPU',f'每种子 {START*STEP:,} 步',
                 f'{START*STEP/cpu_seconds:.0f} / 种子','等全部种子跑满后汇总']
    public=records(DATA/'seaquest_cleanrl_runs.csv')
    seconds=np.mean([float(r['runtime_seconds']) for r in public])
    steps=int(public[0]['global_step'])
    # 保留开局长评估，之后两段分别采用各自短测窗口的平均值。
    single=(mean_seconds(start)*len(start)+(START-len(start))*mean_seconds(early)+(END-START)*mean_seconds(late))
    stats=[
        cpu_row,
        ['FreeRL · RTX 5070 Laptop 单进程','第 6–24 次更新',f'{STEP/mean_seconds(early):.0f} / 种子',f'约 {single/3600:.1f} 小时 / 种子，分段估计'],
        ['FreeRL · 同卡三个进程','每个进程 8 次更新',f'{len(parallel)*STEP/elapsed:.0f} 合计',f'约 {elapsed*END/8/3600:.1f} 小时跑完三个，短测外推'],
        ['CleanRL · EnvPool + JAX',f'每种子 {steps:,} 步',f'{steps/seconds:,.0f} / 种子',f'{seconds/60:.2f} 分钟 / 种子，公开实测']]
    return table(['实现与设备','吞吐量取样范围','训练步 / 秒','每种子约千万步的墙钟时间'],stats)


def snapshot(runs):
    sea = []
    for base in group(runs, 'sea')['CNN84']:
        seed = base['seed']
        root = SEA_EXTRA if seed < 3 else SEA_CNN_ADDED
        folder = root / NAMES['sea'] / f'seed_{seed}' / 'CNN84'
        progress = obj(folder/'progress.json')
        assert progress['seed']==seed and progress['target']==END
        assert progress['steps']==STEP*progress['updates']
        assert START < progress['updates'] <= END
        done = (folder/'verified.json').is_file()
        if done:
            metrics = obj(folder/'ppo_metrics.json')
            assert metrics['training_seed']==seed and metrics['eval_seeds']==list(range(91000,91030))
            y = metrics['online_returns']
            fixed = metrics['fixed_seed_returns']
            assert len(y)==END and len(fixed)==30 and (folder/'model_final.pth').is_file()
            np.testing.assert_allclose([y[-1],np.mean(y[-50:]),np.mean(fixed)],
                [metrics['last_update_return'],metrics['last_50_mean'],metrics['fixed_seed_mean']])
            assert progress['updates']==END and progress['minutes']==metrics['minutes']
        else:
            # 只取进度文件和磁盘上已刷新的事件共有的前缀，忽略尚在写入的最新一步。
            pts = events(folder)['Eval/Average Return']
            pts = [p for p in pts if 0<p[0]<=progress['updates']]
            assert [p[0] for p in pts]==list(range(1,len(pts)+1))
            y, fixed = [p[1] for p in pts], []
        assert len(y)>=START and y[:START]==base['y'] and np.isfinite(y+fixed).all()
        assert progress['minutes']>=base['minutes']
        sea.append(dict(seed=seed, suffix=y[START:], fixed=fixed, done=done,
                        minutes=progress['minutes'], time=progress['time'], path=rel(folder)))
    assert [r['seed'] for r in sea] in ([0,1,2], [0,1,2,3,4])
    walker = []
    for path in sorted((WALKER_EXTRA/NAMES['walker']).glob('seed_*/RewardRMS/*/config.json')):
        seed = obj(path)['seed']
        ev = events(path.parent)['Eval/Average Return']
        walker.append(dict(seed=seed, updates=ev[-1][0], path=rel(path.parent)))
    assert [r['seed'] for r in walker]==[3,4]
    dump(DATA/'extensions.json', dict(at=datetime.now().strftime('%Y-%m-%d %H:%M'),sea=sea,walker=walker))


def costs(runs,scores):
    cases = [
        ('shift','P4','换地图后还会避险吗'),
        ('lunar','P4','离散控制和输入量纲'),
        ('grid','P4','首次成功、探索与记忆'),
        ('walker','P4','步态、动作分布与失败原因'),
        ('human','P4','高维连续控制和更新稳定性'),
        ('sea','CNN84','图像、动作重复及长期得分'),
        ('sea','P4','同分辨率下的 MLP 对照'),
    ]
    values = []
    for env,algo,question in cases:
        rows=group(runs,env)[algo]
        minutes=[r['minutes'] for r in rows]
        steps=rows[0]['steps']*STEP
        model=SHORT[env] + ((' · CNN84' if algo=='CNN84' else ' · MLP84') if env=='sea' else '')
        values.append(dict(env=env,algo=algo,task=model,difficulty=sum(scores[env]),n=len(rows),
            steps=steps,minutes=np.mean(minutes),sd=np.std(minutes,ddof=1),
            minutes_per_million=np.mean(minutes)*1e6/steps,five_seed_hours=np.mean(minutes)*5/60,
            question=question))
    values.sort(key=lambda x:x['minutes'])
    write_csv('costs.csv',values)
    return table(['任务与网络','难度 / 10','种子数','每种子步数','实测分钟 ± SD','分 / 百万步','5 种子估计进程小时','最值得验证的问题'],
        [[v['task'],f"{v['difficulty']:.1f}",v['n'],f"{v['steps']:,}",f"{v['minutes']:.1f} ± {v['sd']:.1f}",
          f"{v['minutes_per_million']:.1f}",f"{v['five_seed_hours']:.2f}",v['question']] for v in values])


def walker_summary(runs,extra):
    methods=group(runs,'walker')
    p4, reward=methods['P4'],methods['RewardRMS']
    old=group(runs,'history')['P4']
    assert len(p4)==5 and len(reward) in (3,5)
    data=[]
    for model in p4:
        seed=model['seed']
        comp=next((r for r in reward if r['seed']==seed),None)
        data.append([seed,'专题复用' if model.get('reused') else '主实验',
            f"{model['last']:.2f}",f"{old[seed]['last']:.2f}",f"{model['tail']:.2f}",f"{model['score']:.2f}",
            f"{comp['score']:.2f}" if comp else '待复评',f"{comp['delta']:+.2f}" if comp else '—'])
    rows=table(['seed','主表 P4 来源','主表最后','专题最后','主表末 50','P4 固定 30','RewardRMS 固定 30','同种子差'],data)
    if len(reward)<5:
        progress='、'.join(f"seed {r['seed']} 到 {r['updates']:,} 次" for r in extra['walker'])
        note=f'补跑快照中 {progress}，各以 2,000 次为目标。两份固定复评都完成后再加入五种子比较。'
        status='Walker RewardRMS 三种子已入表，另两份训练记录单列。'
    else:
        gap=[r['delta'] for r in reward]
        note=(f"五种子固定 30 上，RewardRMS 为 **{fmt([r['score'] for r in reward])}**，"
              f"P4 为 **{fmt([r['score'] for r in p4])}**，配对差为 **{fmt(gap)}**，"
              f"{sum(x>0 for x in gap)}/5 提升。新增 seed 3、4 的平均差为 {np.mean(gap[3:]):+.2f}。")
        status='Walker P4 与 RewardRMS 均已完成五种子复评。'
    return rows+'\n\n'+note,status


def sea_plot(mlp,cnn,series):
    fig,(left,right)=plt.subplots(1,2,figsize=(15,5.3),layout='constrained',gridspec_kw={'width_ratios':[1.5,1]})
    border=START*STEP/1e6
    for ax in (left,right):
        grid(ax,'y')
        ax.axvline(border,color=INK,ls='--',lw=1)
        ax.set_xlabel('累计环境步数（百万）')
        ax.set_xlim(0,END*STEP/1e6)
    paired = [y for r,y in zip(cnn,series) if r['seed'] in {s['seed'] for s in mlp}]
    for label,raw,color in [('P4 · MLP84',[r['y'] for r in mlp],ORANGE),('P4 + CNN',paired,TEAL)]:
        n=min(map(len,raw))
        smoothed=np.stack([rolling(y[:n]) for y in raw])
        x=np.arange(1,n+1)*STEP/1e6
        m,sd=smoothed.mean(0),smoothed.std(0,ddof=1)
        left.fill_between(x,m-sd,m+sd,color=color,alpha=.15,lw=0)
        left.plot(x,m,label=label,color=color,lw=1.65)
    for i,y in enumerate(series):
        right.plot(np.arange(1,len(y)+1)*STEP/1e6,rolling(y),color=PALETTE[i+1],label=f'seed {i}',lw=1.35)
    left.set_ylabel('在线评估原始游戏分数')
    left.set_title('同分辨率对照    /    配对种子 0–2 均值 ± 1 SD',loc='left')
    right.set_title('P4 + CNN    /    同一训练的前后两段',loc='left')
    for ax in (left,right):
        ax.legend(frameon=False,ncol=3,loc='upper left')
        ax.margins(y=.14)
    fig.suptitle('Seaquest-v5    /    延长 CNN 的训练预算',fontsize=16,weight='bold')
    fig.supxlabel('最近 50 次更新的后向均值。虚线处保留模型、优化器与此前记录，游戏重新开局。曲线只绘至已记录的步数。',fontsize=10)
    save(fig,'seaquest_budget')


def sea_summary(runs,extra,draw):
    cnn=group(runs,'sea')['CNN84']
    rows,series=[],[]
    assert len(cnn)==len(extra['sea'])
    for base,new in zip(cnn,extra['sea']):
        assert new['seed']==base['seed'] and len(base['y'])==START
        y=base['y']+new['suffix']
        series.append(y)
        assert START<=len(y)<=END and (not new['done'] or len(y)==END)
        rows.append(dict(seed=base['seed'],prefix=START,updates=len(y),steps=len(y)*STEP,verified=new['done'],
            minutes=new['minutes'],added_minutes=new['minutes']-base['minutes'],base_fixed=base['score'],
            last=y[-1] if new['done'] else None,tail=np.mean(y[-50:]) if new['done'] else None,
            score=np.mean(new['fixed']) if new['done'] else None,
            change=np.mean(new['fixed'])-base['score'] if new['done'] else None,path=new['path']))
    if draw:
        sea_plot(group(runs,'sea')['P4'],cnn,series)
    write_csv('seaquest_budget.csv',rows)
    n=sum(r['verified'] for r in rows)
    total=len(rows)
    status=f"FreeRL 的 {total} 个 CNN 种子均记录到第 {min(map(len,series)):,} 次更新，已完成目标预算复评 {n}/{total}。左图只比较配对种子 0–2，右图逐一展示 CNN 种子。"
    detail=[[r['seed'],f"{r['updates']:,}",f"{r['steps']:,}",f"{r['minutes']:.1f}",f"{r['base_fixed']:.2f}",
             *[f"{r[k]:.2f}" if r[k] is not None else '待复评' for k in ('last','tail','score','change')]] for r in rows]
    if n==total:
        summary=[]
        for k in ('minutes','base_fixed','last','tail','score','change'):
            v=[r[k] for r in rows]
            summary.append(dict(metric=k,mean=np.mean(v),sd=np.std(v,ddof=1),variance=np.var(v,ddof=1)))
        detail.append(['均值 ± SD','4,883','10,000,384',*[fmt([r[k] for r in rows]) for k in ('minutes','base_fixed','last','tail','score','change')]])
        changes=[r['change'] for r in rows]
        note=(f"同一批 {total} 个训练种子各增加 {(END-START)*STEP:,} 步后，固定 30 回合的跨种子均分"
              f"从 **{np.mean([r['base_fixed'] for r in rows]):,.2f}** 变为 "
              f"**{np.mean([r['score'] for r in rows]):,.2f}**，平均变化 **{np.mean(changes):+.2f}**。"
              f"{sum(x>0 for x in changes)}/{total} 个种子提升，平均额外训练 {np.mean([r['added_minutes'] for r in rows]):.1f} 分钟。"
              "只有 CNN 到达第二个预算，无法在此估计同预算下 CNN 与 MLP 的差。")
    else:
        summary=[]
        note='目标为 4,883 次更新。未到达目标或缺少固定复评的种子只显示进度，全部复评齐备后再计算跨种子均值和样本方差。'
    write_csv('seaquest_budget_stats.csv',[dict(metric='pending',mean='',sd='',variance='')] if not summary else summary)
    return (table(['seed','累计更新','累计环境步','累计分钟','500 万固定 30','千万最后','千万末 50','千万固定 30','固定 30 差'],detail)
            +'\n\n'+note),status


def walker_observations(runs):
    obs = group(runs, 'walker')['ObsRMS']
    seeds = [r['seed'] for r in obs]
    assert seeds in ([0,1,2], [0,1,2,3,4])
    delta = [r['delta'] for r in obs]
    wins = sum(x > 0 for x in delta)
    row = (f"| BipedalWalker-v3 | {np.mean(delta):+.2f} | {wins}/{len(obs)} "
           f"| 配对差中位数 {np.median(delta):+.2f}，种子间标准差 {np.std(delta, ddof=1):.2f} |")
    values = '、'.join(f"{x:+.2f}" for x in delta)
    note = (f"**Walker** 的 seed 0–{seeds[-1]} 分别为 {values} 分。"
            f"前三个种子的平均差为 {np.mean(delta[:3]):+.2f}，其中两个为正，seed 0 的降幅超过其余两者的增益之和。")
    if len(obs) == 5:
        note += f"后两个种子的平均差为 {np.mean(delta[3:]):+.2f}，合计五个种子的平均差为 {np.mean(delta):+.2f}。"
    else:
        note += "表中只计入已完成固定复评的前三个种子。"
    return row, note


def extension_fields(runs,scores,draw):
    extra=obj(DATA/'extensions.json')
    walker,_=walker_summary(runs,extra)
    obs_row,obs_note=walker_observations(runs)
    sea,ss=sea_summary(runs,extra,draw)
    return dict(costs=costs(runs,scores),walker_reuse=walker,sea_budget=sea,
                walker_obs_row=obs_row,walker_obs_note=obs_note,
                extension_status=f"**数据截至 {extra['at']}**　{ss}")
