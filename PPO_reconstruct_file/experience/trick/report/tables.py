"""按方案计算同种子结果、逐种子增量及统计量。"""
from collect import NAMES, DATA, group, write_csv, records, moments, obj
from plots import setup
import numpy as np

def load():
    snap=obj(DATA/'runs.json')
    runs=setup(snap['runs'])
    env_rows=records(DATA/'source/environments.csv')+records(DATA/'extra_tasks.csv')
    scores={}
    for e in NAMES:
        if e=='history': continue
        source='MiniGrid-DistShift1 → 2-v0' if e=='shift' else NAMES[e]
        row=next(r for r in env_rows if r['环境']==source)
        scores[e]=[float(row[k]) for k in ('控制','探索','观测','不确定性','时序')]
        assert sum(scores[e])==float(row['难度'])
    results=[]; statistics=[]; evaluations=[]
    for e in NAMES:
        methods=group(runs,e,False)
        # 同一训练种子、同一步数的最终权重配对，两个口径共用原始固定复评。
        by_seed={(a,r['seed']):r for a,rs in methods.items() for r in rs}
        for a,rs in methods.items():
            ref=rs[0]['ref']
            for r in rs:
                seed=r['seed']
                for metric,baseline in [('p4_delta','P4'), ('delta',ref)]:
                    r[metric]=None
                    if r['done'] and a!=baseline:
                        other=by_seed.get((baseline,seed))
                        if other is None:
                            if seed in (3,4) and (e,a) in {('grid','VecEnv'),('sea','VecEnv'),('sea','CNN84')}:
                                continue
                            raise ValueError(f'缺少配对基线 {e} {baseline} seed {seed}')
                        assert other['done'] and len(r['y'])==len(other['y'])
                        r[metric]=r['score']-other['score']
                r['transfer_score']=np.mean(r['transfer']) if 'transfer' in r else None
                record={k:v for k,v in r.items() if k not in ('y','fixed','fixed_488','hit','transfer')}
                if not r['done']:
                    for key in ('last','tail','auc','minutes'):
                        record['partial_'+key]=record.pop(key)
                results.append({**record,'n_updates':len(r['y']),'env_steps':len(r['y'])*2048})
                for which in ['fixed','transfer','fixed_488']:
                    for i,val in enumerate(r.get(which,[])):
                        evaluations.append(dict(env=e,algo=a,seed=seed,protocol=which,eval_seed=91000+i,score=val))
            if all(r['done'] for r in rs):
                for metric in ['last','tail','score','delta','p4_delta','minutes','auc','early','transfer_score']:
                    # 中途权重只在部分训练中留存，按实际有复评的种子计数。
                    vals={f"seed_{r['seed']}":r[metric] for r in rs if r.get(metric) is not None}
                    if not vals or (metric not in ('early','delta','p4_delta') and len(vals) != len(rs)): continue
                    statistics.append(dict(env=e,algo=a,ref='P4' if metric=='p4_delta' else ref,n=len(vals),metric=metric,**vals,**moments(list(vals.values()))))
    write_csv('experiments.csv',results)
    write_csv('summary.csv',statistics)
    write_csv('fixed_returns.csv',evaluations)
    return snap,scores
def table(cols,rows):
    return '\n'.join(['| '+' | '.join(str(x) for x in data)+' |' for data in [cols,['---']*len(cols),*rows]])

def fmt(values,digits=2):
    m=moments(values)
    return f"{m['mean']:,.{digits}f} ± {m['sd']:,.{digits}f}" if m['sd'] is not None else f"{m['mean']:,.{digits}f}"

def first_hits(env, algo, runs, threshold):
    """依次取满 50 次的在线均值。未达标的种子仍计入半数达标的分母。"""
    from plots import rolling
    first = {}
    for r in runs:
        idx = np.flatnonzero(rolling(r['y'])[49:] >= threshold)
        first[r['seed']] = int(idx[0]) + 50 if len(idx) else None
    hits = sorted(t for t in first.values() if t is not None)
    need = (len(runs) + 1) // 2
    half = hits[need-1] if len(hits) >= need else None
    median = float(np.median(hits)) if hits else None
    return dict(env=env, algo=algo, threshold=threshold, n=len(runs), n_hit=len(hits),
                half_update=half, median_hit=median,
                **{f'seed_{seed}': t for seed,t in first.items()})


def all_tables(snap):
    from collect import label,SHORT
    runs=snap['runs']
    thresholds=dict(walker=250,human=5000,lunar=200,history=250,sea=500)
    names={'last':'最后一次单回合','tail':'最后 50 次在线均值','score':'最终权重固定 30 回合'}
    out=[]
    hit_rows=[]
    for e in NAMES:
        methods=group(runs,e,False)
        digits=5 if e=='grid' else (3 if e=='shift' else 2)
        one=next(iter(methods.values()))[0]
        n=one['steps']
        t=thresholds.get(e)
        out+=[f"### {NAMES[e]} · {n:,} 次更新",f"每种子 {n*2048:,} 个环境步。" + (f"达标线为连续 50 次在线回报的均值 ≥ {t:,}，从第 50 次更新开始检查。" if t else "成功以外部回报大于零判定。")]
        if e=='grid': out+=['在线曲线对应已见地图。换一批地图的成绩见固定 30 和[地图重合核验](#room-eval)。']
        if e=='walker': out+=['[奖励缩放与五种子对照](#walker-result)。样本数不同时只在同种子交集上配对。']
        if e=='sea': out+=['此表中 FreeRL 每个种子各训练 5,001,216 步。与单环境 P4 · MLP84 配对时只取共同种子 0–2。[同一批 CNN 种子的千万步进度](#sea-budget)另列。']
        if e=='history': out+=['[查看 Walker 编号与全部参数](#walker-keys)。A 是本专题的起点，配对列按改变单个因素选择参照。']
        if e=='shift': out+=['本节曲线使用 DistShift1。第二张地图的[冻结迁移结果](#shift-pairs)单独列出。SB3 复跑保留其默认网络与优化设置。']
        out+=[f'![{SHORT[e]} 学习曲线](figures/curve_{e}.png)']
        summary=[]; detail={k:[] for k in names}
        for algo,rs in methods.items():
            a=label(e,algo)
            if any(not r['done'] for r in rs):
                progress='、'.join(f"s{r['seed']}={len(r['y'])}" for r in rs)
                summary.append([a,'在训',progress]+['—']*(9 if t else 6))
                continue
            row=[a,len(rs)]
            for key in names:
                v={r['seed']:r[key] for r in rs}
                row.append(fmt(list(v.values()),digits))
                detail[key].append([a]+[f"{v[i]:.{digits}f}" if i in v else '—' for i in range(5)]+
                    [row[-1],f"{np.var(list(v.values()),ddof=1):.{digits*2}f}" if len(v)>1 else '—'])
            delta=[r['delta'] for r in rs if r['delta'] is not None]
            ref=label(e,rs[0]['ref'])
            row.append(f"{np.mean([r['auc'] for r in rs]):.{digits}f}")
            if t:
                hit=first_hits(e,algo,rs,t)
                hit_rows.append(hit)
                row += [hit['half_update'] or '未达', f"{hit['n_hit']}/{hit['n']}",
                        f"{hit['median_hit']:g}" if hit['n_hit'] else '—']
            row += [f"{np.mean([r['minutes'] for r in rs]):.1f}",ref if delta else '—',
                    (f"{np.mean(delta):+.{digits}f} · {sum(x>0 for x in delta)}/{len(delta)}" if delta else '—')]
            summary.append(row)
        columns=['方案','n','最后','末 50','固定 30','AUC/N']
        if t:
            columns+=['半数达标','达标数','达标者中位数']
        out+=[table(columns+['分钟','对照','差 · 胜出'],summary)]
        out+=['<details class="seed-detail" markdown="1">\n<summary>展开 '+SHORT[e]+' 的三个口径、所有训练种子及样本方差</summary>']
        for k,title in names.items():
            out+=['**'+title+'**',table(['方案','seed 0','seed 1','seed 2','seed 3','seed 4','均值 ± SD','方差'],detail[k])]
        out+=['</details>']
    write_csv('thresholds.csv',hit_rows)
    return '\n\n'.join(out)

def task_summary(runs,room_fixed):
    """候选按问题选取，比较只在相同训练种子上进行。"""
    from collect import label, SHORT
    selections=[
        ('lunar','ObsRMS','优先试标准化，单独保留未处理输入的对照'),
        ('walker','ObsRMS','对照[逐种子差值](#obs-walker)，分开看平均增益和胜出比例'),
        ('walker','RewardRMS','由 3 种子的微增变为 5 种子的下降，保留 P4'),
        ('human','ObsRMS_AdaptiveKL','第 488 次相对固定小 LR 赢 5/5，相对原 LR 只赢 2/5。最终两种控步长方案都优于原 LR'),
        ('human','ObsRMS_LR4e-5','固定小学习率也有竞争力，值得保留'),
        ('grid','Count',f'另选 30 张地图，固定复评成功 {room_fixed} 次'),
        ('sea','CNN84','与 MLP84 配对的 3 个种子均提高。CNN 全部种子的预算对照见[延长训练](#sea-budget)'),
        ('shift','LinearLR','训练图成功数相同，迁移图成功由 0/5 增至 2/5'),
        ('shift','SB3','独立复跑的公开实现。训练图 3/5，迁移图 2/5'),
        ('history','P4','连续动作参数化对照，编号见第 4 章')
    ]
    rows=[]
    for e,a,note in selections:
        methods=group(runs,e,False)
        baseline_seeds={r['seed'] for r in methods['P4']}
        rs=[r for r in methods[a] if r['seed'] in baseline_seeds]
        seeds=[r['seed'] for r in rs]
        digits=5 if e=='grid' else 3 if e=='shift' else 2
        baseline=fmt([r['score'] for r in methods['P4'] if r['seed'] in seeds],digits)
        ready=all(r['done'] for r in rs)
        result=[fmt([r[k] for r in rs],digits) for k in ('last','tail','score')] if ready else ['待完成']*3
        rows.append([SHORT[e],len(seeds),baseline,label(e,a),*result,note])
    return table(['任务','n','P4 固定 30','所看配置','最后','末 50','固定 30','判断'],rows)


def diagnostic_coverage(snap):
    """仅汇总确实记录过更新诊断的种子。区间不齐时单列各自截止位置。"""
    from collect import label, SHORT
    rows=[]
    for env in NAMES:
        for a in group(snap['runs'],env,False):
            v=sorted((d for d in snap['diag'] if d['period']=='late' and
                      d['env']==env and d['algo']==a), key=lambda d:d['seed'])
            if not v:
                continue
            marks=' / '.join(str(k) for k in dict.fromkeys(d['last'] for d in v))
            seeds=','.join(str(d['seed']) for d in v)
            metrics=[]
            for key in ['lr','kl','clip','entropy','ev','std','bound']:
                vals=[d[key] for d in v if key in d]
                metrics.append(f'{np.mean(vals):.4g}' if len(vals)==len(v) else '—')
            rows.append([SHORT[env],label(env,a),seeds,marks,*metrics])
    return table(['任务','配置','训练 seed','截止更新','Actor LR','KL','超界比例','熵','EV','σ','采样贴边率'],rows)


def sections(snap,scores):
    from collect import label,SHORT
    runs=snap['runs']
    stars=records(DATA/'stars.csv')
    info=['单文件 PPO，便于逐行核对采样与损失','模型、策略、向量环境和评估工具','SB3 的训练配方、预训练模型与调参脚本',
          '本报告只分析提交 931642e','采集器、策略与训练器分层，支持双裁剪等选项','并行仿真训练，提供自适应 KL 调度器',
          '机器人连续控制，提供自适应步长与观测归一化','并行采样和学习，可调异步程度','组件化分布、采样器及 ClipPPOLoss',
          'MiniGrid 参考训练入口，可配记忆网络','经典 TensorFlow PPO2，按任务族设默认值','多策略研究实现，基于 Tianshou',
          '多策略协同研究实现','并行探索研究实现','其他方法 · 世界模型','其他方法 · 隐空间规划',
          'NVIDIA 并行仿真与 rl_games 的任务级配方','机器人学习平台，支持 RSL-RL 等训练实现',
          '网格任务与观测包装器','PPO-LSTM 和探索内奖的社区实验','AA-PDA 论文代码，含 PPO 对照','公开跨任务 benchmark、训练配方和模型指标']
    assert len(stars)==len(info)
    lib=table(['仓库及链接','Stars','查询日期','用途'],[[f"[{r['repository']}](https://github.com/{r['repository']})",f"[{int(r['stars']):,}]({r['source']})",r['snapshot_date'],text] for r,text in zip(stars,info)])
    difficulty=table(['任务','控制','探索','观测','不确定性','时序','总分'],[[SHORT[k],*[f'{x:g}' for x in v],f'{sum(v):.1f}'] for k,v in scores.items()])
    history=table(['组','LR','熵','高斯均值','执行','环境 × 步','GAE 额外分段'],[
        [label('history',a),'分段衰减' if r['lr_decay'] else '固定',r['ent_weight'],'tanh' if r['tanh_mean'] else '线性',
         'tanh' if r['tanh_action'] else 'clip',f"{r['num_envs']} × {2048//r['num_envs']}",r['gae_segment_steps'] or '无']
        for a in ('A','E','B','C','F','D','P2','P3','P4','P4_entropy_0001','V2','V3') for r in [snap['settings'][a]]])
    human=group(runs,'human')
    hnames=['P4','AdaptiveKL','ObsRMS','ObsRMS_AdaptiveKL','ObsRMS_LR4e-5']
    budgets=table(['配置','第 488 次固定 30','第 2,442 次固定 30','最后 50 次'],[
        [label('human',a),*[fmt([r[k] for r in human[a]]) for k in ('early','score','tail')]] for a in hnames])
    paired={name:{r['seed']:r for r in human[name]} for name in hnames}
    assert all(set(rs)==set(range(5)) for rs in paired.values())
    differences=[]
    interactions=[]
    for seed in range(5):
        row=[seed]
        interaction=[seed]
        for key in ('early','score'):
            scores_by_algo={name:rs[seed][key] for name,rs in paired.items()}
            combined=scores_by_algo['ObsRMS_AdaptiveKL']
            alone=scores_by_algo['AdaptiveKL']-scores_by_algo['P4']
            on_obs=combined-scores_by_algo['ObsRMS']
            row.extend([on_obs,combined-scores_by_algo['ObsRMS_LR4e-5']])
            interaction.extend([alone,on_obs,on_obs-alone])
        differences.append(row)
        interactions.append(interaction)

    def paired_table(cols,rows):
        totals=[['均值',*np.mean(np.array(rows)[:,1:],axis=0)],['中位数',*np.median(np.array(rows)[:,1:],axis=0)]]
        output=[[r[0],*[f'{v:+,.2f}' for v in r[1:]]] for r in rows+totals]
        output.append(['正差',*[f"{sum(v>0 for v in col)}/{len(rows)}" for col in list(zip(*rows))[1:]]])
        return table(['训练种子',*cols],output)

    vs=paired_table(['488 · 对原 LR','488 · 对小 LR','2,442 · 对原 LR','2,442 · 对小 LR'],differences)
    interaction_table=paired_table(['488 · A','488 · B','488 · B−A','2,442 · A','2,442 · B','2,442 · B−A'],interactions)
    grid=[]
    room=group(runs,'grid')
    for a,rs in room.items():
        grid.append([a,f"{sum(r['train_wins'] for r in rs)}/{sum(r['train_n'] for r in rs):,}",
                    f"{sum(sum(x>0 for x in r['y']) for r in rs)}/{sum(len(r['y']) for r in rs):,}",f"{sum(sum(x>0 for x in r['fixed']) for r in rs)}/{sum(len(r['fixed']) for r in rs)}"])
    grid=table(['方案','训练成功 · 采样动作','在线成功 · 已见地图','固定复评成功 · 另选 30 图'],grid)
    # 训练、在线评估和固定复评的分母不同。VecEnv 只取与单环境 P4 配对的种子。
    fixed_success=lambda rows: f"{sum(x>0 for r in rows for x in r['fixed'])}/{sum(len(r['fixed']) for r in rows)}"
    count=room['Count']
    resets=records(DATA/'multiroom_resets.csv')
    paired={r['seed'] for r in room['P4']}
    vector=[r for r in room['VecEnv'] if r['seed'] in paired]
    room_fields=dict(room_train=sum(r['train_wins'] for r in count),
                     room_online=sum(x>0 for r in count for x in r['y']),
                     room_fixed=fixed_success(count),room_seeds=len(resets),
                     room_resets=f"{sum(int(r['train_resets_checked']) for r in resets):,}",
                     room_paired=f"0–{max(paired)}",
                     room_vec=f"MultiRoom 的 {len(paired)} 个配对种子中，P4 和 VecEnv 的固定复评成功次数分别为 {fixed_success(room['P4'])} 和 {fixed_success(vector)}")
    sea={a:[r for r in rows if r['seed']<3] for a,rows in group(runs,'sea',False).items()}
    common=min(len(r['y']) for rs in sea.values() for r in rs)
    sea_table=table(['模型','前三个种子的最近 50 次均值','跨种子均值 ± SD','全程均值 ± SD'],[
        [label('sea',a),' / '.join(f"{np.mean(r['y'][common-50:common]):.1f}" for r in rs),
         fmt([np.mean(r['y'][common-50:common]) for r in rs]),fmt([np.mean(r['y'][:common]) for r in rs])]
        for a,rs in sea.items() if a!='VecEnv'])
    items=records(DATA/'boundary_models.csv')
    outcomes=records(DATA/'walker_outcomes.csv')
    sat=[]
    for e in ['walker','human']:
        for a in ['P4','AdaptiveKL','Std05','LogStdM1','ObsRMS','ObsRMS_AdaptiveKL','ObsRMS_Std05']:
            found=[r for r in items if r['env']==NAMES[e] and r['algo']==a and int(r['seed'])<=2]
            if len(found)!=3: continue
            ends=[r['outcome'] for r in outcomes if r['algo']==a] if e=='walker' else []
            sat.append([SHORT[e],label(e,a),*[f"{np.mean([float(r[k]) for r in found]):.2f}" for k in ['count95_pct','expected_sample95_pct','mean_return']],
                        ' / '.join(str(ends.count(x)) for x in ['finish','timeout','fail']) if ends else '—'])
    diags=[]
    for a in hnames:
        for period in ['early','late']:
            rs=[r for r in snap['diag'] if r['env']=='human' and r['algo']==a and r['seed'] in (3,4) and r['period']==period]
            assert len(rs)==2
            diags.append([label('human',a),'前 488' if period=='early' else '末 50',
                          *[f"{np.mean([r[k] for r in rs]):.4g}" for k in ['lr','kl','approx','clip','entropy','actor_grad','critic_grad','ev','std','bound']]])
    diag_table=table(['方案','区间','Actor LR','KL','近似 KL','裁剪比例','熵','Actor 梯度','Critic 梯度','EV','σ','贴边率'],diags)
    bound_table=table(['环境','配置','确定性贴边 %','随机预期 %','固定复评','通关 / 超时 / 摔倒'],sat)
    configs=sum(len(group(runs,e,False)) for e in NAMES)
    unique=[r for r in runs if not r.get('reused')]
    assert len({r['path'] for r in runs})==len(unique)
    finished=[r for r in unique if r['done']]
    unfinished=[r for r in runs if not r['done']]
    count=f"{len(finished)} / {len(unique)}"
    status=('Seaquest 的 P4 + CNN 尚在训练。已完成的更新次数为 '+ '、'.join(f"seed {r['seed']} 约 {len(r['y']):,} 次" for r in unfinished)+'。未完成组不计入最终复评。') if unfinished else '主表按训练目录去重，Walker P4 的 seed 3、4 在两个视图中复用，工时只计一次。'
    kl=table(['训练种子','原中断位置','实际复现位置','修正后 KL','核对结果'],snap['checks'])
    return dict(at=snap['at'],count=count,configs=str(configs),hours=f"{sum(r['minutes'] for r in finished)/60:,.1f}",
                status=status,quick=task_summary(runs,room_fields['room_fixed']),**room_fields,
                difficulty=difficulty,library=lib,history=history,allresults=all_tables(snap),
                budgets=budgets,vs=vs,interaction=interaction_table,grid=grid,common=f'{common:,}',sea=sea_table,
                diag=diag_table,coverage=diagnostic_coverage(snap),bound=bound_table,kl=kl)
