"""公开成绩只作背景。用训练种子交集进行 FreeRL 配对，禁止按目标图挑选配置。"""
import numpy as np

from collect import DATA, NAMES, SHORT, group, label, records, write_csv
from tables import table, fmt
from plots import plt, save, grid, INK, TEAL, ORANGE, BLUE, MARKS

# 固定比较协议。没有该预算的最终权重时不从在线曲线内插。
COHORTS=[
    ('human',3,'early','Humanoid-v5','pdarl 论文 PPO','100 万步','仅纳入有 488 次复评的候选。论文报末 5 点、2 SEM'),
    ('human',5,'early','Humanoid-v5','pdarl 论文 PPO','100 万步','仅预算接近，论文取末 5 个评估点，误差为 2 SEM'),
    ('human',3,'score','Humanoid-v5','SLM-Lab PPO','1000 万','全量筛选。公开 MA 预算约两倍，未核实 500 万步同口径成绩'),
    ('human',5,'score','Humanoid-v5','SLM-Lab PPO','1000 万','五种子子集。公开 MA 预算约两倍，限作背景'),
    ('grid',3,'score','MultiRoom-N6','SB3 PPO · DMGT 论文',None,'公开基线为 200 万步，误差跨测试回合。Count 只成功 1/90'),
    ('sea',3,'score','Seaquest-v5','CleanRL JAX + EnvPool',None,'同名 W&B 运行约 1,000 万步，预处理和评价不同'),
    ('shift',5,'score',None,'SB3',None,'同版本、同预算、同地图、同种子复跑。只按源图选择'),
    ('shift',5,'transfer_score',None,'SB3',None,'只用 DistShift1 选配置，DistShift2 只测冻结后的迁移表现'),
    ('lunar',3,'score','LunarLander-v3','SB3 社区模型',None,'步数接近。单个公开模型 20 回合的 SD'),
    ('lunar',5,'score','LunarLander-v3','SB3 社区模型',None,'五种子复核。公开成绩沿用上行，未重新训练'),
    ('walker',3,'score','BipedalWalker-v3','SB3 模型卡',None,'公开模型训练目标更多，误差按模型卡口径'),
    ('walker',5,'score','BipedalWalker-v3','SB3 模型卡',None,'候选只有两项，均未超过 P4。单项差值见附录 A')
]


def recommendation(env,metric,n,leaders):
    """均值用于本批筛选，建议结合五种子与独立验证的证据。"""
    if n==1: return '单种子仅供观察'
    if metric=='transfer_score': return '沿用源图选择' if leaders else '沿用 P4'
    if not leaders: return '保留 P4'
    return {'walker':'保留 P4，参考五种子', 'lunar':'优先试 ObsRMS',
            'human':'优先试 ObsRMS' if metric=='early' else 'ObsRMS 后对照两种学习率',
            'grid':'先检查探索与记忆', 'sea':'优先试 CNN', 'shift':'另留新地图验证'}[env]


def comparison_groups(interactive):
    """正式表使用预设队列。交互页还支持各训练种子，以及 DistShift 的前三个种子。"""
    for spec in COHORTS:
        env,n,metric,*_=spec
        full=3 if env in ('grid','sea') else 5
        yield spec,list(range(n))
        if not interactive or n!=full: continue
        if env=='shift': yield spec,[0,1,2]
        for seed in range(n):
            yield spec,[seed]


def compare(runs,interactive=False):
    public=records(DATA/'benchmarks.csv')
    result=[]
    for spec,seeds in comparison_groups(interactive):
        env,_,key,task,source,budget,why=spec
        n=len(seeds)
        if n==1:
            why='单个种子仅用于查看差异，公开结果沿用原统计口径' if env!='shift' else '按源图选择，仅查看这个种子的结果'
        methods=group(runs,env,False)
        def values(name,field=key):
            pool={r['seed']:r for r in methods.get(name,[]) if r['done'] and r.get(field) is not None}
            if not all(i in pool for i in seeds): return None
            return np.array([pool[i][field] for i in seeds],float)
        ref=values('P4')
        if ref is None: continue
        options={}
        for a in methods:
            if a in ('P4','MLP42','SB3'): continue
            v=values(a,'score' if key=='transfer_score' else key)
            if v is not None: options[a]=v
        # 严格超过同批 P4 才入选。迁移图始终沿用源图的选择。
        source_ref=values('P4','score') if key=='transfer_score' else ref
        highest=max((v.mean() for v in options.values()),default=-np.inf)
        leaders=[a for a,v in options.items()
                 if v.mean()>source_ref.mean()+1e-10 and abs(v.mean()-highest)<=1e-10]
        winners=' / '.join(label(env,a) for a in leaders)
        selected_values=[values(a) for a in leaders]
        scores=selected_values[0] if leaders and all(np.array_equal(v,selected_values[0]) for v in selected_values) else None
        steps=(488 if key=='early' else methods['P4'][0]['steps'])*2048
        external='—'
        source_url=''
        external_score='—'
        external_budget='—'
        if task:
            r,=[r for r in public if r['任务']==task and r['实现']==source and (not budget or r['预算']==budget)]
            source_url=r['来源']
            external=source
            external_score=r['公开回报']
            external_budget=r['预算']+('步 · MA' if source=='SLM-Lab PPO' else '')
        elif source=='SB3':
            v=values(source)
            external='SB3 2.8.0 复跑'
            source_url='experiments/train_sb3_distshift.py'
            external_score=fmt(v,4) if v is not None else '待完成'
            external_budget=f'{steps:,} 步'
        digits=5 if env=='grid' else 4 if env=='shift' else 2
        if scores is not None:
            gap=scores-ref
            win=f'{sum(gap>0)} / {sum(gap==0)} / {sum(gap<0)}'
            diff=f'{gap.mean():+.{digits}f}'
            selected=fmt(scores,digits)
        else:
            win=diff='—'
            selected=' / '.join(fmt(v,digits) for v in selected_values) if leaders else '—'
        task_id='MiniGrid-DistShift2-v0' if key=='transfer_score' else NAMES[env]
        result.append(dict(env=env,task=task_id,seeds=n,metric=key,steps=steps,arms=len(options),
                     selected_algos='|'.join(leaders),seed_ids=','.join(map(str,seeds)),
                     recommendation=recommendation(env,key,n,leaders),
                     library=external,url=source_url,public_budget=external_budget,public_score=external_score,
                     p4=fmt(ref,digits),best=winners or ('无' if options else '无可比配置'),score=selected,difference=diff,win_tie_loss=win,
                     note=why,refvalues=ref,values=scores,library_values=values(source) if source=='SB3' else None))
    return result


def task_label(row):
    if row['env']=='shift':
        return 'DistShift2 · 迁移' if row['metric']=='transfer_score' else 'DistShift1 · 原图'
    return SHORT[row['env']]


def comparison_table(rows):
    output=[]
    data=[]
    for row in rows:
        out={k:v for k,v in row.items() if k not in ('values','refvalues','library_values')}
        for key,attr in [('p4','refvalues'),('trick','values'),('library','library_values')]:
            if row[attr] is not None:
                out.update({f'{key}_seed_{i}':v for i,v in enumerate(row[attr])})
        data.append(out)
        ref=f"[{row['library']}]({row['url']})" if row['url'] else '—'
        budget=f"{row['steps']:,} 步<br>n={row['seeds']} · 候选 {row['arms']}"
        outside='无对应预算' if ref=='—' else f"{ref}<br>{row['public_score']}<br>{row['public_budget']}"
        selected=f"{row['best']}<br>**{row['score']}**"
        if not row['selected_algos']: selected=row['best']
        diff=f"{row['difference']}<br>{row['win_tie_loss']}" if row['difference']!='—' else '—'
        output.append([task_label(row),budget,outside,row['p4'],selected,diff,row['recommendation']])
    write_csv('comparison.csv',data)
    return table(['任务','FreeRL 步数与样本','公开实现或复跑','P4 固定 30','最优 Trick 组合','差及胜 / 平 / 负','最终推荐'],output)


def seed_review(runs,rows):
    """只用 0–2 的分数选配置，逐个查看 3、4 的差。五种子都测过的配置才进入复核。"""
    review=[]
    result=[]
    for row in rows:
        if row['seeds']!=5 or row['metric']=='transfer_score' or not row['arms']: continue
        env,field=row['env'],row['metric']
        digits=4 if env=='shift' else 2
        choices={}
        for name,rs in group(runs,env).items():
            if name in ('P4','MLP42','SB3'): continue
            if [r['seed'] for r in rs]!=list(range(5)) or any(r.get(field) is None for r in rs): continue
            choices[name]=np.array([r[field] for r in rs])
        assert len(choices)==row['arms']
        best=max(x[:3].mean() for x in choices.values())
        for name,x in choices.items():
            if abs(x[:3].mean()-best)>1e-10: continue
            p4=row['refvalues']
            diff=x-p4
            signed=lambda value:f'{value:+,.{digits}f}'
            review.append([f"{SHORT[env]}<br>{row['steps']:,} 步",f"{label(env,name)}<br>{len(choices)} 个候选",
                           signed(diff[:3].mean()),signed(diff[3]),signed(diff[4]),signed(diff[3:].mean())])
            result.append(dict(env=env,metric=field,steps=row['steps'],candidates=len(choices),algo=name,
                               selection_gap=diff[:3].mean(),seed_3_gap=diff[3],seed_4_gap=diff[4],
                               additional_gap=diff[3:].mean()))
    write_csv('seed_review.csv',result)
    return table(['任务与步数','0–2 选出','0–2 平均差','seed 3 差','seed 4 差','3–4 平均差'],review)


def transfer_summary(runs):
    groups=group(runs,'shift')
    pairs=[]
    for a,rs in groups.items():
        n=len(rs)
        source=[r for r in rs if r['score']>0]
        target=sum(r['transfer_score']>0 for r in source)
        if n==5:
            pairs.append((a,len(source),target))
    if not pairs:
        return '该快照尚无完整五种子组。原图筛选和迁移结论等同组数据齐全后再比较。'
    keep=[(a,s,t) for a,s,t in pairs if a in ('P4','SB3')]
    text='。'.join(f"{label('shift',a)} 在训练图学会 {s}/5"+(f'，其中迁移成功 {t}/{s}' if s else '，无法估算条件迁移率') for a,s,t in keep)
    if len(pairs)==10:
        most=max(s for a,s,t in pairs if a not in ('SB3','P4'))
        names='、'.join(label('shift',a) for a,s,t in pairs if s==most and a not in ('SB3','P4'))
        text+=f'。八个 Trick 中，按学会原图的种子数计，{names} 为 {most}/5。该指标只数成功，固定复评均值还受到成功路径长短影响'
    return text.strip('。')+'。' if text else '结果仍在补齐，仅列有完整复评的模型。'


def shift_replay(runs):
    """仅当重放逐一覆盖当前模型时报告终止原因。刷新快照不自动反序列化权重。"""
    live={(r['algo'],r['seed']):r for r in runs if r['env']=='shift'}
    path=DATA/'shift_replay.csv'
    replay=records(path) if path.exists() else []
    found={(r['algorithm'],int(r['seed'])):r for r in replay}
    if not live or live.keys()!=found.keys():
        return '复核终止原因时请先在当前快照上运行 [最终模型重放](report/verify_shift.py)，再重建正文。'
    for key,r in live.items():
        for name in ['fixed','transfer']:
            assert np.allclose(r[name],float(found[key][name+'_return']),atol=1e-6,rtol=0),key
    migrated=[r for r in replay if r['fixed_end']=='goal']
    ends=[sum(r['transfer_end']==end for r in migrated) for end in ('goal','lava','timeout')]
    desc=(f"从 {len(replay)} 份最终权重重新运行 {len(replay)*60:,} 个回合，逐个与保存的回报核对。"
          "同一模型在同一张图的 30 个种子上动作序列完全相同。这里每种配置的独立训练样本至多 5 个，即使算出 150 条回报也没有增加地图多样性。"
          f"合并查看所有配置，原图成功的 {len(migrated)} 份权重换图后有 {ends[0]} 份到达目标、{ends[1]} 份落入岩浆、{ends[2]} 份超时。")
    return desc+'[逐模型终止原因及动作序列](data/shift_replay.csv) · [复核脚本](report/verify_shift.py)'


def transfer_rows(runs):
    rows=[]
    models=[]
    for name,items in group(runs,'shift').items():
        n=len(items)
        src=np.array([r['score'] for r in items])
        dst=np.array([r['transfer_score'] for r in items])
        won=src>0
        passed=dst>0
        both=sum(won & passed)
        once=np.array([max(r['y'])>0 for r in items])
        symbol=lambda v:f'{sum(v)}/{n}'
        rows.append([label('shift',name),','.join(str(r['seed']) for r in items),fmt(src,4),fmt(dst,4),
                    symbol(won),symbol(passed),f'{both}/{sum(won)}' if won.any() else '—',
                    symbol(once),symbol(once & ~won)])
        for r in items:
            y=r['y']
            models.append(dict(algorithm=name,seed=r['seed'],first_success=next((i+1 for i,x in enumerate(y) if x>0),None),
                               successful_updates=sum(x>0 for x in y),last=r['last'],tail=r['tail'],
                               source=r['score'],transfer=r['transfer_score'],gap=r['transfer_score']-r['score'],
                               unique_source_scores=len(set(r['fixed'])),unique_target_scores=len(set(r['transfer'])),
                               ever_then_failed=int(max(y)>0 and r['score']==0)))
    write_csv('shift_pairs.csv',models)
    return table(['配置','训练 seed','原图固定 30','迁移固定 30','原图成功','迁移成功','学会后迁移','曾在线成功','曾成功后失效'],rows)


def comparison_plot(rows):
    # 每行独立刻度，跨论文误差定义不同，不把外部数字画到配对轴上。
    heights=[2.10 if row['library_values'] is not None else 1.56 for row in rows]
    fig=plt.figure(figsize=(16,sum(heights)+1.3),layout='constrained')
    grids=fig.add_gridspec(len(rows),2,width_ratios=[1.17,1],height_ratios=heights)
    for i,r in enumerate(rows):
        a=fig.add_subplot(grids[i,0])
        b=fig.add_subplot(grids[i,1])
        b.axis('off')
        e=r['env']
        a.set_title(f"{task_label(r)}     ·     {r['steps']:,} 步     ·     n = {r['seeds']}",loc='left',fontsize=11)
        labels=['P4',r['best'] if len(r['best'])<32 else f"并列 {r['best'].count(' / ')+1} 组"]
        if e=='sea': labels[0]='P4 · MLP84'
        series=[r['refvalues'],r['values']]
        if not r['selected_algos']:
            labels.pop()
            series.pop()
        if r['library_values'] is not None:
            labels.append('SB3 · 同预算复跑')
            series.append(r['library_values'])
        for j,v in enumerate(series):
            if v is None: continue
            c=BLUE if labels[j].startswith('SB3') else (INK if j==0 else TEAL)
            a.errorbar(v.mean(),j,xerr=v.std(ddof=1),color=c,capsize=4,fmt='|',ms=14,lw=1.4)
            for s,value in enumerate(v):
                a.scatter(value,j+(s-(len(v)-1)/2)*.086,s=22,marker=MARKS[s],color=c,zorder=3)
        a.set(yticks=range(len(series)),yticklabels=labels,ylim=(len(series)-.54,-.46))
        a.margins(x=.09)
        a.tick_params(axis='both',labelsize=9)
        grid(a)
        info=f"入选组    {r['score']}        差    {r['difference']}" if r['selected_algos'] else "最优 Trick 组合    无    ·    保留 P4"
        b.text(.01,.83,f"P4    {r['p4']}        {info}",fontsize=10,weight='bold')
        outside='参照    '+r['library']+'     '+r['public_score']+'     '+r['public_budget'] if r['url'] else '未核实同预算公开值'
        b.text(.01,.50,outside,color=BLUE,fontsize=10)
        b.text(.01,.13,r['note'],color='#526779',fontsize=9.5)
    fig.suptitle('P4、已测入选配置与公开 PPO    /    仅同协议复跑画在同一坐标轴上',fontsize=18,weight='bold')
    fig.supxlabel('每行独立刻度。点为单个训练种子的固定 30 回合均值，横线为均值 ± 1 个样本 SD。按训练任务的固定复评选优，存在选择偏差。DistShift2 沿用原图入选配置。',fontsize=10)
    save(fig,'comparison')


def transfer_plot(runs):
    methods=group(runs,'shift')
    fig,axes=plt.subplots(1,2,figsize=(14,max(4,len(methods)*.62+1.8)),layout='constrained')
    for ax,key,title in zip(axes,['score','transfer_score'],['DistShift1    /    训练地图','DistShift2    /    冻结后换图']):
        matrix=np.full((len(methods),5),np.nan)
        for i,items in enumerate(methods.values()):
            for r in items: matrix[i,r['seed']]=r[key]
        ax.imshow(matrix,vmin=0,vmax=1,aspect='auto',cmap='BuGn')
        for (i,j),value in np.ndenumerate(matrix):
            ax.text(j,i,'—' if np.isnan(value) else '0' if value==0 else f'{value:.3f}',
                    ha='center',va='center',color='white' if value>.55 else INK)
        ax.set(xticks=range(5),xticklabels=[f'seed {s}' for s in range(5)],
               yticks=range(len(methods)),yticklabels=[label('shift',a) for a in methods])
        ax.set_title(title,loc='left',pad=10)
        ax.tick_params(length=0)
    fig.supxlabel('同一行、同一列是同一份最终模型。每格是固定 30 回合均值，0 表示未到达目标。两张地图各自固定。',fontsize=10)
    save(fig,'shift_transfer')
