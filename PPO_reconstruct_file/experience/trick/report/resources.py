"""一个环境一个时间证据。实测绑定训练预算，估算保留上下界，无证据的任务不放在时间轴上。"""
from collect import DATA, NAMES, group, records, write_csv
from plots import plt, np, grid, save, INK, GREY, TEAL, ORANGE

# 资料中的估算只用于明确对应项，不迁移 Walker2d 到 BipedalWalker 或 N4 到 N6。
RANGES={'Walker2d-v5':'Walker2d','Humanoid-DR (自定义)':'Humanoid-DR',
        'MiniGrid-MultiRoom-N4-S5-v1':'MultiRoom-N4','HandManipulateBlockDense-v1':'HandManipulateBlock',
        'Queue-SMDP（建议自定义）':'Queue-SMDP'}
SHORT_NAMES=['CartPole','Pendulum','LunarLander','BipedalWalker','Swimmer','HalfCheetah','Hopper',
             'Walker2d','Ant','Humanoid','Humanoid-DR','MultiRoom N2','MultiRoom N4','MultiRoom N6',
             'DistShift','HandManipulate','Pong','Breakout','Space Invaders','Beam Rider','Alien','Amidar',
             'Seaquest CNN','ShadowHand','AllegroHand','Kuka Regrasp','Kuka Reorient','Kuka Throw',
             'Two-Arms','Franka Push','Franka Stack','Isaac Humanoid','Anymal','ANYmal-C Rough',
             'Two-room','3D Mazes','3D Navigation','Laser-tag','历史订单','Queue-SMDP']


def public_hardware():
    """同一任务可以有多份记录。主表优先展示已验证的纯 CPU 实例。"""
    rows=[r for r in records(DATA/'public_hardware.csv') if r['位置']=='主表']
    by_task={r['任务']:r for r in rows}
    assert len(rows)==len(by_task)
    return by_task


def public_labels(info):
    if not info['public_source']:
        return '未核实','—'
    links=f"[{info['public_library']}]({info['public_source']})"
    for i in (2,3):
        url=info[f'public_source{i}']
        if url: links+=f" · [{i}]({url})"
    steps=f"{int(info['public_steps']):,} 步" if info['public_steps'] else '步数未列'
    return f"{info['device']}<br>{links}",f"{info['public_duration']}<br>{steps}"


def resources(catalog,runs):
    public=public_hardware()
    assert set(public)=={r['环境'] for r in catalog}
    measured={}
    for env in ['lunar','walker','human','grid','sea','shift']:
        task=NAMES[env] if env!='shift' else 'MiniGrid-DistShift1 → 2-v0'
        algo='CNN84' if env=='sea' else 'P4'
        models=group(runs,env)[algo]
        measured[task]=(models[0]['steps']*2048,[r['minutes'] for r in models],algo)
    classic=records(DATA/'classic_timing.csv')
    for task in ('CartPole-v1','Pendulum-v1'):
        subset=[r for r in classic if r['task']==task]
        assert sorted(int(r['seed']) for r in subset)==list(range(5))
        measured[task]=(int(subset[0]['steps']),[float(r['minutes']) for r in subset],'P4')
    ranges={r['任务']:r for r in records(DATA/'source/laptop_budget.csv')}
    result=[]
    assert len(catalog)==len(SHORT_NAMES)
    for i,r in enumerate(catalog):
        env=r['环境']
        src=public[env]
        assert int(src['编号'])==i+1
        d=dict(id=i+1,task=env,short=SHORT_NAMES[i],difficulty=r['难度'],
               device=src['设备简写'],public_type=src['类型'],public_evidence=src['证据类型'],
               public_library=src['来源简称'],public_steps=src['单次步数'],public_duration=src['用时'],
               public_source=src['来源1'],public_source2=src['来源2'],public_source3=src['来源3'],
               timing_device='',kind='未计时',
               model='',steps=None,n=None,minutes=None,low=None,high=None)
        if env in measured:
            steps,mins,model=measured[env]
            d.update(kind='实测',timing_device='Core Ultra 9 275HX · CPU',model=model,steps=steps,n=len(mins),minutes=np.mean(mins))
        elif env in RANGES:
            ref=ranges[RANGES[env]]
            d.update(kind='情景估计',steps=int(ref['系统总步数']),low=float(ref['最快分钟']),high=float(ref['最慢分钟']))
        result.append(d)
    write_csv('resource_evidence.csv',result)
    return result


def freerl_budget(r):
    if not r['steps']: return '未计时'
    steps=f"{r['steps']:,} 步"
    if r['minutes'] is not None: return f"{r['minutes']:.2f} 分 · 实测<br>{steps}"
    return f"{r['low']:g}–{r['high']:g} 分 · 估计<br>{steps}"


def plot_resources(rows):
    """标注缺测项的难度和硬件，不用零分钟替代未知时间。"""
    fig=plt.figure(figsize=(15.6,10.4),facecolor='white')
    ax=fig.add_axes([.07,.14,.56,.71])
    ax.set(xscale='log',xlim=(.68,1300),ylim=(1,10.25),yticks=range(1,11))
    ax.set_xticks([1,2,5,10,20,50,100,200,500,1000],labels=['1','2','5','10','20','50','100','200','500','1,000'])
    ax.minorticks_off()
    grid(ax,'both')
    ax.set_xlabel('每个训练种子的分钟数（对数刻度，各任务预算见表）',labelpad=12,fontsize=11)
    ax.set_ylabel('五项难度之和  /  10',fontsize=11)
    missing=[]
    offsets={'CartPole':(6,10),'Pendulum':(6,10),'BipedalWalker':(6,10),'MultiRoom N6':(6,10),
             'LunarLander':(7,9),'DistShift':(-4,10),'Humanoid':(-6,10),'Seaquest CNN':(-4,10)}
    for r in rows:
        y,name=r['difficulty'],r['short']
        if r['minutes'] is not None:
            x=r['minutes']
            ax.scatter(x,y,s=92,facecolor=TEAL,linewidth=1.2,edgecolor='white',zorder=5)
            dx,dy=offsets[name]
            ax.annotate(f'{name}   {x:.1f}',(x,y),xytext=(dx,dy),textcoords='offset points',
                        ha='left' if dx>0 else 'right',color=INK,fontsize=10,weight='bold')
        elif r['low'] is not None:
            x=(r['low']*r['high'])**.5
            ax.hlines(y,r['low'],r['high'],lw=2.6,color=ORANGE)
            ax.plot([r['low'],r['high']],[y,y],'|',markersize=11,mew=1.7,color=ORANGE)
            dy={'MultiRoom N4':-18,'Walker2d':-18,'Queue-SMDP':10,'HandManipulate':-18}.get(name,10)
            ax.annotate(f"{name}   {r['low']:g}–{r['high']:g}",(x,y),xytext=(0,dy),
                        textcoords='offset points',ha='center',fontsize=9.5,color=ORANGE)
        else:
            missing.append(r)
    fig.text(.045,.952,'40 项任务    /    相近难度下，一个训练种子要多久？',size=19,color=INK,weight='bold')
    fig.text(.045,.90,'●   FreeRL · CPU 实测均值',size=11,color=TEAL,weight='bold')
    fig.text(.25,.90,'|——|   按吞吐假设估算的范围',size=11,color=ORANGE)
    fig.text(.661,.905,f'另外 {len(missing)} 项    /    尚无可比计时',size=13,color=INK,weight='bold')
    fig.text(.661,.875,'任务',size=10,color=GREY)
    fig.text(.843,.875,'难度',size=10,color=GREY)
    fig.text(.92,.875,'公开设备',size=10,color=GREY)
    for i,r in enumerate(sorted(missing,key=lambda x:-x['difficulty'])):
        y=.846-i*.0261
        name=r['public_type'] or '—'
        fig.text(.657,y,f"{r['id']:02d}",fontsize=8.4,color=GREY)
        fig.text(.68,y,r['short'],fontsize=9.3,color=INK)
        fig.text(.846,y,f"{r['difficulty']:.1f}",fontsize=9.3,color=INK)
        fig.add_artist(plt.Rectangle((.868,y+.002),.045*r['difficulty']/10,.005,transform=fig.transFigure,fc='#77b5b2'))
        fig.text(.923,y,name,fontsize=8.2,color=GREY)
    fig.text(.046,.041,'左图按各自预算计时，不表示达到同一成绩所需时间。右侧仅列公开设备类别，系列或设备池未对应到具体机器，— 表示未核实。',fontsize=10,color=GREY)
    save(fig,'time_difficulty')
