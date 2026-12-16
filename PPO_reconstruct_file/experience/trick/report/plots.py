"""只读 collect.py 产生的快照，绘制 README 与离线 HTML 共用的静态图。"""
from collect import FIG, DATA, NAMES, SHORT, ORDER, DISPLAY, CONTROL, group, label, records, obj
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from collections import defaultdict

INK='#163047'
GREY='#53697a'
TEAL='#007d71'
ORANGE='#c55b28'
BLUE='#2a65aa'
PALETTE=[INK,TEAL,ORANGE,'#8362aa',BLUE,'#a23d61','#7c7e33','#217d9b','#ba801e','#b75182','#498454','#b7561b','#4968bf','#a67ea0','#8c5469','#357c69','#b2592e','#707589','#94386b','#2c70c4','#007e77']
MARKS=['o','s','D','^','v']
matplotlib.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10,
    'axes.unicode_minus':False,'text.color':INK,'axes.labelcolor':GREY,'xtick.color':GREY,
    'ytick.color':INK,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#d4dfe6','axes.titleweight':'bold','axes.titlecolor':INK,'figure.facecolor':'white'})

def save(fig,name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG/(name+'.png'),dpi=148,bbox_inches='tight',pad_inches=.18)
    plt.close(fig)

def grid(ax,axis='x'):
    ax.set_axisbelow(True)
    ax.grid(axis=axis,color='#e3eaee',lw=.8)
    ax.tick_params(axis='both',length=0,pad=5)

def rolling(x,w=50):
    array=np.asarray(x,dtype=float)
    t=np.arange(1,len(x)+1)
    prev=np.maximum(0,t-w)
    c=np.r_[0.,array.cumsum()]
    return (c[t]-c[prev])/(t-prev)

def setup(runs):
    for r in runs:
        y=r['y']
        r.update(last=y[-1],tail=np.mean(y[-50:]),auc=np.mean(y),
                 score=np.mean(r['fixed']) if r['done'] else None,
                 hit=np.mean(np.asarray(r['fixed'])>0) if r['done'] else None)
    return runs

def overview(runs):
    fig=plt.figure(figsize=(20,24),layout='constrained')
    gs=fig.add_gridspec(4,2,height_ratios=[14,11,7,12],wspace=.10,hspace=.05)
    for idx,(env,cell) in enumerate([('human',gs[0,0]),('history',gs[0,1]),('walker',gs[1,0]),
                                 ('lunar',gs[1,1]),('grid',gs[2,0]),('sea',gs[2,1]),('shift',gs[3,0])]):
        ax=fig.add_subplot(cell)
        groups=group(runs,env,False)
        names=[]
        for i,(a,rs) in enumerate(groups.items()):
            names.append(label(env,a))
            if not all(r['done'] for r in rs):
                ax.text(.03,i,'训练中 · 暂无完整复评',color=ORANGE,va='center',transform=ax.get_yaxis_transform())
                continue
            vals=np.array([r['score'] for r in rs])
            for r in rs:
                j=r['seed']
                ax.scatter(r['score'],i+.115*(j-2),s=27,marker=MARKS[j],color=PALETTE[j+1],zorder=4)
            mean=vals.mean()
            sd=vals.std(ddof=1) if len(vals)>1 else 0
            ax.errorbar(mean,i,xerr=sd,fmt='|',color=INK,ms=10,mew=2,lw=1.5,capsize=3,zorder=3)
            digits=5 if env=='grid' else (3 if env=='shift' else 1)
            error=f' ± {sd:.{digits}f}' if len(vals)>1 else ''
            ax.text(1.02,i,f'{mean:.{digits}f}{error}  ·  {np.mean([r["minutes"] for r in rs]):.1f}′',
                    va='center',transform=ax.get_yaxis_transform(),fontsize=9)
            if a=='P4': ax.axvline(mean,color='#879baa',ls='--',lw=1)
        n=len(names)
        ax.set(yticks=range(n),yticklabels=names,ylim=(max(n,4)-.45,-.65))
        ax.set_title(f'{idx+1:02d}    {SHORT[env]}',loc='left',pad=10)
        ax.margins(x=.09)
        if env=='grid': ax.locator_params(axis='x',nbins=4)
        grid(ax)
        ax.tick_params(axis='y',labelsize=9)
    ax=fig.add_subplot(gs[3,1])
    ax.axis('off')
    ax.text(0,.94,'如何读图',weight='bold',fontsize=15,transform=ax.transAxes)
    ax.legend(handles=[Line2D([],[],color=PALETTE[i+1],marker=MARKS[i],ls='',label=f'seed {i}') for i in range(5)],
              loc='upper left',bbox_to_anchor=(-.03,.87),frameon=False,ncol=3)
    ax.text(0,.62,'点    一份最终权重在 30 个评估种子上的平均回报\n横线    独立训练种子均值 ± 1 个样本标准差\n虚线    该面板 P4 的均值\n右列    均值 ± 标准差，以及平均训练分钟数\n\n不同任务的回报刻度独立。\nWalker 历史专题与主实验独立展示。\nDistShift 面板仅显示训练图。迁移见第 7 章。',fontsize=11,linespacing=1.8,va='top',transform=ax.transAxes)
    fig.suptitle('固定 30 回合复评    /    各配置与所有训练种子',fontsize=20,weight='bold')
    save(fig,'overview')

def curves(runs,env):
    methods=group(runs,env,False)
    if env=='history':
        panels=[('固定学习率',['A','E','B']),('衰减学习率',['C','F','D']),('动作变换',['B','P2','P3','P4']),
                ('采样与 GAE',['P4','V2','V3']),('熵系数',['P4','P4_entropy_0001'])]
    elif env=='sea':
        panels=[('画面尺寸与编码器',['P4','MLP42','CNN84'])]
    elif env=='shift':
        groups=[('网络与初始化',['P4','Ortho','Tanh']),('学习率',['P4','LinearLR','AdaptiveKL']),
                ('探索奖励与熵',['P4','Count','CountGlobal','Entropy01']),('源图入选配置及同预算的 SB3 复跑',['P4','LinearLR','SB3'])]
        panels=[(title,[a for a in names if a in methods]) for title,names in groups]
    else:
        panels=[('输入与奖励',['P4','ObsRMS','RewardRMS','Tanh']),
                ('初始化与优化器',['P4','Ortho','ActorHead','AdamEps']),
                ('学习率与 KL',['P4','LinearLR','AdaptiveKL']),
                ('探索尺度',['P4','Std05','LogStdM1']),
                ('状态归一化后的增量',['ObsRMS','ObsRMS_AdaptiveKL','ObsRMS_LR4e-5','ObsRMS_Std05']),
                ('探索奖励',['P4','Count','CountGlobal'])]
        panels=[(t,[a for a in l if a in methods]) for t,l in panels]
        panels=[(t,l) for t,l in panels if len(l)>1]
    if 'VecEnv' in methods:
        panels.append(('采样方式 · 单环境与 8 个并行环境',['P4','VecEnv']))
    shown=set(a for _,l in panels for a in l)
    assert shown==set(methods),(env,shown,set(methods))
    colors={a:PALETTE[i%len(PALETTE)] for i,a in enumerate(methods if env=='history' else ORDER)}
    nr=(len(panels)+1)//2
    fig=plt.figure(figsize=(15 if len(panels)>1 else 12,nr*4.35+1),layout='constrained')
    gs=fig.add_gridspec(nr,2)
    for j,(title,names) in enumerate(panels):
        ax=fig.add_subplot(gs[j//2,:] if j==len(panels)-1 and j%2==0 else gs[j//2,j%2])
        for a in names:
            rs=methods[a]
            n=min(len(r['y']) for r in rs)
            v=np.stack([rolling(r['y'][:n]) for r in rs])
            complete=all(r['done'] for r in rs)
            time=f"{np.mean([r['minutes'] for r in rs]):.1f} 分" if complete else f'至 {n} 次'
            x=np.arange(1,n+1)
            m=v.mean(0)
            sd=v.std(0,ddof=1) if len(rs)>1 else np.zeros(n)
            color=colors[a]
            ax.fill_between(x,m-sd,m+sd,color=color,alpha=.11,lw=0)
            ax.plot(x,m,color=color,lw=1.55,label=f'{label(env,a)}   n={len(rs)} · {time}',ls='-' if complete else '--')
        ax.set_title(title,loc='left')
        ax.set_xlim(0,rs[0]['steps'])
        grid(ax,'y')
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.09),frameon=False,fontsize=9,ncol=2)
        if env=='grid': ax.text(.98,.91,'在线地图与训练重叠，零线表示该段没有成功',ha='right',transform=ax.transAxes,fontsize=9)
    fig.suptitle(f'{SHORT[env]}    /    更新后单回合回报',fontsize=17,weight='bold')
    fig.supylabel('在线评估回报',fontsize=11)
    fig.supxlabel('PPO 更新次数，每次 2,048 步    ·    各种子先取最近至多 50 次均值，再画跨种子均值 ± 1 SD    ·    分钟为每种子平均用时',fontsize=9)
    save(fig,'curve_'+env)

def untested_label(env,name):
    """用灰格标明处理方式或适用条件。优先级是建议，不计入配对结果。"""
    if env=='sea' and name in ('ObsRMS','RewardRMS'):
        return '像素 ÷ 255' if name=='ObsRMS' else '保留原分'
    if env in ('grid','shift') and name in ('ObsRMS','RewardRMS'):
        return '独热 · 低优先' if name=='ObsRMS' else '稀疏 · 低优先'
    if name in ('Std05','LogStdM1','ObsRMS_Std05') and env not in ('walker','human'):
        return '仅连续动作'
    if name in ('MLP42','CNN84') and env!='sea':
        return '仅 Atari 图像'
    if name in ('Count','CountGlobal') and env not in ('grid','shift'):
        return '仅网格计数'
    return '未测'


def heatmap(runs, *, against_p4):
    """主图固定 P4。补图只显示改用另一对照组的实验。"""
    envs=['lunar','walker','human','grid','sea','shift']
    if against_p4:
        names=[a for a in ORDER if a not in ('P4','SB3')]
        labels=[DISPLAY.get(a,a) for a in names]
        metric,filename='p4_delta','effects_vs_p4'
        title='01    各配置相对 P4 的回报差'
        caption='每行均减去同种子 P4 的固定复评得分。Seaquest 使用 MLP84 作 P4，DistShift 使用原图。'
    else:
        names=[a for a in ORDER if a in CONTROL]
        labels=[f'({DISPLAY[a]})  −  {CONTROL[a]}' if a in DISPLAY else f'{a}  −  {CONTROL[a]}' for a in names]
        metric,filename='delta','effects'
        title='02    在已有配置上再换一项设置'
        caption='每行取左侧配置减去右侧对照。其余配置的对照仍为 P4，见图 01。'
    fig,ax=plt.subplots(figsize=(14, 2.1 + .50*len(names)),layout='constrained')
    x=np.full((len(names),len(envs)),np.nan)
    for j,env in enumerate(envs):
        groups=group(runs,env,False)
        for i,name in enumerate(names):
            if name not in groups or not all(r['done'] for r in groups[name]):
                ax.text(j,i,'在训' if name in groups else untested_label(env,name),ha='center',va='center',color=GREY,fontsize=9)
                continue
            vals=np.asarray([r[metric] for r in groups[name] if r[metric] is not None],dtype=float)
            assert len(vals) and np.isfinite(vals).all(),(env,name,metric)
            x[i,j]=np.sign(vals).mean()
            txt=f'{vals.mean():+.5f}' if env in ('grid','shift') else f'{vals.mean():+.1f}'
            record=f'{sum(vals>0)}/{len(vals)}' if np.any(vals) else f'{len(vals)} 平'
            ax.text(j,i,f'{txt}    {record}',ha='center',va='center',color=INK,fontsize=10)
    cmap=LinearSegmentedColormap.from_list('effect',['#f3b993','#f9f9f5','#8edbc6'])
    cmap.set_bad('#edf1f4')
    ax.imshow(x,cmap=cmap,vmin=-1,vmax=1,aspect='auto')
    ax.set(xticks=range(len(envs)),xticklabels=[SHORT[k] for k in envs],yticks=range(len(names)),yticklabels=labels)
    ax.set_xticks(np.arange(-.5,len(envs)),minor=True)
    ax.set_yticks(np.arange(-.5,len(names)),minor=True)
    ax.grid(which='minor',color='white',lw=2)
    ax.tick_params(axis='both',which='both',length=0,pad=9)
    ax.xaxis.tick_top()
    ax.set_title(title,fontsize=17,loc='left',pad=22)
    fig.supxlabel(caption+'\n格内为平均差和胜出数 / 配对数，全平时标注平局数。颜色按（胜 − 负）/ 配对数，青色胜多，橙色负多，灰格缺少配对。',fontsize=10)
    save(fig,filename)

def context(scores):
    fig,(ax,b)=plt.subplots(1,2,figsize=(16,7.3),layout='constrained',gridspec_kw={'width_ratios':[1,1.1]})
    start=np.zeros(len(scores))
    for k,name in enumerate(['控制','探索','观测','不确定性','时序']):
        v=np.array([float(row[k]) for row in scores.values()])
        ax.barh(range(len(scores)),v,left=start,color=PALETTE[k],height=.60,label=name)
        for i,x in enumerate(v):
            if x: ax.text(start[i]+x*.5,i,f'{x:g}',ha='center',va='center',fontsize=9,color='white')
        start+=v
    for i,x in enumerate(start): ax.text(x+.12,i,f'{x:.1f}',ha='left',va='center',weight='bold')
    ax.set(yticks=range(len(scores)),yticklabels=[SHORT[e] for e in scores],xlim=(0,10))
    ax.invert_yaxis()
    ax.set_title('任务难度    /    五项合计，满分 10',loc='left',pad=15)
    ax.legend(ncol=3,bbox_to_anchor=(.5,-.07),loc='upper center',frameon=False)
    grid(ax)
    libs=sorted(records(DATA/'stars.csv'),key=lambda r:-int(r['stars']))
    for i,r in enumerate(libs):
        n=int(r['stars'])
        b.barh(i,n,color=TEAL if i%2==0 else '#6295a3',height=.62)
        b.text(n+240,i,f'{n:,}',va='center',fontsize=8)
    b.set(yticks=range(len(libs)),yticklabels=[r['repository'] for r in libs],xlim=(0,20000))
    b.tick_params(axis='y',labelsize=8)
    b.set_title('GitHub Stars    /    2026-12-13 至 14 快照',loc='left',pad=15)
    b.invert_yaxis()
    grid(b)
    fig.supxlabel('左侧为研究者评分，与算力成本独立。右侧按仓库统计，Stars 仅反映关注度。',fontsize=10)
    save(fig,'landscape')

def paired(runs):
    panel=[('human','ObsRMS','ObsRMS_AdaptiveKL'),('human','ObsRMS_LR4e-5','ObsRMS_AdaptiveKL'),
           ('lunar','P4','ObsRMS'),('walker','P4','Std05'),('history','P4','P4_entropy_0001'),('shift','P4','DistShift2')]
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for ax,(e,a,b) in zip(axes.flat,panel):
        sets=group(runs,e)
        base={r['seed']:r['score'] for r in sets[a]}
        dest={r['seed']:np.mean(r['transfer']) for r in sets[a]} if e=='shift' else {r['seed']:r['score'] for r in sets[b]}
        for seed,val in dest.items():
            ax.plot([0,1],[base[seed],val],marker=MARKS[seed],lw=1.8,c=PALETTE[seed+1],alpha=.88,ms=6)
        d=[val-base[s] for s,val in dest.items()]
        ax.set_title(f'{SHORT[e]}   ·   {sum(x>0 for x in d)}/{len(d)} 提升',loc='left',fontsize=11)
        ax.set_xticks([0,1],['DistShift1','DistShift2'] if e=='shift' else [label(e,x).replace(' + ','\n+ ') for x in (a,b)])
        ax.set_xlim(-.26,1.26)
        grid(ax,'y')
    fig.suptitle('同种子连线    /    最终权重的固定 30 回合均值',fontsize=17,weight='bold')
    fig.supxlabel('蓝绿色 0    橙色 1    紫色 2    蓝色 3    红色 4    ·    训练种子相同的左右两点相连，完全重合的线会叠在一起。',fontsize=10)
    save(fig,'pairs')

def diagnosis(diag):
    fig,axes=plt.subplots(2,3,figsize=(15,7.5),layout='constrained')
    keys=[('kl','联合 KL'),('clip','Clip Fraction'),('lr','Actor 学习率'),('ev','解释方差'),('actor_grad','Actor 梯度范数'),('bound','采样动作贴边率')]
    algos=['ObsRMS','ObsRMS_LR4e-5','ObsRMS_AdaptiveKL']
    for ax,(key,title) in zip(axes.flat,keys):
        for i,a in enumerate(algos):
            v=[next(t[key] for t in diag if t['env']=='human' and t['algo']==a and t['seed']==s and t['period']==p)
               for s in [3,4] for p in ['early','late']]
            mat=np.array(v).reshape(2,2)
            x=np.arange(2)+(i-1)*.23
            ax.bar(x,mat.mean(0),width=.20,color=[TEAL,BLUE,ORANGE][i],label=label('human',a))
            for row in mat: ax.scatter(x,row,color='white',edgecolor=INK,s=20,zorder=5)
        ax.set_title(title,loc='left',fontsize=11)
        ax.set_xticks([0,1],['前 488 次','末 50 次'])
        grid(ax,'y')
    axes.flat[4].legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.14),ncol=3)
    fig.suptitle('Humanoid    /    有共同诊断日志的种子 3 和 4',fontsize=17,weight='bold')
    fig.supxlabel('点为各训练种子的阶段中位数（贴边率取均值），柱为两种子的平均。原 P4 和 ObsRMS 早期三个种子缺少同口径日志。',fontsize=9)
    save(fig,'diagnostics')

def interrupted_kl(checks):
    """原始曲线截至最后一条有限记录，空出的第 51 个点仅显示独立重放的结果。"""
    runs=defaultdict(list)
    for row in records(DATA/'interrupted_kl.csv'):
        key=(row['algorithm'],int(row['training_seed']))
        runs[key].append((int(row['update']),float(row['mean_kl'])))
    assert len(runs)==9
    replay={(r['algorithm'],int(r['seed']),int(r['update'])):float(r['fixed'])
            for r in records(DATA/'lunar_kl.csv')}
    for seed,stop,first,value,status in checks:
        if first==stop and '确认' in status:
            replay['CNN84',seed,stop]=float(value)
    fig,axes=plt.subplots(3,3,figsize=(16,9),layout='constrained')
    for ax,((a,seed),points) in zip(axes.flat,runs.items()):
        x,y=np.array(points[-50:]).T
        stop=len(points)+1
        assert np.array_equal(x,np.arange(stop-50,stop)) and np.isfinite(y).all()
        task='Seaquest' if a=='CNN84' else 'LunarLander'
        ax.set_title(f'{task}    /    {DISPLAY.get(a,a)}    /    seed {seed}',loc='left',fontsize=11)
        ax.plot(x,y,color=BLUE,lw=1.65)
        ax.scatter(x[-1],y[-1],color=BLUE,s=24)
        ax.axvline(stop,color=ORANGE,ls='--',lw=1.1)
        v=replay.get((a,seed,stop))
        if v is not None:
            ax.scatter(stop,v,color=ORANGE,marker='D',s=40,zorder=4)
        note=f'第 {stop} 次 · '+(f'重放 {v:.5f}' if v is not None else '待核实')
        ax.text(.98,.93,note,ha='right',va='top',transform=ax.transAxes,color=ORANGE,
                bbox={'facecolor':'white','alpha':.86,'edgecolor':'none','pad':2})
        ax.set_xticks(np.arange(stop-50,stop+1,10))
        ax.set_xlim(stop-51,stop+2)
        ax.set_ylim(0,max(max(y),v or 0)*1.25)
        grid(ax,'y')
    fig.suptitle('9 条原始中断记录    /    中断前 50 次更新与同位置重放',fontsize=17,weight='bold')
    fig.supylabel('每次更新后的整批 KL（旧 ‖ 新）',fontsize=11)
    fig.supxlabel('横轴为更新次数，各图的纵轴独立。蓝线是原始 KL，未平滑。橙色虚线为原中断位置，菱形是修正后重放得到的有限值。',fontsize=10)
    save(fig,'interrupted_kl')


def render(snapshot,scores):
    runs=snapshot['runs']
    overview(runs)
    for e in NAMES: curves(runs,e)
    heatmap(runs,against_p4=True)
    heatmap(runs,against_p4=False)
    context(scores)
    paired(runs)
    diagnosis(snapshot['diag'])
    interrupted_kl(snapshot['checks'])
