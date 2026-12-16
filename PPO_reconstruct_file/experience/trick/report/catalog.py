"""从候选任务评分与协议覆盖表生成图、正文和可筛选明细。"""
from collect import DATA, records, write_csv
from plots import plt, np, INK, TEAL, PALETTE, grid, save, LinearSegmentedColormap
from tables import table
from resources import freerl_budget, public_labels

AXES=['控制','探索','观测','不确定性','时序']
ABILITIES=['运动平衡','长程探索','视觉噪声','动力学迁移','地图迁移','精细操作','持续任务','事件时钟','历史漂移']
ROLES=['核心','扩展','验证','待扩展','候选']


def tasks():
    source=records(DATA/'source/environments.csv')
    scores={r['环境']:r for r in source+records(DATA/'extra_tasks.csv')}
    catalog=[]
    for role in records(DATA/'task_roles.csv'):
        name=role['环境']
        row=scores.pop(name)
        values=[float(row[k]) for k in AXES]
        code=role.pop('九项覆盖')
        assert len(code)==len(ABILITIES) and set(code)<=set('012')
        assert sum(values)==float(row['难度']) and set(values)<={0,.5,1,1.5,2}
        tag='资料量表' if row in source else '补评'
        catalog.append(dict(**role,**dict(zip(AXES,values)),难度=sum(values),评分=tag,来源=row['来源'],
                            **dict(zip(ABILITIES,map(int,code)))))
    assert not scores
    write_csv('candidates.csv',catalog)
    return catalog


def directory(rows,evidence):
    scores=[]
    coverage=[]
    for r,info in zip(rows,evidence,strict=True):
        assert r['环境']==info['task']
        link=f"[{r['环境']}]({r['来源']})"
        scores.append([f"{info['id']:02d} · {link}",r['任务族'],r['定位'],*[f'{r[k]:g}' for k in AXES],f"{r['难度']:.1f}",
                    *public_labels(info),freerl_budget(info),r['为什么纳入或暂缓']])
        coverage.append([link,r['定位'],*['—◐●'[r[k]] for k in ABILITIES]])
    return dict(candidates=table(['环境','任务族','定位',*AXES,'总分','起步资源 · 公开案例','公开用时与步数','FreeRL 用时与步数','保留或暂缓理由'],scores),
                matrix=table(['能力矩阵','定位',*ABILITIES],coverage))


def plot_directory(rows):
    fig,(a,b)=plt.subplots(1,2,figsize=(17.6,16),layout='constrained',gridspec_kw={'width_ratios':[1.14,1]})
    left=np.zeros(len(rows))
    for i,key in enumerate(AXES):
        v=np.array([r[key] for r in rows])
        a.barh(range(len(rows)),v,left=left,label=key,height=.7,color=PALETTE[i])
        for k,x in enumerate(v):
            if x>0: a.text(left[k]+x/2,k,f'{x:g}',fontsize=8,ha='center',va='center',color='white')
        left+=v
    for i,r in enumerate(rows):
        a.text(left[i]+.11,i,f"{r['难度']:.1f}",va='center',weight='bold',fontsize=9)
    a.set(yticks=range(len(rows)),yticklabels=[r['环境'] for r in rows],xlim=(0,10.8),ylim=(len(rows)-.5,-.5))
    for tick,r in zip(a.get_yticklabels(),rows):
        if r['定位'] in ('核心','扩展','验证'):
            tick.set_color(TEAL)
            tick.set_weight('bold')
    grid(a)
    a.tick_params(axis='y',labelsize=9)
    a.xaxis.tick_top()
    a.legend(loc='lower left',bbox_to_anchor=(0,1.03),ncol=5,frameon=False)
    b.imshow([[r[k] for k in ABILITIES] for r in rows],vmin=0,vmax=2,aspect='auto',
             cmap=LinearSegmentedColormap.from_list('abilities',['#f0f4f6','#a9d8d3',TEAL]))
    b.set(yticks=range(len(rows)),yticklabels=[r['定位'] for r in rows],xticks=range(9),
          xticklabels=[k[:2]+'\n'+k[2:] for k in ABILITIES])
    b.yaxis.tick_right()
    b.xaxis.tick_top()
    b.set_xticks(np.arange(-.5,9,1),minor=True)
    b.set_yticks(np.arange(-.5,len(rows),1),minor=True)
    b.grid(which='minor',color='white',lw=1.3)
    b.tick_params(which='both',length=0,labelsize=9)
    for i,row in enumerate(rows[1:],1):
        if row['任务族']!=rows[i-1]['任务族']:
            for ax in (a,b): ax.axhline(i-.5,lw=.8,color='#c0cdd4')
    b.set_title('深绿  直接考察         浅绿  部分或需额外协议         灰  未直接考察',pad=12,fontsize=11)
    fig.suptitle(f'{len(rows)} 项候选任务   /   五项难度评分与九项能力覆盖',fontsize=18,weight='bold')
    fig.supxlabel('加粗绿色名称为 FreeRL 已有实验。难度总分 10 分，覆盖按任务设计判断。具备测试条件不代表已通过验证。',fontsize=10)
    save(fig,'candidates')
