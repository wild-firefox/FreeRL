"""从逐次计时重新生成分项表和三张图。不会启动训练。"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

ROOT = Path(__file__).resolve().parent
MODES = ('cpu', 'hybrid', 'cuda')
NAMES = ('CPU', '混合', 'GPU')
COLORS = ('#24649c', '#01856b', '#cb6924')
plt.rcParams.update({'font.sans-serif': ['Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans'],
                     'axes.unicode_minus': False, 'font.size': 11,
                     'text.color': '#142e42', 'axes.labelcolor': '#142e42'})


def load(folder):
    groups = defaultdict(dict)
    with (folder/'raw.csv').open(encoding='utf8') as f:
        for r in csv.DictReader(f):
            i, key = int(r['case']), (r['mode'], int(r['seed']))
            if key in groups[i]:
                raise ValueError(f'重复记录 {i}, {key}')
            groups[i][key] = r
    return groups


def summarize(group):
    if set(group) != {(m, s) for m in MODES for s in range(3)}:
        raise ValueError('需要每种模式的 0、1、2 三个种子')
    base = group['cpu', 0]
    result = {k:base[k] for k in ('case','env','arch','depth','width','parameters')}
    if not all(all(r[k] == v for k,v in result.items()) for r in group.values()):
        raise ValueError('同组的环境、结构或参数量不一致')
    if not all(group['cpu', s]['actions'] == group['hybrid', s]['actions'] for s in range(3)):
        raise ValueError(f"首批动作不一致 {base['case']}")
    values = {}
    for mode in MODES:
        def field(k):
            return [float(group[mode,s][k]) for s in range(3)]
        times = field('total_s')
        if not np.allclose(times, np.add(field('rollout_s'), field('learn_s')), rtol=1e-9):
            raise ValueError('分项计时不一致')
        values[mode] = times
        for k in ('total_s','rollout_s','learn_s','rss_end_mib','gpu_peak_mib','system_cpu_pct'):
            result[mode+'_'+k] = median(field(k))
        result[mode+'_min'] = min(times)
        result[mode+'_max'] = max(times)
    for mode in ('cpu','cuda'):
        ref, hybrid = values[mode], values['hybrid']
        result[mode+'_ratio'] = median(ref) / median(hybrid)
        result[mode+'_saving'] = 100 * (1 - median(hybrid)/median(ref))
        result[mode+'_wins'] = sum(h < r for h,r in zip(hybrid, ref))
    return result


def name(r):
    return r['env'].replace('MiniGrid-', '').replace('ALE/', '').split('-v')[0]


def label(r):
    if r['arch']=='CNN':
        return 'CNN84'
    if r['env'].startswith('ALE/'):
        return 'MLP84'
    return 'TCN' if r['arch']=='TCN' else 'MLP'


def environment_plot(rows, path):
    fig, ax = plt.subplots(figsize=(12, 8.8))
    fig.subplots_adjust(left=.258, right=.87, top=.83, bottom=.11)
    fig.text(.04, .94, '各采 2,048 步，三种设备模式各花多久？', fontsize=19, weight='bold')
    fig.text(.04, .894, '单环境  ·  采样 + GAE + 48 个小批更新  ·  圆点为三次中位数，线段为最小至最大值', color='#536d80')
    y = np.arange(len(rows))
    ax.set_xscale('log')
    ax.minorticks_off()
    ticks = [.25,.5,1,2,4,8,16,32,64]
    limit = max(r[m+'_max'] for r in rows for m in MODES)
    ax.set_xticks([x for x in ticks if x < limit * 1.35], [str(x) for x in ticks if x < limit * 1.35])
    ax.set_xlim(.24,limit * 1.35)
    ax.set_yticks(y,[f"{name(r)}   /   {label(r)}" for r in rows])
    ax.set_ylim(len(rows)-.5, -.5)
    ax.grid(axis='x',color='#dae6eb')
    ax.set_axisbelow(True)
    for i,r in enumerate(rows):
        if i%2==0:
            ax.axhspan(i-.49,i+.49,color='#f4f8fa',zorder=-1)
        value = r['cpu_saving']
        ax.text(1.04,i,f"{value:+.1f}%",va='center',transform=ax.get_yaxis_transform(),
                color=COLORS[1] if value>0 else '#ad532b', weight='bold')
    ax.text(1.015,1.028,'混合比 CPU\n节省时间',fontsize=10,transform=ax.transAxes)
    for j,(mode,title,color) in enumerate(zip(MODES,NAMES,COLORS)):
        v=[r[mode+'_total_s'] for r in rows]
        pos=y+(j-1)*.225
        ax.hlines(pos, [r[mode+'_min'] for r in rows],[r[mode+'_max'] for r in rows],color=color,lw=2,alpha=.55)
        ax.scatter(v,pos,c=color,s=33,label=title,zorder=3)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=8)
    ax.set_xlabel('每次迭代用时（秒，对数轴）   ← 越靠左越快', labelpad=12)
    ax.legend(ncol=3,loc='lower left',bbox_to_anchor=(0,1.0),frameon=False)
    fig.savefig(path,dpi=160)
    plt.close(fig)


def network_plot(rows, path):
    fig, axes = plt.subplots(1,2,figsize=(12.8,5.6),gridspec_kw={'width_ratios':[1.,1.3]})
    fig.subplots_adjust(top=.75,bottom=.17,wspace=.32, left=.085, right=.975)
    fig.text(.04,.91,'LunarLander   /   增加网络计算量，收益如何变化？',fontsize=18,weight='bold')
    fig.text(.04,.85,'相对 CPU 的耗时降幅  ·  正值代表混合模式更快  ·  每个点都采 2,048 步并执行 48 个小批更新', color='#536d80')
    data = {(r['arch'],int(r['depth']),int(r['width'])):r['cpu_saving'] for r in rows}
    ax=axes[0]
    depths=[1,2,4,8]
    widths=[128,256,512]
    grid=np.array([[data['P4',d,w] for w in widths] for d in depths])
    ax.imshow(grid,aspect='auto',cmap='BrBG',norm=TwoSlopeNorm(vmin=-100,vcenter=0,vmax=100))
    for i,j in np.ndindex(grid.shape):
        x=grid[i,j]
        ax.text(j,i,f'{x:+.1f}%',ha='center',va='center',color='white' if abs(x)>56 else '#102f40',weight='bold')
    ax.set_xticks(range(3),widths)
    ax.set_yticks(range(4),depths)
    ax.set_xlabel('每个隐藏层的单元数')
    ax.set_ylabel('隐藏层数')
    ax.set_title('MLP   /   Actor、Critic 同时改变',loc='left',pad=12)
    ax=axes[1]
    sizes=[(1,32),(2,32),(4,32),(6,32),(8,32),(4,16),(4,64),(4,128),(4,256)]
    sizes=[(d,w) for d,w in sizes if ('TCN',d,w) in data]
    for j,(d,w) in enumerate(sizes):
        x=data['TCN',d,w]
        ypos=j+(j>=5)*.65
        ax.barh(ypos,x,color=COLORS[1] if x>=0 else COLORS[2],height=.62)
        ax.text(x+(1 if x>=0 else -1),ypos,f'{x:+.1f}%',va='center',ha='left' if x>=0 else 'right',fontsize=10)
    ax.axvline(0,lw=.8,color='#90a7b3')
    ax.axhline(4.85,lw=1,color='#dae6eb')
    ax.set_yticks([j+(j>=5)*.65 for j in range(len(sizes))],[f'{d} × {w}' for d,w in sizes])
    tcn=[x for (a,d,w),x in data.items() if a=='TCN']
    ax.set_xlim(min(0,min(tcn)-15),max(tcn)+16)
    ax.invert_yaxis()
    ax.set_xlabel('混合模式节省时间（%）')
    ax.set_title('TCN   /   残差块数 × 通道数',loc='left',pad=12)
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
    fig.savefig(path,dpi=160)
    plt.close(fig)


def crossover_plot(rows, path):
    fig, axes = plt.subplots(1,2,figsize=(12.8,5.2))
    fig.subplots_adjust(top=.73, bottom=.15, left=.07, right=.98, wspace=.18)
    fig.text(.04,.905,'加宽网络后，混合模式还能快过 GPU 吗？',fontsize=18,weight='bold')
    fig.text(.04,.84,'LunarLander   /   每次迭代用时中位数（秒，对数轴）  ·  越低越快', color='#536d80')
    for ax,arch,depth,title in zip(axes,['P4','TCN'],[2,4],['MLP   /   固定 2 个隐藏层','TCN   /   固定 4 个残差块']):
        rs=sorted((r for r in rows if r['arch']==arch and int(r['depth'])==depth),
                  key=lambda r:int(r['width']))
        x=np.arange(len(rs))
        ax.set_yscale('log')
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#dae6eb')
        ax.set_title(title, loc='left', pad=9)
        for m,color,label_ in zip(MODES,COLORS,NAMES):
            y=[r[m+'_total_s'] for r in rs]
            ax.plot(x,y,'o-',lw=2.3,label=label_,color=color,ms=6)
        ax.set_xticks(x,[r['width'] for r in rs])
        ax.set_xlabel('隐藏层宽度' if arch=='P4' else '卷积通道数',labelpad=6)
        low, high=ax.get_ylim()
        ticks=[v for v in [.25,.5,1,2,4,8,16,32,64,128] if low<=v<=high]
        ax.set_yticks(ticks,[str(v) for v in ticks])
        ax.minorticks_off()
        ax.tick_params(length=0,pad=6)
        ax.spines[:].set_visible(False)
    axes[1].legend(ncol=3,loc='lower right',bbox_to_anchor=(1,1.19),frameon=False)
    fig.savefig(path,dpi=150)
    plt.close(fig)


def build(folder, repeat=None):
    groups=load(folder)
    if repeat:
        if (folder/'machine.json').read_bytes() != (repeat/'machine.json').read_bytes():
            raise ValueError('硬件或版本不匹配')
        replacements = load(repeat)
        if set(replacements) != set(range(1, 11)):
            raise ValueError('复测应包含五个环境的 MLP 和 TCN 共十组')
        for key, replacement in replacements.items():
            if key in groups and any(r['actions'] != groups[key][k]['actions'] for k,r in replacement.items()):
                raise ValueError(f'复测动作不一致 {key}')
            groups[key]=replacement
    if not groups:
        raise ValueError('空的计时文件')
    rows=[summarize(groups[i]) for i in sorted(groups)]
    with (folder/'summary.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    defaults={('P4', '2', '128'), ('TCN', '4', '32'), ('CNN', '0', '0')}
    environments=[r for r in rows if (r['arch'],r['depth'],r['width']) in defaults]
    env_order=list(dict.fromkeys(r['env'] for r in environments))
    environments.sort(key=lambda r:env_order.index(r['env']))
    scan=[r for r in rows if r['env']=='LunarLander-v3']
    scan.sort(key=lambda r:(r['arch'],int(r['width']),int(r['depth'])))
    sections=[('各环境的默认网络',environments),('LunarLander 的网络规模',scan)]
    text=['# 完整计时表','', '各模式按三个种子的单次迭代总用时取中位数，单位为秒。节省时间为正表示混合模式更快。胜次按相同种子逐一比较。','']
    for title, group in sections:
        if not group:
            continue
        text+=['## '+title,'','| 环境 | 网络 | 层或块 × 宽度 | 总参数 | CPU | 混合 | GPU | 比 CPU 节省 | 胜次 | 比 GPU 节省 | 胜次 | 最快 |',
               '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        for r in group:
            shape=r['depth']+' × '+r['width'] if r['arch']!='CNN' else '3 层卷积'
            line=f"| {name(r)} | {label(r)} | {shape} | {int(r['parameters']):,} |"
            line+=''.join(f" {r[m+'_total_s']:.3f} |" for m in MODES)
            line+=''.join(f" {r[m+'_saving']:+.1f}% | {r[m+'_wins']}/3 |" for m in ('cpu','cuda'))
            fastest=min(range(len(MODES)),key=lambda i:r[MODES[i]+'_total_s'])
            text.append(line + ' ' + NAMES[fastest] + ' |')
        text.append('')
    text+=['## 采样与更新分项','', '每格依次为采样和更新各自的中位秒数。两者之和可能与总用时的中位数有差异。','',
           '| 编号 | 环境 | 网络 | CPU | 混合 | GPU |','|---|---|---|---:|---:|---:|']
    for r in rows:
        shape=f"{r['depth']}×{r['width']}" if r['arch']!='CNN' else ''
        line=f"| {r['case']} | {name(r)} | {label(r)} {shape} |"
        text.append(line+''.join(f" {r[m+'_rollout_s']:.3f} + {r[m+'_learn_s']:.3f} |" for m in MODES))
    text+=['', '## 计时波动和资源占用', '',
           '每格依次为三次迭代的最短至最长秒数、系统 CPU 占用中位数。显存列为 PyTorch 计量的进程峰值中位数，单位 MiB，仅列混合 / GPU。', '',
           '| 编号 | CPU | 混合 | GPU | 显存 |', '|---|---:|---:|---:|---:|']
    for r in rows:
        line=f"| {r['case']} |"
        line+=''.join(f" {r[m+'_min']:.2f}–{r[m+'_max']:.2f} · {r[m+'_system_cpu_pct']:.0f}% |" for m in MODES)
        text.append(line+f" {r['hybrid_gpu_peak_mib']:.0f} / {r['cuda_gpu_peak_mib']:.0f} |")
    (folder/'tables.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    if environments:
        environment_plot(environments,folder/'environments.png')
    # --cases 允许只重测几组。热力图要求完整的 MLP 网格，折线图要求每个网络至少有两个宽度。
    shapes={(r['arch'],int(r['depth']),int(r['width'])) for r in scan}
    if all(('P4',d,w) in shapes for d in (1,2,4,8) for w in (128,256,512)) and ('TCN',4,32) in shapes:
        network_plot(scan,folder/'networks.png')
    if all(sum((a,d)==pair for a,d,w in shapes)>=2 for pair in [('P4',2),('TCN',4)]):
        crossover_plot(scan,folder/'crossover.png')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=ROOT/'results')
    parser.add_argument('--repeat', type=Path, help='指定复测目录，整组采用复测，不筛选单个种子')
    opts=parser.parse_args()
    build(opts.folder, opts.repeat)
