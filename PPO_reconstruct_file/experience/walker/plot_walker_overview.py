"""重画 Walker 的 12 组配对消融图。输入为已完成批次的协议、模型配置、结果和 TensorBoard 事件。"""
import json
import sys
from pathlib import Path

import numpy as np
from plot_walker_ablation import clean, plt, read_batch, read_run

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from PPO2_utils import device_mode
BASE = HERE / 'logs' / 'walker_5seeds_20261203-161237-469065'
EXTRA = HERE / 'logs' / 'walker_p4_entropy_0001_20261204-123922'
ENT = 'P4_entropy_0001'
ORDER = ('A', 'E', 'B', 'C', 'F', 'D', 'P2', 'P3', 'P4', ENT, 'V2', 'V3')
SEEDS = range(5)
WINDOW = 50
COLORS = dict(zip(ORDER, ('#516579', '#cc850e', '#017d79', '#955c25', '#007aae',
                           '#80598b', '#bf6233', '#855b95', '#205eac', '#ad492f',
                           '#bd693f', '#338260')))


def load_runs():
    p = json.loads((BASE / 'protocol.json').read_text(encoding='utf-8'))
    q = json.loads((EXTRA / 'protocol.json').read_text(encoding='utf-8'))
    assert p['seeds'] == q['seeds'] == list(SEEDS)
    assert p['selection_terrains'] == q['terrains'] == list(range(91000, 91030))
    assert p['budget'] == q['budget'] == 2000 and p['ppo']['horizon'] == 2048
    assert q['ppo'] == dict(p['ppo'], ent_weight=.001)
    settings = dict(p['groups'], **{ENT: q['settings']})
    assert set(settings) == set(ORDER) and q['settings'] == dict(settings['P4'], ent_weight=.001)
    _, runs, horizon = read_batch(BASE)
    for seed in SEEDS:
        runs[ENT, seed] = read_run(EXTRA, ENT, seed, q['terrains'], q['budget'], horizon)
    for (g, s), (job, _, minutes) in runs.items():
        assert job['settings'] == settings[g] and minutes > 0
        cfg = json.loads(Path(job['checkpoint']).with_name('config.json').read_text(encoding='utf-8'))
        assert cfg['seed'] == s and cfg['num_iterations'] == 2000 and cfg['id'] == 'BipedalWalker-v3'
        assert device_mode(cfg) == 'cpu' and cfg['cpu_threads'] == 1
        assert cfg['iteration_eval']['interval'] == cfg['PPO']['eval_episodes'] == 1
    return settings, runs


def name(group):
    return 'P4 + 熵 0.001' if group == ENT else group


def overview(settings, runs):
    fig, (table, ax) = plt.subplots(1, 2, figsize=(15, 7.4), sharey=True,
                                    gridspec_kw={'width_ratios': [1.55, 1]}, layout='constrained')
    fig.suptitle('Walker 消融参数与最终回报', fontsize=20, weight='bold')
    table.set_title('每行一种配置', loc='left')
    ax.set_title('相同 30 个地形复评   ·   五个训练种子', loc='left')
    columns = [0, .20, .34, .45, .57, .69, .87]
    for x, header in zip(columns, ('组别', '学习率', '熵系数', '均值', '执行动作', '环境 × 步数', 'GAE 切段')):
        table.text(x, -.85, header, weight='bold', fontsize=10)
    seed_colors = ['#11699a', '#b65b23', '#25825d', '#835b91', '#737c38']
    compare_to = {'E':'A', 'B':'E', 'C':'A', 'F':'C', 'D':'F', 'P2':'B', 'P3':'B',
                  'P4':'P2', ENT:'P4', 'V2':'P4', 'V3':'V2'}
    keys = ('lr_decay', 'ent_weight', 'tanh_mean', 'tanh_action', 'num_envs', 'gae_segment_steps')
    for i, g in enumerate(ORDER):
        cfg = settings[g]
        fields = (name(g), '衰减' if cfg['lr_decay'] else '固定', f"{cfg['ent_weight']:g}",
                  'tanh' if cfg['tanh_mean'] else '线性', 'tanh' if cfg['tanh_action'] else 'clip',
                  f"{cfg['num_envs']} × {2048 // cfg['num_envs']}", str(cfg['gae_segment_steps'] or '无'))
        table.text(columns[0], i, fields[0], va='center', fontsize=10)
        for x, value, key in zip(columns[1:], fields[1:], keys):
            changed = g in compare_to and cfg[key] != settings[compare_to[g]][key]
            tint = dict(facecolor='#e4f1f3', edgecolor='none', pad=2) if changed else None
            table.text(x, i, value, va='center', fontsize=10, bbox=tint)
        if i in (3, 6, 9, 10):
            for a in (table, ax):
                a.axhline(i-.5, color='#d3d9dd', lw=.8)
        v = np.array([runs[g,s][0]['final_mean'] for s in SEEDS])
        ax.errorbar(v.mean(), i, xerr=v.std(ddof=1), fmt='D', color='#263944', capsize=3, ms=4)
        for s in SEEDS:
            ax.scatter(v[s], i+(s-2)*.105, s=21, color=seed_colors[s], label=f'seed {s}' if i==0 else None)
        ax.text(1.01, i, f'{v.mean():.1f} ± {v.std(ddof=1):.1f}', va='center',
                transform=ax.get_yaxis_transform(), fontsize=9)
    table.set(xlim=(-.02,1.03), ylim=(len(ORDER)-.45,-1.1))
    table.axis('off')
    ax.set(yticks=[], xlabel='每个训练种子的 30 回合均值   ·   菱形及横线为五种子均值 ± 1 SD')
    clean(ax,'x')
    ax.legend(ncol=5, loc='upper center', bbox_to_anchor=(.48,-.1), frameon=False, fontsize=8)
    fig.supxlabel('每组 2,000 次更新 × 2,048 步   ·   γ 0.99   ·   λ 0.95   ·   PPO clip 0.2   ·   6 epochs   ·   minibatch 256', fontsize=10)
    fig.savefig(HERE / 'Walker_ablation_overview.png', dpi=165)
    plt.close(fig)


def rolling(series):
    return np.convolve(series[1:], np.ones(WINDOW)/WINDOW, mode='valid')


def learning_curves(runs):
    panels = [('固定学习率下的熵系数', ('A','E','B')),
              ('衰减学习率下的熵系数', ('C','F','D')),
              ('高斯均值与执行动作', ('B','P2','P3','P4')),
              ('GAE 切段与环境数', ('P4','V2','V3')),
              ('P4 加入熵奖励', ('P4',ENT))]
    fig, axes = plt.subplots(3,2,figsize=(15,12),layout='constrained')
    fig.suptitle('BipedalWalker-v3   |   更新后的评估回报', fontsize=20, weight='bold')
    x = np.arange(WINDOW,2001)
    for ax,(title,groups) in zip(axes.flat,panels):
        for g in groups:
            smooth = np.stack([rolling(runs[g,s][1]) for s in SEEDS])
            m, sd = smooth.mean(0), smooth.std(0,ddof=1)
            mins = np.mean([runs[g,s][2] for s in SEEDS])
            label = name(g)
            if g in ('A','B','C','D','E','F') and title.endswith('熵系数'):
                label += '  熵 '+{'A':'0.01','E':'0.001','B':'0','C':'0.01','F':'0.001','D':'0'}[g]
            elif title == '高斯均值与执行动作':
                label += '  '+{'B':'tanh / clip','P2':'线性 / clip','P3':'tanh / tanh','P4':'线性 / tanh'}[g]
            elif title == 'GAE 切段与环境数':
                label += '  '+{'P4':'单环境整批','V2':'单环境切段','V3':'8 环境切段'}[g]
            ax.fill_between(x,m-sd,m+sd,color=COLORS[g],alpha=.11,lw=0)
            ax.plot(x,m,color=COLORS[g],lw=1.6,label=f'{label}   {mins:.1f} 分')
        ax.set(title=title,xlim=(0,2000))
        ax.legend(loc='lower right',fontsize=9,ncol=2,frameon=False)
        clean(ax)
    main_axes = list(axes.flat)[:5]
    limits = [ax.get_ylim() for ax in main_axes]
    for ax in main_axes:
        ax.set_ylim(min(lo for lo,_ in limits),max(hi for _,hi in limits))
    ax = axes[-1,-1]
    series = runs['P4',3][1]
    start,end = 1901,2000
    idx = np.arange(start,end+1)
    ax.axvspan(1951,2000,color='#e0ecf4',label='末点窗口 1951–2000')
    ax.plot(idx,series[idx],color='#89949a',lw=.9,marker='.',ms=3,label='每次更新的 1 回合')
    ax.plot(idx,rolling(series)[idx-WINDOW],color=COLORS['P4'],lw=2,label='最近 50 次的均值')
    ax.set(title='滑动平均示例   ·   P4，seed 3，最后 100 次',xlim=(1901,2000))
    ax.legend(fontsize=8,loc='best',frameon=False)
    clean(ax)
    fig.supylabel('评估回报')
    fig.supxlabel('策略更新次数（每次 2,048 个训练环境步）\n每种子取最近 50 次均值，再对 5 个种子取均值 ± 1 个样本标准差。图例用时为每个种子的平均分钟数。',fontsize=10)
    fig.savefig(HERE/'Walker_ablation_learning_curves.png',dpi=165)
    plt.close(fig)


if __name__ == '__main__':
    settings, runs = load_runs()
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False})
    overview(settings,runs)
    learning_curves(runs)
    for g in ORDER:
        v = [runs[g,s][1][-1] for s in SEEDS]
        final = [runs[g,s][0]['final_mean'] for s in SEEDS]
        minutes = np.mean([runs[g,s][2] for s in SEEDS])
        print(g, *(f'{z:.2f}' for z in [*v,np.mean(v),np.std(v,ddof=1),*final,np.mean(final),np.std(final,ddof=1),minutes]))
    print('P4 seed 3 MA50 at 2000:', rolling(runs['P4',3][1])[-1])

