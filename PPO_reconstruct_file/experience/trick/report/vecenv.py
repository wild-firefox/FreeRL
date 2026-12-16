"""从报告快照生成六任务采样对照。线上曲线与固定复评分别按可配对的种子统计。"""
from collect import SHORT, group, moments, write_csv
from plots import BLUE, TEAL, GREY, grid, plt, rolling, save
from tables import table
from matplotlib.lines import Line2D
import numpy as np


def samples(methods, *, online, paired):
    # Walker 专题的旧 P4 复用记录只有固定复评协议一致。
    base = [r for r in methods['P4'] if not (online and r.get('reused'))]
    vector = methods['VecEnv']
    if paired:
        common = {r['seed'] for r in base} & {r['seed'] for r in vector}
        base = [r for r in base if r['seed'] in common]
        vector = [r for r in vector if r['seed'] in common]
        assert [r['seed'] for r in base] == [r['seed'] for r in vector]
    return base, vector


def values(rows, key):
    return np.array([r[key] for r in rows], dtype=float)


def curves(tasks, paired):
    fig, axes = plt.subplots(3, 2, figsize=(16, 11.6))
    fig.subplots_adjust(left=.061, right=.98, top=.835, bottom=.115, hspace=.88, wspace=.15)
    fig.text(.06, .95, 'P4 单环境与向量化采样', fontsize=22, weight='bold')
    scope = '每项指标只比较共同种子' if paired else '每个环境展示全部 5 个 VecEnv 种子'
    fig.text(.06, .916, f'每批 2,048 步    /    已完成 30 组 VecEnv 训练    /    {scope}', color=GREY, fontsize=12)
    fig.legend([Line2D([], [], color=c, lw=3) for c in (BLUE, TEAL)],
               ['P4   1 × 2,048', 'VecEnv   8 × 256'], ncol=2, frameon=False, fontsize=12,
               loc='upper right', bbox_to_anchor=(.99, .97))
    for ax, (env, methods) in zip(axes.flat, tasks.items(), strict=True):
        online = samples(methods, online=True, paired=paired)
        fixed = samples(methods, online=False, paired=paired)
        name = 'Seaquest · MLP84' if env == 'sea' else SHORT[env]
        digits = 3 if env == 'shift' else 1
        ax.text(0, 1.31, name, transform=ax.transAxes, fontsize=14, weight='bold')
        times = [values(rows, 'minutes').mean() for rows in online]
        ax.text(1, 1.31, f'每种子用时   P4 {times[0]:.1f}   ·   VecEnv {times[1]:.1f} 分钟',
                transform=ax.transAxes, ha='right', color=GREY, fontsize=11)
        a, b = [values(rows, 'score').mean() for rows in fixed]
        m, n = map(len, fixed)
        text = (f'固定 30 回合（n={m}）    {a:.{digits}f} → {b:.{digits}f}     差值 {b-a:+.{digits}f}'
                if m == n else f'固定 30 回合    P4（n={m}）{a:.{digits}f}    ·    VecEnv（n={n}）{b:.{digits}f}')
        ax.text(0, 1.115, text, transform=ax.transAxes, color=GREY, fontsize=11)
        steps, = {r['steps'] for rows in online for r in rows}
        x = np.arange(1, steps + 1)
        for rows, color in zip(online, (BLUE, TEAL)):
            ys = np.stack([rolling(r['y']) for r in rows])
            avg, sd = ys.mean(axis=0), ys.std(axis=0, ddof=1)
            ax.fill_between(x, avg-sd, avg+sd, color=color, alpha=.14, lw=0)
            ax.plot(x, avg, color=color, lw=1.7)
        if env == 'grid' and all(not any(r['y']) for rows in online for r in rows):
            ax.text(.5, .59, '所有种子的在线回报均为 0', ha='center', transform=ax.transAxes, color=GREY)
        ax.set_xlim(0, steps)
        ax.set_xticks(np.linspace(0, steps, 6).round().astype(int))
        ax.locator_params(axis='y', nbins=4)
        grid(ax, 'y')
        m, n = map(len, online)
        counts = f'n={m}' if m == n else f'P4 n={m}   ·   VecEnv n={n}'
        ax.text(1, .04, '曲线与用时  '+counts, transform=ax.transAxes, ha='right', color=GREY,
                bbox=dict(facecolor='white', edgecolor='none', alpha=.9, pad=2))
    fig.supylabel('更新后的在线回报', x=.005)
    fig.text(.52, .069, '策略更新次数', ha='center', fontsize=12)
    fig.text(.06, .039, '每个种子先取最近至多 50 次更新的均值，再画跨种子均值 ±1 个样本标准差。箭头从 P4 指向 VecEnv，用时含在线评估。', color=GREY)
    fig.text(.06, .015, 'Walker 的 P4 种子 3、4 仅用于固定复评。MultiRoom 和 Seaquest 的 P4 只有种子 0–2。配对差仅用双方都有的种子。', color=GREY)
    save(fig, 'vecenv_paired' if paired else 'vecenv_all')


def vecenv_section(runs, draw):
    tasks = {e: group(runs, e) for e in ('walker', 'human', 'lunar', 'shift', 'grid', 'sea')}
    rows, results = [], []
    for env, methods in tasks.items():
        assert [r['seed'] for r in methods['VecEnv']] == list(range(5))
        for metric in ('last', 'tail', 'minutes', 'score'):
            base, vec = samples(methods, online=metric != 'score', paired=True)
            a, b = values(base, metric), values(vec, metric)
            row = dict(env=env, metric=metric, paired_seeds=','.join(str(r['seed']) for r in base),
                       n=len(base), wins=int(sum(b > a)))
            for key, v in (('P4', a), ('VecEnv', b), ('delta', b-a)):
                row.update({key+'_'+stat: x for stat, x in moments(v).items()})
                row.update({f"{key}_seed_{r['seed']}": x for r, x in zip(base, v)})
            results.append(row)
            if metric == 'minutes':
                timing = [len(base), f'{a.mean():.1f} → {b.mean():.1f}', f'{a.mean()/b.mean():.2f}×']
            if metric == 'score':
                d = 3 if env == 'shift' else 1
                rows.append([SHORT[env], *timing, len(base), f'{a.mean():.{d}f} → {b.mean():.{d}f}',
                             f'{(b-a).mean():+.{d}f} ± {(b-a).std(ddof=1):.{d}f}', f'{row["wins"]}/{len(base)}'])
    write_csv('vecenv_pairs.csv', results)
    if draw:
        curves(tasks, paired=True)
        curves(tasks, paired=False)
    return table(['任务', '用时 n', '分钟 / 种子', '用时比 P4 ÷ VecEnv', '复评 n', '固定 30 回报', '配对差 ± SD', '提高'], rows)
