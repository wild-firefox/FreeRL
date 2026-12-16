"""按 MultiRoom N6 的原训练配置重建 reset 序列，不加载模型或改变历史记录。"""
from collections import defaultdict
import sys

from collect import DATA, NAMES, ROOT, obj, write_csv

sys.path.insert(0, str(ROOT.parents[1]))
from experience.benchmark.benchmark_envs import make_env


def scene(env):
    return env.grid.encode().tobytes(), tuple(env.agent_pos), env.agent_dir


def verify(seed, runs):
    # N6 只在生成新地图时使用环境 RNG。观测包装器和 step 不推进该 RNG。
    train = make_env(NAMES['grid']).unwrapped
    online = make_env(NAMES['grid']).unwrapped
    fixed_seeds = list(range(91000, 91030))
    try:
        for r in runs:
            cfg = obj(ROOT / r['path'] / 'config.json')
            assert cfg['seed'] == seed and cfg['id'] == NAMES['grid']
            assert not cfg['env_reproducible'] and cfg['iteration_eval']['interval'] == 1
            assert cfg['PPO']['eval_episodes'] == 1 and cfg['PPO']['horizon'] == 2048
            assert cfg['final_eval_seeds'] == fixed_seeds and r['done']
        updates, = {len(r['y']) for r in runs}
        assert train.max_steps == 120 and 2048 >= 2 * train.max_steps
        # 另用更宽松的重合标准核对固定集，只看物体类别，不看颜色、位置朝向等初态信息。
        fixed = set()
        for s in fixed_seeds:
            online.reset(seed=s)
            fixed.add(online.grid.encode()[:, :, 0].tobytes())
        train.reset(seed=seed)
        online.reset(seed=seed)
        matches = 0
        overlaps = set()
        # 同一训练种子共用相同前缀。每个完成回合都立即 reset，含末尾可能尚未走完的一局。
        total = max(r['train_n'] for r in runs) + 1
        for i in range(total):
            train.reset()
            layout = train.grid.encode()[:, :, 0].tobytes()
            if layout in fixed:
                overlaps.add(layout)
            if i <= updates:
                online.reset()
                assert scene(train) == scene(online), (seed, i)
                if i > 0:
                    # 第 i 次更新前已走完至少 i+1 局，更新前基线不计入。
                    assert i * 2048 // train.max_steps >= i + 1
                    matches += 1
        assert matches == updates
        return dict(seed=seed, configurations=len(runs), train_resets_checked=total,
                    online_updates=updates, online_seen=matches,
                    fixed_layouts=len(fixed), fixed_overlaps=len(overlaps))
    finally:
        train.close()
        online.close()


def verify_runs(runs):
    by_seed = defaultdict(list)
    for run in runs:
        if run['env'] == 'grid' and run['algo'] != 'VecEnv':  # 仅重建单环境的完整序列
            by_seed[run['seed']].append(run)
    rows = []
    for seed, runs in sorted(by_seed.items()):
        rows.append(verify(seed, runs))
        print(rows[-1])
    write_csv('multiroom_resets.csv', rows)


if __name__ == '__main__':
    verify_runs(obj(DATA / 'runs.json')['runs'])
