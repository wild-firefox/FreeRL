"""在上一批实际配置上补齐 5 个种子，并增加固定及衰减 LR 下的熵系数 0.001。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
from pathlib import Path
from statistics import mean, stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experience.walker.train_walker_ablation import ENV, PROJECT, PPO_COBFIG, SELECTION_SEEDS, TRAIN_ITERATIONS, run_one, save_json
from train_batch import add_workers_argument

SOURCE = PROJECT / 'logs' / 'walker_ablation_20261202-203515-545426'
PANELS = {'entropy_fixed': ['A', 'E', 'B'], 'entropy_decay': ['C', 'F', 'D'],
          'action': ['B', 'P2', 'P3', 'P4'], 'sampling': ['P4', 'V2', 'V3']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', type=Path, help='继续已创建的五种子批次')
    add_workers_argument(parser)
    args = parser.parse_args()
    root = args.resume.resolve(strict=True) if args.resume else (
        PROJECT / 'logs' / f'walker_5seeds_{datetime.now():%Y%m%d-%H%M%S-%f}')
    root.relative_to(PROJECT / 'logs')
    source_summary = json.loads((SOURCE / 'summary.json').read_text(encoding='utf-8'))
    groups = source_summary['groups']
    groups['E'] = dict(groups['A'], ent_weight=0.001)
    groups['F'] = dict(groups['C'], ent_weight=0.001)
    seeds = list(range(5))
    budget = TRAIN_ITERATIONS[ENV]
    old_protocol = json.loads((SOURCE / 'protocol.json').read_text(encoding='utf-8'))
    assert old_protocol['ppo'] == PPO_COBFIG['PPO'] and old_protocol['budget'] == budget
    protocol = dict(environment=ENV, source=str(SOURCE), budget=budget, ppo=PPO_COBFIG['PPO'],
                    seeds=seeds, selection_terrains=list(SELECTION_SEEDS), groups=groups, panels=PANELS)
    if args.resume:
        if protocol != json.loads((root / 'protocol.json').read_text(encoding='utf-8')):
            raise ValueError('Resume requires the same five-seed protocol')
    (root / 'jobs').mkdir(parents=True, exist_ok=bool(args.resume))
    save_json(root / 'protocol.json', protocol)

    results, pending = {}, []
    for seed in seeds:
        for group, settings in groups.items():
            key = group, seed
            dest = root / 'jobs' / f'{group}_seed{seed}.json'
            old = SOURCE / 'jobs' / dest.name
            prior = dest if dest.exists() else old
            if not prior.exists():
                pending.append((key, None))
                continue
            r = json.loads(prior.read_text(encoding='utf-8'))
            checkpoint = Path(r['checkpoint'])
            assert r['seed'] == seed and r['settings'] == settings and checkpoint.is_file()
            assert r['steps'] == budget * protocol['ppo']['horizon']
            if r['terrain_seeds'] == protocol['selection_terrains']:
                assert len(r['returns']) == len(SELECTION_SEEDS)
                results[key] = r
                if prior != dest:
                    save_json(dest, r)
            else:
                pending.append((key, checkpoint))
    # 先完成四个复评，避免在长时间训练之后才发现历史模型不能读取。
    pending.sort(key=lambda job: job[1] is None)
    with (root / 'batch.log').open('a', encoding='utf-8', buffering=1) as log:
        def report(message):
            print(f'{datetime.now():%Y-%m-%d %H:%M:%S} {message}', file=log)
        report(f'workers={args.workers} reused={len(results)} reevaluate={sum(p is not None for _,p in pending)} '
               f'train={sum(p is None for _,p in pending)}')
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_one, root, group, seed, groups[group], budget, False,
                                   checkpoint=checkpoint): (group, seed) for (group, seed), checkpoint in pending}
            for future in as_completed(futures):
                group, seed = key = futures[future]
                try:
                    r = future.result()
                except Exception as exc:
                    report(f'FAILED {group} seed={seed} {exc!r}')
                    raise
                results[key] = r
                report(f"DONE {len(results)}/55 {group} seed={seed} final={r['final_mean']:.2f}")
        stages = []
        for title, names in PANELS.items():
            scores = {}
            for name in names:
                rows = [results[name, s] for s in seeds]
                scores[name] = {m: mean(r[m] for r in rows) for m in ('final_mean', 'last100')}
                scores[name]['final_std'] = stdev(r['final_mean'] for r in rows)
                scores[name]['last100_std'] = stdev(r['last100'] for r in rows)
            stages.append(dict(stage=title, seeds=seeds, scores=scores))
        save_json(root / 'summary.json', dict(groups=groups, stages=stages))
        from experience.walker.plot_walker_ablation import plot_batch
        plot_batch(root)
        report('FINISHED 55/55, figures saved')


if __name__ == '__main__':
    main()
