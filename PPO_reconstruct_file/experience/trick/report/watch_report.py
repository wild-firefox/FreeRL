"""跟踪已有训练，每批 Walker 配对复评完成后刷新报告，Seaquest 每约百万步刷新。"""
import argparse
import subprocess
import sys
import time
import traceback
from datetime import datetime

from collect import DATA, ROOT, NAMES, SEA_EXTRA, GRID_EXTRA, WALKER_EXTRA, WALKER_OBS, obj, read

LOG = SEA_EXTRA/'report_refresh.log'


def log(message):
    line=f'{datetime.now():%Y-%m-%d %H:%M:%S} {message}'
    with LOG.open('a',encoding='utf8') as stream:
        print(line,file=stream)
    print(line,flush=True)


def rebuild(flag):
    log(f'开始更新 {flag}')
    with LOG.open('a',encoding='utf8') as stream:
        for command in (['report/build_report.py',flag],['report/check_report.py']):
            subprocess.run([sys.executable,'-B','-X','utf8','-u',*command],cwd=ROOT,
                           stdout=stream,stderr=subprocess.STDOUT,check=True)
    log('已生成和核验两份报告')


def status():
    walker_files=list((WALKER_EXTRA/NAMES['walker']).glob('seed_*/RewardRMS/*/ppo_metrics.json'))
    walker_ready=len(walker_files)==2 and 'FINISHED completed=2/2 failed=[]' in read(WALKER_EXTRA/'batch.log')
    roots=[SEA_EXTRA/NAMES['sea']/f'seed_{i}'/'CNN84' for i in range(3)]
    verified=sum((p/'verified.json').is_file() for p in roots)
    updates=min(obj(p/'progress.json')['updates'] for p in roots)
    return walker_ready,verified,updates


def published():
    data=obj(DATA/'extensions.json')
    full=sum(r['algo']=='RewardRMS' and r['env']=='walker' for r in obj(DATA/'runs.json')['runs'])==5
    return full,sum(r['done'] for r in data['sea']),2442+min(len(r['suffix']) for r in data['sea'])


def main():
    full,completed,previous=published()
    log(f'开始跟踪 Walker 已入表={full}，Seaquest 完成={completed}，共同更新={previous}')
    while True:
        ready,verified,step=status()
        if ready and not full:
            rebuild('--refresh')
            full,completed,previous=published()
            if not full:
                raise RuntimeError('Walker 奖励缩放五种子缺失')
        elif verified>completed or step>=previous+489:
            rebuild('--progress')
            full,completed,previous=published()
        if full and completed==3:
            log('全部补实验已验证，跟踪结束')
            return
        if not full and 'FINISHED' in read(WALKER_EXTRA/'batch.log') and not ready:
            log('Walker 未全部成功，请核对 batch.log。继续收集 CNN 结果。')
            if completed==3:
                raise RuntimeError('Walker 未完成')
        last=read(SEA_EXTRA/'batch.log').splitlines()[-1]
        if 'FINISHED' in last and 'failed=[]' not in last and full:
            raise RuntimeError(f'Seaquest 需要检查断点，{last}')
        time.sleep(60)


def watch_observations():
    log('开始跟踪 Walker ObsRMS seed 3、4，等待两个模型的固定复评')
    while True:
        batch_log=read(WALKER_OBS/'batch.log')
        if 'FINISHED' in batch_log:
            if 'FINISHED completed=2/2 failed=[]' not in batch_log:
                raise RuntimeError('Walker ObsRMS 批次未全部成功，请核对 batch.log')
            break
        time.sleep(60)
    rebuild('--refresh')
    seeds=sorted(r['seed'] for r in obj(DATA/'runs.json')['runs']
                 if r['env']=='walker' and r['algo']=='ObsRMS' and r['done'])
    if seeds!=list(range(5)):
        raise RuntimeError(f'Walker ObsRMS 入表种子不全，实际为 {seeds}')
    log('Walker ObsRMS 已纳入五种子配对结果')


def watch_multiroom():
    log('等待 MultiRoom N6 的 7 个单环境方案全部完成 seed 3、4')
    while True:
        batch_log=read(GRID_EXTRA/'batch.log')
        if 'FAILED ' in batch_log:
            raise RuntimeError('有训练未成功，暂不发布不完整的五种子结果，请查看 batch.log')
        if 'FINISHED completed=14/14 failed=[]' in batch_log:
            break
        time.sleep(30)
    rebuild('--refresh')
    rows=[r for r in obj(DATA/'runs.json')['runs'] if r['env']=='grid' and r['done']]
    methods={r['algo'] for r in rows}
    assert len(methods)==8 and all(sorted(r['seed'] for r in rows if r['algo']==a)==list(range(5)) for a in methods)
    log('MultiRoom N6 已验证 8 个方案 × 5 个种子，含原 VecEnv 批次')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    task=parser.add_mutually_exclusive_group()
    task.add_argument('--walker-obs',action='store_true',help='只跟踪 Walker ObsRMS 的两个追加种子')
    task.add_argument('--multiroom',action='store_true',help='MultiRoom N6 补跑完成并复评后再刷新')
    args=parser.parse_args()
    if args.walker_obs:
        LOG=WALKER_OBS/'report_refresh.log'
    if args.multiroom:
        LOG=GRID_EXTRA/'report_refresh.log'
    try:
        if args.multiroom:
            watch_multiroom()
        elif args.walker_obs:
            watch_observations()
        else:
            main()
    except Exception:
        log(traceback.format_exc())
        raise
