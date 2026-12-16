"""不导入制表或绘图代码，独立验证快照、三项读数、配对结果与静态页面。"""
import csv
import json
import math
import struct
from pathlib import Path
from statistics import mean, median, stdev, variance
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]


def records(name):
    with (ROOT/'data'/f'{name}.csv').open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def same(x,y):
    assert math.isclose(float(x),float(y),rel_tol=1e-9,abs_tol=1e-9),(x,y)


def key(r):
    return r['env'],r['algo'],int(r['seed'])


def check_extensions(runs):
    snapshot=json.loads((ROOT/'data/extensions.json').read_text(encoding='utf8'))
    progress=records('seaquest_budget')
    seeds=sorted(s for e,a,s in runs if e=='sea' and a=='CNN84')
    assert seeds in ([0,1,2], [0,1,2,3,4])
    assert [int(r['seed']) for r in progress]==seeds
    assert [r['seed'] for r in snapshot['sea']]==seeds
    assert [r['seed'] for r in snapshot['walker']]==[3,4]
    for raw,row in zip(snapshot['sea'],progress):
        prefix=runs['sea','CNN84',raw['seed']]
        y=prefix['y']+raw['suffix']
        assert 2442<=len(y)<=4883 and len(y)==int(row['updates']) and int(row['steps'])==len(y)*2048
        assert all(map(math.isfinite,y)) and int(row['prefix'])==len(prefix['y'])==2442
        assert str(raw['done'])==row['verified']
        same(mean(prefix['fixed']),row['base_fixed'])
        same(prefix['minutes']+float(row['added_minutes']),row['minutes'])
        if raw['done']:
            assert len(y)==4883 and len(raw['fixed'])==30
            same(y[-1],row['last'])
            same(mean(y[-50:]),row['tail'])
            same(mean(raw['fixed']),row['score'])
            same(mean(raw['fixed'])-mean(prefix['fixed']),row['change'])
        else:
            assert not raw['fixed'] and all(not row[k] for k in ('last','tail','score','change'))
    stats=records('seaquest_budget_stats')
    if all(r['done'] for r in snapshot['sea']):
        assert {r['metric'] for r in stats}=={'minutes','base_fixed','last','tail','score','change'}
        for metric in stats:
            values=[float(row[metric['metric']]) for row in progress]
            for f,key_name in [(mean,'mean'),(stdev,'sd'),(variance,'variance')]:
                same(f(values),metric[key_name])
    else:
        assert stats[0]['metric']=='pending'


def check_thresholds(runs, doc):
    # 用原始窗口逐个取均值，独立于制图时的累积和。
    levels={'lunar':200,'walker':250,'history':250,'human':5000,'sea':500}
    groups={}
    for (env,algo,seed),r in runs.items():
        if env in levels:
            groups.setdefault((env,algo),{})[seed]=r
    rows=records('thresholds')
    assert len(rows)==len({(row['env'],row['algo']) for row in rows})
    assert len(doc.find_all('th',string='半数达标'))==len(levels)
    for row in rows:
        env,algo=row['env'],row['algo']
        group=groups.pop((env,algo))
        assert int(row['threshold'])==levels[env] and all(r['done'] for r in group.values())
        hits=[]
        for seed,r in group.items():
            y=r['y']
            first=next((t for t in range(50,len(y)+1) if math.fsum(y[t-50:t]) >= levels[env]*50),None)
            assert row[f'seed_{seed}']==(str(first) if first else ''), (env,algo,seed)
            if first:
                hits.append(first)
        assert (int(row['n']),int(row['n_hit']))==(len(group),len(hits))
        # 直接计算到各候选时刻曾经达标的比例。
        half=next((t for t in sorted(hits) if 2*sum(v<=t for v in hits)>=len(group)),None)
        assert row['half_update']==(str(half) if half else '')
        if hits:
            same(row['median_hit'],median(hits))
        else:
            assert row['median_hit']==''
    assert all(any(not r['done'] for r in group.values()) for group in groups.values())


def check_room_resets(runs, doc):
    rows=records('multiroom_resets')
    seeds={s for e,a,s in runs if (e,a)==('grid','P4')}
    assert seeds in ({0,1,2},{0,1,2,3,4})
    assert len(rows)==len(seeds) and {int(row['seed']) for row in rows}==seeds
    for row in rows:
        matching=[r for (env,_,s),r in runs.items() if env=='grid' and r['algo']!='VecEnv' and s==int(row['seed'])]
        assert len(matching)==int(row['configurations'])==7
        assert int(row['train_resets_checked'])==max(r['train_n'] for r in matching)+1
        assert {len(r['y']) for r in matching}=={int(row['online_updates'])}=={int(row['online_seen'])}
        assert int(row['fixed_layouts'])==30 and int(row['fixed_overlaps'])==0
    total=sum(int(row['train_resets_checked']) for row in rows)
    assert f'{total:,}' in doc.get_text()
    assert '在线成功 · 已见地图' in doc.find(id='room-eval').find_next('table').get_text()


def check_humanoid(runs, doc):
    # 直接从两个时点的 30 次回报计算，检查正文是否把自适应的对照写反。
    section=doc.find(id='human-budget')
    comparison=section.find_next('table').find_next('table')
    paragraph=comparison.find_next('p').get_text()
    for count in (3,5):
        for end in (488,2442):
            values=[mean(runs['human','ObsRMS',s]['y'][end-50:end]) for s in range(count)]
            assert f'{mean(values):,.2f}' in paragraph
    for key in ('fixed_488','fixed'):
        values=[mean(runs['human','ObsRMS',s][key]) for s in range(5)]
        assert f'{mean(values):,.2f}' in paragraph
    for row,ref in zip(comparison.select('tbody tr'),('ObsRMS','ObsRMS_LR4e-5'),strict=True):
        for cell,metric in zip(row.select('td')[1:],('fixed_488','fixed'),strict=True):
            deltas=[mean(runs['human','ObsRMS_AdaptiveKL',s][metric])-mean(runs['human',ref,s][metric]) for s in range(5)]
            expected=f'{mean(deltas):+,.2f} / {median(deltas):+,.2f} / {sum(v>0 for v in deltas)}/5'
            assert cell.text.strip().replace('−','-')==expected
    assert {s for (env,a,s),r in runs.items() if env=='human' and a=='LinearLR' and r.get('fixed_488')}=={3,4}


def check_vecenv(runs, expected, doc):
    """用未平滑的每种子读数独立复算配对用时、回报和方差。"""
    tasks = {'lunar', 'walker', 'human', 'grid', 'sea', 'shift'}
    keys = {k for k in runs if k[1] == 'VecEnv'}
    assert keys == {(e, 'VecEnv', i) for e in tasks for i in range(5)}
    configs = [r for r in records('hyperparameters') if r['algo'] == 'VecEnv']
    assert len(configs) == 30 and all(int(r['num_envs'])==8 and int(r['horizon'])==2048 for r in configs)
    pairs = records('vecenv_pairs')
    assert len(pairs) == 24
    assert {(r['env'],r['metric']) for r in pairs} == {
        (e,m) for e in tasks for m in ('last','tail','minutes','score')}
    for r in pairs:
        env, metric = r['env'], r['metric']
        n = 3 if env=='walker' and metric!='score' else sum((e,a)==(env,'P4') for e,a,_ in runs)
        assert int(r['n'])==n and r['paired_seeds']==','.join(map(str,range(n)))
        base = [expected[env,'P4',i][metric] for i in range(n)]
        vec = [expected[env,'VecEnv',i][metric] for i in range(n)]
        diff = [v-b for v,b in zip(vec,base)]
        assert int(r['wins'])==sum(d>0 for d in diff)
        for key, values in (('P4',base), ('VecEnv',vec), ('delta',diff)):
            same(mean(values), r[key+'_mean'])
            same(stdev(values), r[key+'_sd'])
            same(variance(values), r[key+'_variance'])
            for i in range(5):
                field = r[f'{key}_seed_{i}']
                if i<n:
                    same(values[i], field)
                else:
                    assert field==''
    section = doc.find(id='vecenv-results')
    assert len(section.find_next('table').select('tbody tr'))==6
    assert 'VecEnv' in doc.find(id='params-list').get_text()


def main():
    doc=BeautifulSoup((ROOT/'index.html').read_text(encoding='utf8'),'html.parser')
    raw=json.loads((ROOT/'data/runs.json').read_text(encoding='utf8'))
    page=json.loads(doc.find(id='dataset').string)
    online=page['runs']
    assert page['sea_extension']==json.loads((ROOT/'data/extensions.json').read_text(encoding='utf8'))['sea']
    assert page['sea_target']==4883
    for cfg in records('hyperparameters'):
        assert cfg['eval_interval']=='1'
        if cfg['algo']!='SB3': assert cfg['episode_eval_interval']=='5'
    runs={key(r):r for r in raw['runs']}
    models={key(r):r for r in online}
    exported={key(r):r for r in records('experiments')}
    assert len(runs)==len(raw['runs'])==len(exported)==len(models)==len(online)
    assert runs.keys()==models.keys()==exported.keys()=={key(r) for r in records('hyperparameters')}
    unique={r['path'] for r in runs.values()}
    assert len(unique)==len(runs)-2
    for seed in range(5):
        current=runs['walker','P4',seed]
        old=runs['history','P4',seed]
        assert current['fixed']==old['fixed']
        assert (current['path']==old['path'])==(seed>=3)
        assert bool(current.get('reused'))==(seed>=3)
        if seed>=3: assert current['y']==old['y']
    # 用每次固定复评的原始回报检查正文，避免新增种子后仍展示旧的配对值。
    obs_seeds=sorted(s for e,a,s in runs if (e,a)==('walker','ObsRMS'))
    assert obs_seeds in ([0,1,2], [0,1,2,3,4])
    delta=[mean(runs['walker','ObsRMS',s]['fixed'])-mean(runs['walker','P4',s]['fixed']) for s in obs_seeds]
    row=doc.find(id='obs-walker').find_previous('table').select('tbody tr')[-1]
    assert [cell.text.strip() for cell in row.select('td')[:3]]==[
        'BipedalWalker-v3', f'{mean(delta):+.2f}', f'{sum(x>0 for x in delta)}/{len(delta)}']
    assert sum(bool(r.get('reused')) for r in runs.values())==2
    assert not any(h.text=='评分' for h in doc.select('#task-list th'))
    assert len(records('score_protocols'))==len(doc.select('#protocol-list tbody tr'))==len(records('benchmarks'))
    assert all(r['parameter_source'] and r['score_source'] and r['hardware'] and r['minutes']
               for r in records('score_protocols'))
    for row in records('costs'):
        data=[r for k,r in runs.items() if k[:2]==(row['env'],row['algo'])]
        assert len(data)==int(row['n'])
        values=[r['minutes'] for r in data]
        same(mean(values),row['minutes'])
        same(stdev(values),row['sd'])
        same(mean(values)*5/60,row['five_seed_hours'])
        same(mean(values)*1e6/(data[0]['steps']*2048),row['minutes_per_million'])
    check_extensions(runs)
    check_thresholds(runs,doc)
    check_room_resets(runs,doc)
    check_humanoid(runs,doc)
    expected={}
    for k,r in runs.items():
        w=models[k]
        y=r['y']
        assert w['y']==y and len(y)==int(exported[k]['n_updates']) and all(map(math.isfinite,y))
        assert len(y)<=r['steps'] and len(y)*2048==int(exported[k]['env_steps'])
        if not r['done']:
            assert not r['fixed'] and all(exported[k][s]=='' for s in ['last','tail','score','auc','minutes'])
            continue
        assert len(y)==r['steps'] and len(r['fixed'])==30
        result=dict(last=y[-1],tail=mean(y[-50:]),score=mean(r['fixed']),auc=mean(y),minutes=r['minutes'])
        unpaired = (r['env'],'P4',r['seed']) not in runs
        if unpaired:
            assert r['seed'] in (3,4) and (r['env'],r['algo']) in {
                ('grid','VecEnv'),('sea','VecEnv'),('sea','CNN84')}
            for field in ('delta','p4_delta'):
                assert w[field] is None and exported[k][field]==''
        if not unpaired and r['ref']!=r['algo']:
            ref=runs[(r['env'],r['ref'],r['seed'])]
            assert ref['steps']==r['steps'] and ref['done']
            result['delta']=result['score']-mean(ref['fixed'])
        if not unpaired and r['algo']!='P4':
            base=runs[(r['env'],'P4',r['seed'])]
            assert len(base['y'])==len(y) and base['done']
            result['p4_delta']=mean(r['fixed'])-mean(base['fixed'])
        else:
            assert w['p4_delta'] is None and exported[k]['p4_delta']==''
        if r['early'] is not None:
            assert len(r['fixed_488'])==30
            result['early']=mean(r['fixed_488'])
        if 'transfer' in r:
            assert len(r['transfer'])==30
            result['transfer_score']=mean(r['transfer'])
        for field,value in result.items():
            same(value,w[field])
            same(value,exported[k][field])
        expected[k]=result

    check_vecenv(runs, expected, doc)
    by_group={}
    for k,metrics in expected.items():
        for m,value in metrics.items():
            by_group.setdefault((k[0],k[1],m),{})[k[2]]=value
    review_data=by_group.copy()
    for row in records('summary'):
        env,a,m=row['env'],row['algo'],row['metric']
        if m in ('delta','p4_delta'):
            assert row['ref']==('P4' if m=='p4_delta' else runs[env,a,0]['ref'])
        v=by_group.pop((env,a,m))
        assert int(row['n'])==len(v)
        for seed,value in v.items():
            same(row[f'seed_{seed}'],value)
        same(row['mean'],mean(v.values()))
        if len(v)>1:
            same(row['sd'],stdev(v.values()))
            same(row['variance'],variance(v.values()))
        else:
            assert not row['sd'] and not row['variance']
    # 同一组有部分种子在训时，不发布该组最终均值。
    for env,a,m in by_group:
        assert any(not r['done'] for k,r in runs.items() if k[:2]==(env,a))

    seen=set()
    for row in records('fixed_returns'):
        k=key(row)
        s=int(row['eval_seed'])-91000
        token=k,row['protocol'],s
        assert 0<=s<30 and token not in seen
        same(row['score'],runs[k][row['protocol']][s])
        seen.add(token)
    assert len(seen)==sum(len(r['fixed'])+len(r.get('fixed_488',[]))+len(r.get('transfer',[])) for r in runs.values())
    assert len(doc.select('article h2'))==10
    assert len(doc.select('article .seed-detail table'))==3*len({k[0] for k in runs})
    assert len(doc.select('article'))==10
    assert len(doc.select('#math-list tbody tr'))==40
    assert len(doc.select('#params-list tbody tr'))==10
    assert len(doc.select('#impl-list tbody tr'))==6
    assert len(doc.select('#switch-list tbody tr'))==10
    catalogue=records('candidates')
    timing=records('resource_evidence')
    public={r['任务']:r for r in records('public_hardware') if r['位置']=='主表'}
    assert len(public)==40
    for item,tr in zip(timing,doc.select('#task-list tbody tr'),strict=True):
        fields=tr.select('td')
        assert len(fields)==13
        src=public[item['task']]
        device,budget,own=fields[9:12]
        assert not any(hw in device.text for hw in ('275HX','5070'))
        if src['来源1']:
            assert item['device']==src['设备简写'] and item['device'] in device.text
            assert [a['href'] for a in device.select('a')]==[src[k] for k in ('来源1','来源2','来源3') if src[k]]
            assert src['用时'] in budget.text
            if src['单次步数']:
                assert f"{int(src['单次步数']):,} 步" in budget.text
        else:
            assert device.text=='未核实' and budget.text=='—'
        if item['kind']=='实测':
            assert f"{float(item['minutes']):.2f} 分" in own.text
    sea=public['ALE/Seaquest-v5']
    logs=records('seaquest_cleanrl_runs')
    assert [x['seed'] for x in logs]==['1','2','3']
    for x in logs:
        batch=int(x['num_envs'])*int(x['num_steps'])
        assert int(x['total_timesteps'])//batch==int(x['updates'])
        assert int(x['updates'])*batch==int(x['global_step'])==int(sea['单次步数'])
        assert x['run_url']==sea['来源'+x['seed']]
        assert x['host_gpu']+' × '+x['host_gpu_count'] in sea['设备简写']
    assert sum(int(x['gpu_samples_per_device']) for x in logs)==239
    assert sum(int(x['gpu0_nonzero_samples']) for x in logs)==231
    assert all(float(x['gpu1_max_pct'])==0 for x in logs)
    minutes,secs=divmod(round(mean(int(x['runtime_seconds']) for x in logs)),60)
    assert sea['用时']==f'平均 {minutes} 分 {secs:02d} 秒'
    assert doc.find(id='sea-throughput') and doc.find(id='public-hardware')
    samples=records('seaquest_gpu_timing')
    assert len(samples)==60 and doc.find(id='speed-samples')
    assert len({(r['mode'],r['seed'],r['update']) for r in samples})==len(samples)
    for mode,count in [('single_start',24),('single_late',12),('parallel',24)]:
        assert sum(r['mode']==mode for r in samples)==count
    definitions={r['环境']:r for r in records('task_math')}
    assert len(timing)==len(catalogue)==len(definitions)==40
    for item,candidate,tr in zip(timing,catalogue,doc.select('#math-list tbody tr'),strict=True):
        name=candidate['环境']
        assert item['task']==name==tr.find('a').text
        formula=BeautifulSoup(definitions[name]['奖励 rₜ'],'html.parser')
        assert formula.text and formula.contents==tr.select('td')[3].contents
        if item['kind']=='实测':
            assert float(item['minutes'])>0 and int(item['steps'])>0 and int(item['n'])>=3
        elif item['kind']=='情景估计':
            assert 0<float(item['low'])<=float(item['high']) and not item['minutes']
        else:
            assert item['kind']=='未计时' and not any(item[k] for k in ['minutes','low','high'])
    assert len({tag['id'] for tag in doc.select('[id]')})==len(doc.select('[id]'))
    assert all('Walker 主表为什么' not in a.get_text() for a in doc.select('article'))
    assert len(doc.select('article img'))==22
    import base64
    for number,name in [('01','effects_vs_p4'),('02','effects')]:
        img=doc.select_one(f'article img[alt^="图 {number}"]')
        assert img and base64.b64decode(img['src'].split(',',1)[1])==(ROOT/'figures'/f'{name}.png').read_bytes()
    assert {opt['value'] for opt in doc.select('#metric option')} >= {'delta','p4_delta'}
    for item in doc.select('article img'):
        assert item['src'].startswith('data:image/png;base64,')
    assert not doc.select('script[src],link[rel="stylesheet"]')
    for link in doc.select('a[href^="#"]'):
        assert doc.find(id=link['href'][1:])
    for link in doc.select('a[href]'):
        url=urlsplit(link['href'])
        if not url.scheme and url.path and not url.path.startswith('logs/'):
            assert (ROOT/unquote(url.path)).exists(),url.path
    assert len(doc.select('#task-list tbody tr'))==len(doc.select('#ability-list tbody tr'))==40
    assert len(doc.select('#grade-list tbody tr'))==len(records('trick_guide'))
    assert len(doc.select('#recipe-list tbody tr'))==len(records('recipes'))
    comparisons=records('comparison')
    continuation=page['sea_extension']
    sea_rows=[(r['metric'],int(r['seeds'])) for r in comparisons if r['env']=='sea']
    expected_sea=[('score',3)]
    if len(continuation)==5:
        expected_sea.append(('score',5))
        if all(r['done'] for r in continuation):
            expected_sea.append(('extended',5))
    assert sea_rows==expected_sea
    grid_count=sum((e,a)==('grid','P4') for e,a,_ in runs)
    assert [int(r['seeds']) for r in comparisons if r['env']=='grid']==([3,5] if grid_count==5 else [3])
    for r,tr in zip(comparisons,doc.select('#compare-list tbody tr'),strict=True):
        e,n,k=r['env'],int(r['seeds']),r['metric']
        ids=range(n)
        cells=[cell.get_text(' ',strip=True) for cell in tr.select('td')]
        assert len(cells)==8 and r['public_difference']==cells[5].split()[0]
        assert r['difference']==cells[6].split()[0]
        digits={'grid':5,'shift':4}.get(e,2)
        def check_gap(left,right,delta,counts):
            gaps=[x-y for x,y in zip(left,right,strict=True)]
            assert delta==f'{mean(gaps):+.{digits}f}'
            assert counts==' / '.join(str(sum(test(v) for v in gaps)) for test in
                                        (lambda v:v>0,lambda v:v==0,lambda v:v<0))
        use_p4=r['row_type']=='paired' and not r['selected_algos']
        compared=[float(r[f"{'p4' if use_p4 else 'trick'}_seed_{i}"]) for i in ids]
        if e=='shift':
            check_gap(compared,[expected[e,'SB3',i][k] for i in ids],
                      r['public_difference'],r['public_win_tie_loss'])
            assert r['public_win_tie_loss'] in cells[5]
        else:
            published=float(r['public_score'].split()[0].replace(',',''))
            assert r['public_difference']==f'{mean(compared)-published:+.{digits}f}'
            assert r['public_win_tie_loss']=='—'
        if r['row_type']=='cnn_only':
            assert (e,n,r['public_comparison_algo'])==('sea',5,'CNN84')
            assert not r['selected_algos'] and all(not r[f'p4_seed_{i}'] for i in ids)
            assert r['p4']==r['difference']==r['win_tie_loss']==cells[3]==cells[6]=='—'
            assert int(r['steps'])=={'score':5001216,'extended':10000384}[k]
            values=[mean(x['fixed']) for x in continuation] if k=='extended' else [
                expected[e,'CNN84',i]['score'] for i in ids]
            for x,y in zip(values,compared,strict=True):
                same(x,y)
            assert r['score']==f'{mean(values):,.2f} ± {stdev(values):,.2f}' and r['score'] in cells[4]
            continue
        assert r['row_type']=='paired'
        field=k
        rank='score' if k=='transfer_score' else k
        baseline=[expected[(e,'P4',i)][field] for i in ids]
        for i,y in enumerate(baseline):
            same(r[f'p4_seed_{i}'],y)
        if e=='shift' and r['public_score']!='待完成':
            for i in ids:
                same(r[f'library_seed_{i}'],expected[(e,'SB3',i)][field])
        pool={}
        for a in {a for env,a,_ in expected if env==e and a not in ('P4','SB3','MLP42')}:
            vals=[expected.get((e,a,i),{}).get(rank) for i in ids]
            if None not in vals:
                pool[a]=vals
        assert len(pool)==int(r['arms'])
        if pool:
            highest=max(map(mean,pool.values()))
            p4=mean(expected[(e,'P4',i)][rank] for i in ids)
            selected={a for a,v in pool.items() if abs(mean(v)-highest)<=1e-10 and mean(v)>p4+1e-10}
            assert set(filter(None,r['selected_algos'].split('|')))==selected
            if not selected:
                assert (r['best'],r['score'],r['difference'],r['win_tie_loss'])==('无','—','—','—')
                assert not any(r.get(f'trick_seed_{i}') for i in ids)
        if pool and r['difference']!='—':
            top=[float(r[f'trick_seed_{i}']) for i in ids]
            for a in selected:
                for i in ids:
                    same(top[i],expected[(e,a,i)][field])
            check_gap(top,baseline,r['difference'],r['win_tie_loss'])
            assert r['win_tie_loss'] in cells[6]
    # 全量、前三个和单个种子都复核。切到迁移图后不得按测试结果重新选配置。
    for row in page['comparison']:
        e=row['env']
        ids=list(map(int,row['seed_ids'].split(',')))
        field='score' if row['metric']=='transfer_score' else row['metric']
        base=mean(expected[e,'P4',i][field] for i in ids)
        candidates={a:mean(v[i] for i in ids) for (task,a,metric),v in review_data.items()
                    if task==e and metric==field and a not in ('P4','MLP42','SB3') and set(ids)<=v.keys()}
        assert len(candidates)==row['arms']
        top=max(candidates.values(),default=base)
        winners={a for a,m in candidates.items() if abs(m-top)<=1e-10 and m>base+1e-10}
        assert set(filter(None,row['selected_algos'].split('|')))==winners
    for row in records('seed_review'):
        e,m,selected=row['env'],row['metric'],row['algo']
        pool={a:by_seed for (env,a,metric),by_seed in review_data.items()
              if e==env and m==metric and a not in ('SB3','MLP42','P4') and len(by_seed)==5}
        assert len(pool)==int(row['candidates'])
        first=lambda series:mean(series[i] for i in (0,1,2))
        same(first(pool[selected]),max(first(x) for x in pool.values()))
        gap=[pool[selected][i]-expected[e,'P4',i][m] for i in range(5)]
        same(mean(gap[:3]),row['selection_gap'])
        same(gap[3],row['seed_3_gap'])
        same(gap[4],row['seed_4_gap'])
        same(mean(gap[3:]),row['additional_gap'])
    for row in records('shift_pairs'):
        k='shift',row['algorithm'],int(row['seed'])
        y=runs[k]['y']
        same(expected[k]['score'],row['source'])
        same(expected[k]['transfer_score'],row['transfer'])
        assert sum(v>0 for v in y)==int(row['successful_updates'])
        assert int(row['ever_then_failed'])==int(max(y)>0 and expected[k]['score']==0)
    if doc.select('a[href="data/shift_replay.csv"]'):
        replay=records('shift_replay')
        assert len(replay)==sum(k[0]=='shift' for k in expected)
        for row in replay:
            k='shift',row['algorithm'],int(row['seed'])
            same(runs[k]['y'][-1],runs[k]['fixed'][0])
            for field in ['fixed','transfer']:
                assert len(runs[k][field])==30 and len(set(runs[k][field]))==1
                # FreeRL 的评估包装器将环境奖励存成 float32，SB3 保留 Python float。
                score=float(row[field+'_return'])
                if row['algorithm']!='SB3':
                    score=struct.unpack('f',struct.pack('f',score))[0]
                same(score,runs[k][field][0])
                assert (row[field+'_end']=='goal')==(runs[k][field][0]>0)
                assert len(row[field+'_actions'].split())==int(row[field+'_steps'])<=252
    print(f'核对通过，共 {len(unique)} 个训练目录、{len(expected)} 条结果展示（含 2 条复用）、{len(seen)} 条固定评估读数、{len(doc.select("article img"))} 张内嵌图。')


if __name__=='__main__':
    main()
