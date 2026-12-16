"""读取冻结数据或用 --refresh 从三个实验目录抽取，然后重建报告。不会启动训练。"""
from pathlib import Path
import argparse
import base64
import json
import re
import sys

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0,str(SRC))
from collect import DATA, RECENT, NAMES, SHORT, DISPLAY, HIST, ORDER, read, records, obj, collect
from collect import HISTORY_LABELS, SEA_LABELS
from plots import render
from extensions import snapshot, extension_fields, gpu_costs, END
from protocols import public_protocols
from catalog import tasks, directory, plot_directory
from resources import resources, plot_resources
from coverage_plan import coverage_plan
from contrasts import contrasts
from task_math import task_math, task_math_notes
from comparison import compare, report_comparisons, comparison_plot, comparison_table, seed_review, transfer_rows, transfer_plot, transfer_summary, shift_replay
from tables import sections, table, load
from vecenv import vecenv_section
from markdown import markdown
from bs4 import BeautifulSoup


def refresh_kl():
    rows=[]
    for s in range(3):
        run,=(RECENT/'ALE/Seaquest-v5'/f'seed_{s}'/'CNN84').glob('*/config.json')
        check=run.with_name('prefix_check.json')
        row=obj(check) if check.is_file() else {}
        first=row.get('first_event')
        rows.append([s,[1064,1725,1217][s],first['iteration'] if first else '—',
            f"{first['direct']:.7f}" if first else '—',
            '原记录一致，确认下溢' if row.get('reproduced') else ('需检查' if row else '尚未核实')])
    return rows


def reference(name):
    rows=records(DATA/(name+'.csv'))
    keys=list(rows[0])[:-1]
    return table(keys,[[f"[{r[keys[0]]}]({r['来源']})",*[r[k] for k in keys[1:]]] for r in rows])


def frequency():
    sample=[r for r in records(DATA/'recipes.csv') if r['实现与场景'] not in ('FreeRL P4','SB3 2.8.0 DistShift1')]
    rows=[]
    for key,settings,why in [
        ('γ',['0.99'],'Walker 与 Lunar 的 Zoo 配方更重视远期奖励。先看有效延迟，再决定是否增大'),
        ('λ',['0.95'],'GAE 的起点接近，需与 γ 和轨迹长度一起看'),
        ('clip',['0.2','0.1'],'连续控制常见 0.2，Atari 的几套配方用 0.1'),
        ('熵',['0','0.01'],'两种起点都常见。离散动作数量、高斯动作维度和探索需求会改变熵的作用')]:
        fractions=[f"{value}（{sum(r[key]==value for r in sample)}/{len(sample)}）" for value in settings]
        rows.append([key,'、'.join(fractions),why])
    return table(['参数','取值与出现次数','对选型的启发'],rows)


def guide():
    rows=records(DATA/'trick_guide.csv')
    fields=list(rows[0])[:-2]
    return table(fields+['来源'],[[*[r[k] for k in fields],f"[{r['出处']}]({r['来源']})"] for r in rows])


def web_document(body,snap,fields):
    soup=BeautifulSoup(markdown(body,extensions=['tables','fenced_code','md_in_html','sane_lists']),'html.parser')
    for child in list(soup.contents):
        if getattr(child,'name',None) and (child.get('id')=='sec01' or child.find('a',id='sec01')):
            break
        child.extract()
    for i,tag in enumerate(soup.find_all('h2'),1):
        tag['id']=f'chapter{i}'
    for anchor in soup.find_all('a',href=True):
        link=anchor['href']
        if not link.startswith('#'):
            anchor['target']='_blank'
            anchor['rel']='noopener'
    for t in soup.find_all('table'):
        if len(t.select('thead th'))>=7 or t.find_parent('details'):
            t['class']='wide'
        if t.select('thead th') and t.select('thead th')[-1].text=='判断':
            t['id']='choices'
        keys=[h.text for h in t.select('thead th')]
        ids={'任务与出处':'math-list','任务与检查项':'switch-list','实现与依据':'params-list',
             'P4 输入与动作':'impl-list','环境':'task-list','能力矩阵':'ability-list','等级':'grade-list','实现与场景':'recipe-list',
             '组':'walker-list','公开实现或复跑':'compare-list','截止更新':'observed','成绩与来源':'protocol-list'}
        for header,table_id in ids.items():
            if header in keys and (header!='环境' or '任务族' in keys):
                t['id']=table_id
        t.wrap(soup.new_tag('div',attrs={'class':'scroll','tabindex':'0'}))
    for img in soup.find_all('img'):
        path=ROOT/img['src']
        img['src']='data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode('ascii')
        img['loading']='lazy'
        img['tabindex']='0'
        img['role']='button'
        img['title']='放大查看'
    # 交互实验台紧跟评估方法。保留 Markdown 的章锚点，便于两种格式共用链接。
    chapters=[]
    for block in soup.contents:
        if not getattr(block,'name',None):
            continue
        anchor=block if block.name=='a' else block.find('a')
        if anchor and re.fullmatch('sec[0-9]{2}',anchor.get('id','')):
            chapters.append([])
        chapters[-1].append(str(block))
    assert len(chapters)==10
    def articles(sequence):
        return '\n'.join('<article>'+''.join(section)+'</article>' for section in sequence)

    # 每个种子的完整更新序列都嵌入单文件。外部网络仅用于点击参考链接。
    payload=dict(runs=snap['runs'],names=NAMES,short=SHORT,display=DISPLAY,order=ORDER,history=HIST,walker=HISTORY_LABELS,comparison=[
        {key:value for key,value in row.items() if key not in ('refvalues','values','library_values')}
        for row in compare(snap['runs'],interactive=True)],
        sea_labels=SEA_LABELS,sea_extension=obj(DATA/'extensions.json')['sea'],sea_target=END)
    html=read(SRC/'layout.html')
    for key,val in {'STYLE':read(SRC/'style.css'),'INTRO':articles(chapters[:5]),'RESULTS':articles(chapters[5:]),'SCRIPT':read(SRC/'explore.js'),
                    'JSON':json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c'),
                    'COUNT':fields['count'],'DATE':snap['at'],'CONFIGS':fields['configs'],'HOURS':fields['hours']}.items():
        html=html.replace('@@'+key+'@@',val)
    assert '@@' not in html and len(soup.find_all('h2'))==10
    return html


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--refresh',action='store_true',help='用当前训练日志刷新所有数据')
    p.add_argument('--progress',action='store_true',help='只刷新续训曲线和补跑进度，Walker 复评入主表用 --refresh')
    p.add_argument('--text-only',action='store_true',help='仅重排现有快照的文字与页面')
    args=p.parse_args()
    if args.refresh:
        collect()
    if args.refresh or not (DATA/'checks.json').exists():
        (DATA/'checks.json').write_text(json.dumps(refresh_kl(),ensure_ascii=False,indent=2),encoding='utf8')
    snap,scores=load()
    if args.refresh:
        from verify_multiroom import verify_runs
        # 训练种子增加时，重新核对训练 / 在线评估 / 固定复评地图的重合情况。
        verified={int(r['seed']):int(r['train_resets_checked']) for r in records(DATA/'multiroom_resets.csv')}
        expected={}
        for r in snap['runs']:
            if r['env']=='grid' and r['algo']!='VecEnv':
                expected[r['seed']]=max(expected.get(r['seed'],0),r['train_n']+1)
        if verified!=expected:
            verify_runs(snap['runs'])
    if args.refresh or args.progress or not (DATA/'extensions.json').exists():
        snapshot(snap['runs'])
    snap['checks']=obj(DATA/'checks.json')
    catalog=tasks()
    timings=resources(catalog,snap['runs'])
    matches=report_comparisons(snap['runs'],obj(DATA/'extensions.json')['sea'])
    if not args.text_only or args.refresh:
        render(snap,scores)
        plot_directory(catalog)
        plot_resources(timings)
        transfer_plot(snap['runs'])
    if not args.text_only or args.refresh or args.progress:
        comparison_plot(matches)
    fields=sections(snap,scores)
    core={row['task']:row['minutes'] for row in timings
          if row['task'] in (NAMES['grid'],NAMES['human'],NAMES['sea'])}
    fields['core_minutes']=f"{sum(core.values()):.1f}"
    fields['sea_share']=f"{core[NAMES['sea']]/sum(core.values()):.0%}"
    fields['vecenv'] = vecenv_section(snap['runs'], not args.text_only or args.refresh)
    fields.update(extension_fields(snap['runs'],scores,not args.text_only or args.refresh or args.progress))
    fields['protocols']=public_protocols(snap['runs'])
    fields['gpu_costs']=gpu_costs(snap['runs'])
    fields.update(frequency=frequency(),coverage_plan=coverage_plan(catalog),
                  contrasts=contrasts(snap['runs']),task_math=task_math(catalog),math_notes=task_math_notes(catalog))
    fields.update(**directory(catalog,timings),compared=comparison_table(matches),
                  review=seed_review(snap['runs'],matches),
                  transfer=transfer_rows(snap['runs']),shift_finding=transfer_summary(snap['runs']),
                  replay=shift_replay(snap['runs']),guide=guide())
    trained=sum(r['env']=='shift' and r['done'] for r in snap['runs'])
    fields['shift_note']=f'DistShift 记录 {trained} / 50，含已有的 3 个 P4 和独立 SB3 复跑。'
    if trained<50:
        fields['shift_note']+='尚未完成的模型和缺少配对对照的记录暂不纳入统计。'
        fields['status']+=' '+fields['shift_note']
    fields.update(recipes=reference('recipes'))
    complete=all(r['done'] for r in snap['runs'] if r['env']=='sea')
    fields['sea_note']='**在每种子 5,001,216 步的固定 30 回合复评中，P4 + CNN 在配对种子 0、1、2 上均高于 P4 · MLP84。** 平均值从 487.56 提到 912.67。逐种子增量为 +116.00、+913.33、+246.00，配对增量均值为 425.11，样本标准差为 427.78。seed 1 贡献了约 72% 的总增量。这 3 个配对种子中，CNN 与 MLP84 每种子平均训练用时分别为 513.1 分钟和 533.0 分钟，训练并发和诊断开销不同，用时仅供参考。' if complete else '这是中途对照，不能替代第 2,442 次权重的固定复评。'
    cnn_seeds={r['seed'] for r in snap['runs'] if r['env']=='sea' and r['algo']=='CNN84' and r['done']}
    fields['sea_next']=('| 先核验 | Seaquest 更换编码器的收益是否跨种子稳定 | '+
        ('补单环境 P4 · MLP84 的 seed 3、4，各跑 5,001,216 步，与已完成的 CNN 同种子配对' if {3,4}<=cnn_seeds else
         '补齐单环境 P4 · MLP84 和 P4 + CNN 的同种子对照，各跑 5,001,216 步')+
        ' | 共同步数与最终固定 30 的配对差、最差种子、分钟 |')
    def fill(name):
        rendered=re.sub(r'\{\{([a-z_]+)\}\}',lambda m:str(fields[m[1]]),read(SRC/name))
        assert '{{' not in rendered
        return rendered
    body=fill('chapters.md')
    notes=fill('reproduction.md')
    html=web_document(body,snap,fields)
    for name,data in [('README.md',body),('docs/REPRODUCE.md',notes),('index.html',html)]:
        dest=ROOT/name
        temp=dest.with_suffix('.building')
        temp.write_text(data,encoding='utf8')
        temp.replace(dest)
    print('报告数据时间',snap['at'],'已完成',fields['count'],'配置',fields['configs'])


if __name__=='__main__':
    main()
