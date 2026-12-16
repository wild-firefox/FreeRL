'use strict';
const data = JSON.parse(document.getElementById('dataset').textContent);
const byId=id=>document.getElementById(id);
const select=id=>byId(id).value;
const names=data.short;
const themes=['#203c57','#148273','#cd622c','#764cb3','#2469b7','#b13769','#79852d','#338698','#ae7505','#834241','#4a8037','#bb571e','#4869ca','#904a9f','#963f69','#33704f','#b2582a','#7b6faf','#af4481','#2961a9','#007d71'];
const dot=['#008678','#c75624','#864eaf','#2165b5','#b13569'];
const recommendations={
 human:['P4','ObsRMS','ObsRMS_LR4e-5','ObsRMS_AdaptiveKL'],
 lunar:['P4','ObsRMS','ObsRMS_AdaptiveKL'],walker:['P4','ObsRMS','RewardRMS','Std05'],
 grid:['P4','Count','CountGlobal'],sea:['MLP42','P4','CNN84'],shift:['P4','LinearLR','SB3'],history:['B','P2','P3','P4']
};
const guides={
 human:'均开 ObsRMS 时，第 488 次自适应相对固定小学习率赢 5/5，相对原学习率只赢 2/5。下表可切换中途和最终复评。',
 lunar:'低维离散动作。比较 ObsRMS 相对 P4 的变化，再看叠加 KL 调节后的增量。',
 walker:'比较 Walker 优先看固定 30。P4 的 seed 3、4 沿用历史专题，在线地形与 0–2 的初始化方式不同，曲线仅供参考。',
 grid:'单环境在线曲线用训练已见地图，零分曲线会重合。固定 30 使用另选的 30 张地图。成功次数见下方地图核验。',
 sea:'P4 · MLP84 和 P4 + CNN 都用单环境，每次采 2,048 步。VecEnv 保留 MLP84，改为 8 个环境各采 256 步。',
 shift:'DistShift1 的布局、起点和朝向固定。最终策略确定性执行，末次评估和固定 30 得分相同。「DistShift2 迁移回报」显示同一模型冻结后换图的表现，第二张图只用于测试。',
 history:'Walker 历史实验单独统计。A/E/B 固定学习率，C/F/D 分段衰减。B/P2/P3/P4 比较均值和动作映射。V2/V3 比较 GAE 分段与环境数。'
};
let env='human', groups={}, active=new Set(), traces=[], bounds=null, downloadRows=[];
const label=a=>env==='history'?data.walker[a]:(env==='sea'&&data.sea_labels[a])||data.display[a]||a;
const color=a=>themes[(env==='history'?data.history:data.order).indexOf(a)%themes.length];
const mean=v=>v.reduce((x,y)=>x+y,0)/v.length;
const std=(v,m)=>v.length<2?null:Math.sqrt(v.reduce((s,x)=>s+(x-m)**2,0)/(v.length-1));
const digits=()=>['grid','shift'].includes(env)?5:2;
const fmt=(x,n=digits())=>Number.isFinite(x)?x.toLocaleString('en-US',{minimumFractionDigits:n,maximumFractionDigits:n}):'—';
const includeSeed=i=>select('seed')==='all'||(select('seed')==='first3'?i<3:i===+select('seed'));
const metricSelect=byId('metric');
const basicMetrics=Array.from(metricSelect.options,o=>[o.value,o.text]);
const budget=()=>select('cohort');
const isExtended=()=>budget()==='extended';
const seriesFor=r=>{
 if(budget()==='early'){
   const y=r.y.slice(0,488);
   return {...r,y,steps:488,score:r.early,last:y.at(-1),tail:mean(y.slice(-50)),auc:mean(y),minutes:null,
           p4_delta:null,delta:null};
 }
 if(!isExtended())return r;
 const continuation=data.sea_extension.find(x=>x.seed===r.seed);
 const y=r.y.concat(continuation.suffix);
 const done=continuation.done;
 return {...r,y,done,steps:data.sea_target,path:continuation.path,minutes:continuation.minutes,
         fixed:continuation.fixed,p4_delta:null,delta:null,
         last:y.at(-1),tail:mean(y.slice(-50)),auc:mean(y),score:done?mean(continuation.fixed):null};
};
const runs=a=>groups[a].filter(r=>includeSeed(r.seed));
function roll(y,n,w){
 let sum=0;
 return y.slice(0,n).map((v,i)=>{sum+=v;if(i>=w)sum-=y[i-w];return sum/Math.min(i+1,w)});
}
function referenceCard(r){
 const link='<a target="_blank" rel="noopener" href="'+r.url+'">'+r.library+' ↗</a>';
 return [env==='shift'?'同预算复跑':env==='sea'?'第三方公开成绩':'公开参照',link,r.public_score,r.public_budget];
}
function drawComparison(){
 if(env==='history')return;
 const seeds=runs(isExtended()?'CNN84':'P4').map(r=>r.seed);
 if(!seeds.length){
   byId('readingTitle').textContent='该种子没有配对基线';
   byId('selectionNote').textContent='seed '+select('seed');
   byId('reading').replaceChildren();
   byId('triadNote').textContent='下表可查看该种子已有的成绩。切换到种子 0–2 可比较同种子 P4。';
   return;
 }
 const scope=seeds.length===1?'seed '+seeds[0]:'seed '+seeds.join('、');
 let items,note;
 if(isExtended()){
   const subset=runs('CNN84');
   const completed=subset.filter(r=>r.done);
   const points=completed.map(r=>r.score);
   const old=seeds.map(i=>data.runs.find(x=>x.env==='sea'&&x.algo==='CNN84'&&x.seed===i).score);
   const ready=completed.length===subset.length;
   const current=Math.min(...subset.map(r=>r.y.length));
   const delta=ready?mean(points)-mean(old):null;
   const external=data.comparison.find(r=>r.env==='sea'&&r.metric==='score');
   byId('readingTitle').textContent='Seaquest · 同一批 P4 + CNN 延长训练';
   byId('selectionNote').textContent=scope+' · 每种子 '+fmt(current*2048,0)+' 步 · '+fmt(current,0)+' 次更新';
   const summary=v=>fmt(mean(v))+(v.length>1?' ± '+fmt(std(v,mean(v))):'');
   items=[referenceCard(external),
          ['FreeRL 原始预算','P4 + CNN · 500 万步',summary(old),'固定 30 回合'],
          ['FreeRL 延长预算','P4 + CNN · 千万步',ready?summary(points):'待复评',completed.length+' / '+subset.length+' 个种子已复评'],
          ['FreeRL 预算变化','同种子回报差',ready?(delta>0?'+':'')+fmt(delta):'待复评','千万步减 500 万步']];
   note='回报差只比较同一种子的两次固定 30 回合均值。第 2,443 次更新起保留权重和优化器，游戏重新开局。';
 }else{
   const r=data.comparison.find(x=>x.env===env&&x.metric===budget()&&x.seed_ids===seeds.join(','));
   const transfer=r.metric==='transfer_score';
   const best=!!r.selected_algos;
   byId('readingTitle').textContent=transfer?'冻结模型 · 迁移测试':env==='sea'?'FreeRL 配对比较 · 固定 30 回合':'FreeRL 同预算比较 · 固定 30 回合';
   byId('selectionNote').textContent=scope+' · 每种子 '+fmt(r.steps,0)+' 步 · '+r.arms+' 个候选';
   items=[
    referenceCard(r),
    ['P4 基线',env==='sea'?label('P4'):'单独 P4',r.p4,seeds.length===1?scope:'均值 ± 种子 SD'],
    [transfer?'原图入选配置':'最优 Trick 组合',best?r.best:'与 P4 比较',best?r.score:r.best,
     best?(r.difference==='—'?'并列 · 详见下表':'相对 P4　'+r.difference):'未超过 P4'],
    ['最终推荐',seeds.length===1?'仅看这个种子':'综合判断',r.recommendation,seeds.length===1?'请查多种子结果':'结合跨种子证据']];
   note=env==='sea'?'VecEnv 在 MLP84 上并行采样（8 × 256），P4 + CNN 使用单环境。上方仅比较与 P4 配对的种子。'+
     (runs('CNN84').length>seeds.length?'下方 CNN 曲线和绝对回报包含全部 '+runs('CNN84').length+' 个种子，配对差只算种子 0–2。':''):
     r.note+'。'+(transfer?'未按目标图重新选优。':'只列所选种子全部有记录且均值高于 P4 的最高配置。');
 }
 byId('reading').innerHTML=items.map(v=>'<div><small>'+v[0]+'</small><span>'+v[1]+'</span><b>'+v[2]+'</b><small>'+v[3]+'</small></div>').join('');
 byId('triadNote').textContent=note;
}
function setBudget(){
 // 更换预算也会切换曲线、读数、配对依据和 CSV。完整训练记录保留在 data.runs。
 groups={};
 for(const a of (env==='history'?data.history:data.order)){
   if(isExtended()&&a!=='CNN84')continue;
   const rows=data.runs.filter(r=>r.env===env&&r.algo===a).sort((x,y)=>x.seed-y.seed);
   if(rows.length)groups[a]=rows.map(seriesFor);
 }
 metricSelect.replaceChildren();
 for(const [key,title] of basicMetrics){
   if((isExtended()||budget()==='early')&&['delta','p4_delta'].includes(key))continue;
   if(budget()==='early'&&key==='minutes')continue;
   if(budget()==='transfer_score'&&key!=='score')continue;
   const name=key==='score'&&budget()==='early'?'第 488 次固定 30 回合':
              budget()==='transfer_score'?'DistShift2 迁移回报':title;
   metricSelect.add(new Option(name,key));
 }
 for(const option of byId('seed').options){
   option.disabled=isExtended()&&Number.isInteger(+option.value)&&!groups.CNN84.some(r=>r.seed===+option.value);
 }
 if(byId('seed').selectedOptions[0]?.disabled)byId('seed').value='all';
 if(isExtended())active.add('CNN84');
 byId('seaScope').hidden=env!=='sea';
 if(env==='sea')byId('seaScope').textContent=(isExtended()?
   '只有 FreeRL 的 P4 + CNN 延长到每种子 10,000,384 步。':
   '共同预算仅指 FreeRL 各方案的每个训练种子都采样 5,001,216 个环境步。')+
   'CleanRL 的公开成绩取自训练曲线，预算和评估方式均未与 FreeRL 对齐。';
 byId('context').textContent=isExtended()?'曲线为 500 万步训练以及同一权重续训后的在线回报。未完成的训练显示为虚线。':
   budget()==='transfer_score'?'上方曲线仍为源图 DistShift1 的在线回报。下方只显示冻结策略在 DistShift2 的复评。':guides[env];
 refresh();
}
byId('cohort').onchange=setBudget;
function switchEnv(id){
 env=id;
 byId('triad').hidden=id==='history';
 const seeds=[...new Set(data.runs.filter(r=>r.env===id).map(r=>r.seed))].sort();
 const cohort=byId('cohort');
 const options={
   human:[['score','最终 · 5,001,216 步'],['early','中途 · 999,424 步']],
   shift:[['score','DistShift1 · 原图'],['transfer_score','DistShift2 · 迁移']],
   sea:[['score','FreeRL 每种子 · 5,001,216 步'],['extended','CNN 每种子 · 10,000,384 步']]
 }[id]||[['score','最终预算']];
 cohort.replaceChildren(...options.map(([key,title])=>new Option(title,key)));
 byId('budgetSelector').hidden=options.length===1;
 byId('seed').innerHTML='<option value="all">所有种子</option>'+(seeds.length>3?'<option value="first3">配对种子 0–2</option>':'')+seeds.map(i=>'<option value="'+i+'">seed '+i+'</option>').join('');
 byId('tasks').querySelectorAll('button').forEach(b=>{b.classList.toggle('active',b.dataset.id===id);b.setAttribute('aria-pressed',String(b.dataset.id===id))});
 byId('topiclinks').innerHTML=({grid:'<a href="#room-eval">核对训练地图与评估地图的重合 ↘</a>',walker:'<a href="#walker-result">查看奖励缩放效果 ↘</a>　<a href="#obs-walker">查看观测标准化效果 ↘</a>',history:'<a href="#walker-keys">查看 Walker 的 12 个编号及参数表 ↘</a>',shift:'<a href="#shift-pairs">查看两张地图的配对成功率 ↘</a>',sea:'<a href="#sea-budget">查看 CNN 延长到 1,000 万步的进度 ↘</a>'})[id]||'<a href="#comparison">同预算对比和公开成绩 ↘</a>';
 if(id!=='history')byId('topiclinks').insertAdjacentHTML('beforeend','　<a href="#vecenv-results">查看并行采样对照 ↘</a>');
 active=new Set(recommendations[id]); setBudget();
}
for(const [id,name] of Object.entries(names)){
 const btn=document.createElement('button');btn.dataset.id=id;btn.textContent=name;btn.onclick=()=>switchEnv(id);byId('tasks').append(btn)
}
function refresh(){
 drawComparison();
 const w=+select('window'),expanded=byId('individual').checked;
 byId("plot").setAttribute("aria-label",names[env]+" · 策略更新后评估回报");
 traces=[];byId('legend').replaceChildren();
 for(const a of Object.keys(groups)){
  const v=runs(a), selected=active.has(a);
  const btn=document.createElement('button');
  if(env==='history')btn.title=label(a)+'，详见 Walker 参数表';
  btn.disabled=!v.length;btn.setAttribute('aria-pressed',String(selected&&!!v.length));
  btn.innerHTML='<i style="background:'+color(a)+'"></i>'+label(a)+' · '+(v.length?'n='+v.length:'无记录');
  btn.style.opacity=v.length?'1':'.48';
  btn.onclick=()=>{if(selected)active.delete(a);else active.add(a);refresh()};
  byId('legend').append(btn);
  if(!v.length||!selected)continue;
  const n=Math.min(...v.map(r=>r.y.length));
  const samples=v.map(r=>roll(r.y,n,w));
  const m=samples[0].map((_,t)=>mean(samples.map(s=>s[t])));
  const d=byId('band').checked&&v.length>=2?m.map((x,t)=>std(samples.map(s=>s[t]),x)):null;
  traces.push({name:label(a),color:color(a),m,d,samples:expanded?samples:[],partial:v.some(r=>!r.done),seeds:v.map(r=>r.seed)});
 }
 byId('plotTitle').textContent=names[env]+(env==='shift'?' · 原图在线回报':isExtended()?' · CNN 续训进度':' · 更新后评估回报');
 byId('plotnote').textContent=(w===1?'未平滑':'最近至多 '+w+' 次均值')+'　/　每次 2,048 步';
 draw(); scores();
}
const canvas=byId('plot');
function draw(){
 hideTip();
 const ctx=canvas.getContext('2d'),box=canvas.getBoundingClientRect(),width=box.width,height=box.height;
 if(!width)return;
 const dpi=window.devicePixelRatio||1;
 canvas.width=width*dpi;canvas.height=height*dpi;ctx.scale(dpi,dpi);
 const left=width<500?44:64,top=15,bt=height-35,rt=width-(width<500?21:36),tw=rt-left;
 ctx.fillStyle='#5b7182';ctx.textAlign='center';ctx.font='12px "Segoe UI", "Microsoft YaHei",sans-serif';
 if(!traces.length){bounds=null;ctx.fillText('从下方选择要显示的方案',width/2,height/2);return}
 let max=-Infinity,min=Infinity,end=0;
 for(const t of traces){
  end=Math.max(end,t.m.length);
  t.m.forEach((v,i)=>{const d=t.d?t.d[i]:0;min=Math.min(min,v-d);max=Math.max(max,v+d)});
  t.samples.forEach(s=>s.forEach(x=>{max=Math.max(max,x);min=Math.min(min,x)}));
 }
 if(max-min<1e-8){min-=.1;max+=.1}
 const span=max-min;min-=.055*span;max+=.055*span;
 const x=i=>left+tw*i/Math.max(1,end-1),y=v=>bt-(v-min)/(max-min)*(bt-top);
 bounds={x,end,left,rt,tw};
 ctx.lineWidth=1;
 for(let i=0;i<=5;i++){
  const v=min+(max-min)*i/5,h=y(v);
  ctx.strokeStyle='#e1e9ee';ctx.beginPath();ctx.moveTo(left,h);ctx.lineTo(rt,h);ctx.stroke();
  ctx.fillStyle='#556f7c';ctx.textAlign='right';ctx.fillText(fmt(v,span>=15?0:span>=1?1:span>.1?2:3),left-7,h+4)
 }
 const nt=Math.max(2,Math.min(7,Math.floor(tw/(select('axis')==='env'?104:70))));
 for(let i=0;i<=nt;i++){
  const idx=Math.round((end-1)*i/nt),value=(idx+1)*(select('axis')==='env'?2048:1);
  ctx.textAlign=i===nt?'right':i===0?'left':'center';ctx.fillText(fmt(value,0),x(idx),height-11);
 }
 ctx.save();ctx.beginPath();ctx.rect(left,top-4,tw+2,bt-top+9);ctx.clip();
 for(const t of traces){
  if(!t.d)continue;
  ctx.beginPath();t.m.forEach((v,i)=>ctx.lineTo(x(i),y(v+t.d[i])));
  for(let i=t.m.length-1;i>=0;i--)ctx.lineTo(x(i),y(t.m[i]-t.d[i]));
  ctx.closePath();ctx.fillStyle=t.color+'1e';ctx.fill();
 }
 for(const t of traces){
  const line=(arr,stroke,lw)=>{ctx.beginPath();arr.forEach((v,i)=>ctx.lineTo(x(i),y(v)));ctx.strokeStyle=stroke;ctx.lineWidth=lw;ctx.stroke()};
  t.samples.forEach(s=>line(s,t.color+'65',.85));
  ctx.setLineDash(t.partial?[5,3]:[]);line(t.m,t.color,traces.length>6?1.25:1.95);ctx.setLineDash([]);
  ctx.fillStyle=t.color;ctx.beginPath();ctx.arc(x(t.m.length-1),y(t.m.at(-1)),3.1,0,Math.PI*2);ctx.fill();
 }
 ctx.restore();
}
function hideTip(){byId('cursor').style.display='none';byId('tip').style.display='none'}
canvas.addEventListener('pointerleave',hideTip);
canvas.addEventListener('pointermove',event=>{
 if(!bounds)return;
 const {left,rt,tw,end,x}=bounds;
 const px=event.clientX-canvas.getBoundingClientRect().left;
 if(px<left||px>rt){hideTip();return}
 const i=Math.round((px-left)/tw*(end-1));
 const tip=byId('tip'),cur=byId('cursor');
 cur.style.display='block';cur.style.left=x(i)+'px';
 tip.innerHTML='<b>第 '+fmt(i+1,0)+' 次　·　'+fmt(2048*(i+1),0)+' 步</b>'+
   traces.filter(t=>i<t.m.length).map(t=>'<div><span>'+t.name+'</span><b>'+fmt(t.m[i])+(t.d?' ± '+fmt(t.d[i]):'')+'</b></div>'+
      (t.samples.length&&traces.length<=3?'<div>'+t.samples.map((s,k)=>'s'+t.seeds[k]+' '+fmt(s[i])).join('　')+'</div>':'')).join('');
 tip.style.display='block';
 tip.style.left=Math.max(0,Math.min(x(i)+tip.offsetWidth+15<rt?x(i)+12:x(i)-tip.offsetWidth-12,canvas.clientWidth-tip.offsetWidth))+'px';
});

function scores(){
 const metric=budget()==='transfer_score'?'transfer_score':select('metric'),prec=metric==='minutes'?1:digits();
 const paired=metric==='p4_delta'||metric==='delta';
 const seeds=[...byId('seed').options].slice(1).filter(o=>!o.disabled).map(o=>+o.value).filter(i=>Number.isInteger(i)&&includeSeed(i));
 const rows=Object.keys(groups).map(a=>{
  const group=runs(a);
  const v=isExtended()&&group.some(r=>!r.done)?[]:group.filter(r=>r.done&&Number.isFinite(r[metric])).map(r=>r[metric]);
  const m=v.length?mean(v):null;
  return {a,group,v,m,sd:std(v,m)};
 }).filter(r=>r.group.length).sort((a,b)=>a.m==null?Number(b.m!=null):b.m==null?-1:(a.m-b.m)*(metric==='minutes'?1:-1));
 const scale=rows.flatMap(r=>r.m==null?[]:[...r.v,r.m-(r.sd||0),r.m+(r.sd||0)]);
 if(paired||!scale.length)scale.push(0);
 const lo=Math.min(...scale),hi=Math.max(...scale),pct=v=>lo===hi?50:4+92*(v-lo)/(hi-lo);
 const head=['方案','n','均值 ± SD','样本方差',...seeds.map(i=>'seed '+i)];
 byId('seedkey').innerHTML=seeds.map(i=>'<span><i style="background:'+dot[i]+'"></i> seed '+i+'</span>').join('');
 downloadRows=[['任务','指标','配置','对照','n','均值','样本标准差','样本方差',...head.slice(4),'目标环境步','评估地图或预算']];
 const lines=rows.map(({a,group,v,m,sd})=>{
   const items=seeds.map(i=>group.find(r=>r.seed===i)),variance=sd==null?null:sd**2;
   const nums=items.map(r=>r?.done?r[metric]:null);
   const ref=metric==='p4_delta'?'P4':group[0].ref;
   const referenceRow=paired&&ref===a;
   const name=label(a)+(referenceRow?'（基线）':paired?' − '+label(ref):'');
   downloadRows.push([metric==='transfer_score'?'MiniGrid-DistShift2-v0':data.names[env],byId('metric').selectedOptions[0].text,label(a),paired?label(ref):'',referenceRow?null:v.length,m,sd,variance,...nums,group[0].steps*2048,byId('cohort').selectedOptions[0].text]);
   let rail='';
   if(m!=null){
    if(sd!=null)rail+='<b style="left:'+pct(m-sd)+'%;width:'+(pct(m+sd)-pct(m-sd))+'%"></b>';
    rail+='<s style="left:'+pct(m)+'%"></s>';
    nums.forEach((x,k)=>{if(Number.isFinite(x))rail+='<i title="seed '+seeds[k]+' · '+fmt(x,prec)+'" style="left:'+pct(x)+'%;top:'+(50+(k-(nums.length-1)/2)*17)+'%;background:'+dot[seeds[k]]+'"></i>'});
   }
   const cells=nums.map((x,k)=>{
    const r=items[k];
    if(!r)return '<td>—</td>';
    const txt=!r.done?fmt(r.y.length,0)+' / '+fmt(r.steps,0):fmt(x,prec);
    return '<td><a href="'+encodeURI(r.path)+'/" title="打开该次训练目录" target="_blank" rel="noopener">'+txt+'</a></td>'
   }).join('');
   return '<tr><td>'+name+'</td><td>'+(referenceRow?'—':v.length)+'</td><td><div class="rail">'+rail+'</div></td><td><b>'+fmt(m,prec)+'</b>'+(sd==null?'':' ± '+fmt(sd,prec))+'</td><td>'+fmt(variance,prec>3?8:2)+'</td>'+cells+'</tr>'
 });
 byId('scores').innerHTML='<thead><tr>'+[...head.slice(0,2),'种子分布',...head.slice(2)].map(k=>'<th>'+k+'</th>').join('')+'</tr></thead><tbody>'+lines.join('')+'</tbody>';
 const hint=isExtended()?'仅显示 CNN 训练，待复评时报告已更新次数。':budget()==='early'&&metric==='score'?'LinearLR 只有 seed 3、4 的中途复评，不能直接和五种子均值排名。':metric==='p4_delta'?'每个配置都减去相同训练种子下 P4 的固定 30 均值。':metric==='delta'?'每行减去该行指定的对照。对照不同的行不能按增量判断哪个配置的回报更高。':'';
 byId('scorehint').textContent=hint+(['grid','sea'].includes(env)&&!isExtended()&&groups.P4.length===3?'单环境 P4 有 3 个种子，配对差只取共同种子 0–2。':'')+'表内列出所选种子的所有方案，独立于曲线勾选。n 为有效种子数，单种子不估算方差。点击读数可在仓库中定位训练目录。'+(rows.some(row=>row.group.some(r=>!r.done))?' 未完成项显示已更新次数 / 总次数，未计入最终统计。':'');
}
byId('csv').onclick=()=>{
 const blob=new Blob(['\uFEFF'+downloadRows.map(row=>row.map(v=>'"'+String(v??'').replaceAll('"','""')+'"').join(',')).join('\r\n')],{type:'text/csv;charset=utf-8;'});
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);
 a.download='PPO_'+env+'_'+(budget()==='score'?'':budget()+'_')+select('metric')+'_seed_'+select('seed')+'.csv';a.click();
 setTimeout(()=>URL.revokeObjectURL(a.href),1000)
};
for(const id of ['window','axis','individual','band'])byId(id).onchange=refresh;
byId('seed').onchange=()=>{
 if(groups.VecEnv&&!runs('P4').length)active.add('VecEnv');
 refresh();
};
byId('metric').onchange=scores;
byId('all').onclick=()=>{active=new Set(Object.keys(groups));refresh()};
byId('pick').onclick=()=>{
 active=new Set(groups.VecEnv&&!runs('P4').length?Object.keys(groups).filter(a=>runs(a).length):recommendations[env]);
 refresh();
};
byId('none').onclick=()=>{active.clear();refresh()};
byId('menu').onclick=()=>byId('nav').classList.toggle('open');
byId('nav').onclick=()=>byId('nav').classList.remove('open');
const sections=[...document.querySelectorAll('nav a')].map(a=>[a,byId(a.hash.slice(1))]);
function revealTarget(){
 const target=byId(location.hash.slice(1));
 if(!target)return;
 let fold=target.closest('details');
 while(fold){fold.open=true;fold=fold.parentElement.closest('details')}
 const sibling=target.parentElement.nextElementSibling;
 if(sibling?.tagName==='DETAILS')sibling.open=true;
 if(target.closest('details'))target.scrollIntoView();
}
addEventListener('hashchange',revealTarget);
revealTarget();
function mark(){
 let current=sections[0][0];
 for(const [a,section] of sections)if(section.getBoundingClientRect().top<125)current=a;
 for(const [a] of sections)a.classList.toggle('on',a===current);
 byId('progress').style.width=100*scrollY/Math.max(1,document.documentElement.scrollHeight-innerHeight)+'%';
}
addEventListener('scroll',mark,{passive:true});
const viewer=byId('viewer'),preview=viewer.querySelector('img');
byId('close').onclick=()=>viewer.close();
byId('zoom').onclick=()=>{byId('zoom').textContent=preview.classList.toggle('full')?'适应窗口':'查看原图'};
viewer.onclick=e=>{if(e.target===viewer)viewer.close()};
document.querySelectorAll('article img').forEach(img=>{
 img.onclick=()=>{
  preview.src=img.src;preview.alt=img.alt;preview.classList.remove('full');byId('zoom').textContent='查看原图';
  viewer.showModal();viewer.querySelector('section').scrollTo(0,0)
 };
 img.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();img.click()}}
});

function filterTable(id,columns=[],hint='搜索关键词'){
 const tab=byId(id);
 if(!tab)return;
 const rows=[...tab.tBodies[0].rows],fields=[];
 const bar=document.createElement('div');bar.className='table-filters';
 tab.parentElement.before(bar);tab.parentElement.classList.add('reference-grid');
 const search=document.createElement('input');
 search.type='search';search.placeholder=hint;search.ariaLabel=hint;bar.append(search);
 function dropdown(title,values,matches){
   const selector=document.createElement('select');
   selector.setAttribute('aria-label',title);
   selector.add(new Option(title,''));
   values.forEach(([text,val])=>selector.add(new Option(text,val)));
   bar.append(selector);fields.push([matches,selector]);
 }
 for(const [i,title,extract=text=>text] of columns){
   const valueOf=row=>extract(row.cells[i].textContent);
   const options=[...new Set(rows.map(valueOf))];
   dropdown(title,options.map(v=>[v,v]),(row,value)=>valueOf(row)===value);
 }
 if(id==='ability-list'){
   const labels=[...tab.tHead.rows[0].cells].slice(2).map((c,i)=>[c.textContent,String(i+2)]);
   dropdown('直接覆盖的能力',labels,(row,value)=>row.cells[+value].textContent==='●');
 }
 // 长表可按问题切换列。筛选与下载仍使用完整记录。
 const views={
    'math-list':[['奖励与结束',[0,1,2,3,4,8]],['观测与动作',[0,1,2,5,6]],['时间与截断',[0,1,4,7,8]],['完整总表',null]],
    'task-list':[['公开起步资源',[0,1,2,8,9,10]],['FreeRL 计时',[0,1,2,8,11]],['五项难度',[0,1,3,4,5,6,7,8]],['选型理由',[0,2,8,12]],['完整总表',null]]
 }[id];
 let chooseView;
 if(views){
   const nav=document.createElement('div');nav.className='view-tabs';
   nav.setAttribute('role','group');nav.setAttribute('aria-label','表格显示内容');
   bar.before(nav);
   chooseView=index=>{
      const keep=views[index][1];
      [...nav.children].forEach((b,j)=>b.setAttribute('aria-pressed',j===index));
      for(const row of tab.rows)for(const cell of row.cells)cell.hidden=!!keep&&!keep.includes(cell.cellIndex);
      tab.parentElement.scrollLeft=0;
   };
   views.forEach(([view],index)=>{
     const b=document.createElement('button');b.textContent=view;
     b.onclick=()=>chooseView(index);nav.append(b)
   });
   chooseView(0);
 }
 const reset=document.createElement('button');reset.textContent='重置';bar.append(reset);
 const count=document.createElement('small');count.setAttribute('aria-live','polite');bar.append(count);
 function apply(){
    const query=search.value.trim().toLowerCase();
    let n=0;
    for(const row of rows){
      const keep=row.textContent.toLowerCase().includes(query)&&
         fields.every(([matches,s])=>!s.value||matches(row,s.value));
      row.hidden=!keep;if(keep)n++;
    }
    count.textContent=n+' / '+rows.length+' 项';tab.parentElement.scrollTo(0,0);
 }
 reset.onclick=()=>{search.value='';fields.forEach(([,s])=>s.value='');if(views)chooseView(0);apply()};
 search.oninput=apply;
 fields.forEach(([,s])=>s.onchange=apply);
 apply();
}
filterTable('math-list',[[1,'全部任务族']],'搜索环境、奖励或终止条件');
filterTable('task-list',[[1,'全部任务族'],[2,'全部定位']],'按环境名或能力搜索');
filterTable('ability-list',[[1,'全部定位']],'按任务名搜索');
filterTable('grade-list',[[0,'全部等级']],'搜索方法、适用条件或来源');
filterTable('recipe-list',[],'搜索库名或任务名');
filterTable('protocol-list',[],'搜索公开成绩、硬件或训练设置');
// 第二列同时包含预算、训练种子数和候选数，只按 n 分组。
filterTable('compare-list',[[0,'全部任务'],[1,'全部种子数',text=>text.match(/n=\d+/)[0]]],'搜索成绩、环境或实现');

switchEnv('human');
new ResizeObserver(draw).observe(byId('chartwrap'));
mark();
