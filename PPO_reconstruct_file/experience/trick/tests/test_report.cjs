// 从 trick 目录运行，使用 Node Playwright 与本机 Chromium 或 Chrome。
const {chromium}=require('playwright');
const path = require('path'), assert = require('node:assert/strict');
(async()=>{
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH,args:['--disable-gpu','--disable-background-networking']});
try{
const ctx=await browser.newContext({offline:true,viewport:{width:1440,height:954},deviceScaleFactor:.85});
const page=await ctx.newPage();
const errors=[];
require('node:fs').mkdirSync('logs/previews/qa',{recursive:true});
page.on('pageerror',e=>{console.error(e.message);errors.push(e.message)});
await page.goto(require('url').pathToFileURL(path.resolve('index.html')).href);
await page.addStyleTag({content:'html{scroll-behavior:auto!important}'});
const check=fn=>page.evaluate(fn);
const snap=async(name)=>page.screenshot({path:'logs/previews/qa/report_'+name+'.png',animations:'disabled'});
await snap('desktop');
await check(()=>byId('math-list').parentElement.previousElementSibling.previousElementSibling.scrollIntoView());await snap("math");
for(const [id,counts] of [['math-list',[6,5,5,9]],['task-list',[6,5,8,4,13]]]){
 const tab=page.locator('#'+id);
 const views=tab.locator('..').locator('xpath=preceding-sibling::div[2]').locator('button');
 for(let i=0;i<counts.length;i++){await views.nth(i).click();assert.equal(await tab.locator('th:visible').count(),counts[i]);}
 await views.first().click();
}
await page.locator('#task-list').evaluate(el=>el.parentElement.previousElementSibling.previousElementSibling.scrollIntoView());await snap('resources');
await check(()=>byId('params-list').parentElement.scrollIntoView());await snap("params");
await check(()=>byId('impl-list').parentElement.scrollIntoView());await snap("impl");
await check(()=>byId('switch-list').parentElement.scrollIntoView());await snap("switch");
await check(()=>byId('explore').scrollIntoView());
assert.equal(await page.locator('#cohort').inputValue(),'score');
assert((await page.locator('#reading').textContent()).includes('7,573.68'));
await page.selectOption('#cohort','early');
assert((await page.locator('#reading').textContent()).includes('4,191.31'));
assert((await page.locator('#scores').textContent()).includes('4,191.31'));
assert(await check(()=>traces.every(t=>t.m.length===488)));
await page.selectOption('#cohort','score');
await page.selectOption('#seed','first3');
assert((await page.locator('#reading').textContent()).includes('7,359.86'));
await page.selectOption('#seed','all');
assert((await page.locator('#reading').textContent()).includes('7,573.68'));
console.log(await check(()=>[document.querySelectorAll("article h2").length,document.querySelectorAll('article img').length,[...document.querySelectorAll('details')].map(d=>d.querySelectorAll('table').length),document.body.scrollWidth,document.querySelector('#scores')?.innerText.slice(0,175)]));
assert.equal(await page.locator('#tasks button').count(),7);
assert.equal(await page.locator('article h2').count(),10);
assert.equal(await page.locator('article img').count(),22);
assert.equal(await page.locator('article details.seed-detail table').count(),21);
await page.locator('#plot').hover(); assert(await page.locator('#tip').isVisible());
const totals=await check(()=>{
 const checks=[];
 for(const b of document.querySelectorAll('#tasks button')){
  b.click(); byId('all').click();
  const total=Object.values(groups).flat().length;
  for(const op of byId('metric').options){
   byId('metric').value=op.value;scores();
   if(byId('scores').rows.length!==Object.keys(groups).length+1)throw Error('rows mismatch');
  }
  for(const op of byId('seed').options){
   byId('seed').value=op.value;refresh();
   if(traces.some(t=>t.m.some(x=>!Number.isFinite(x))))throw Error('bad curve');
  }
  checks.push([env,total])
 }
 return checks;
});
console.log(totals);
assert.equal(totals.reduce((a,v)=>a+v[1],0),await check(()=>data.runs.length));
await page.locator('#tasks button[data-id="grid"]').click();
const roomSeeds=await check(()=>groups.P4.length);
assert([3,5].includes(roomSeeds));
if(roomSeeds===5){
  assert(await check(()=>Object.values(groups).length===8&&Object.values(groups).every(g=>g.length===5)));
  assert((await page.locator('#selectionNote').innerText()).includes('0、1、2、3、4'));
  await page.selectOption('#seed','4');
  assert(!(await page.locator('#readingTitle').innerText()).includes('没有配对'));
  await page.selectOption('#seed','first3');
  assert.equal(await check(()=>runs('P4').length),3);
}
await page.locator('#tasks button[data-id="walker"]').click();
await page.selectOption('#metric','score');
assert.deepEqual(await check(()=>runs('P4').map(t=>t.seed)),[0,1,2,3,4]);
assert((await page.locator('#reading').textContent()).includes('288.23'));
assert((await page.locator('#scores').innerText()).includes('288.23'));
assert.equal(await page.locator('#reading div:nth-child(3) b').innerText(),'无');
await check(()=>byId('tasks').scrollIntoView());await snap('p4choice');
await page.locator('#scores').evaluate(el=>el.parentElement.scrollIntoView());await snap('walker5');
await page.selectOption('#seed','first3');
assert.deepEqual(await check(()=>runs('P4').map(t=>t.seed)),[0,1,2]);
assert((await page.locator('#scores').innerText()).includes('286.12'));
assert((await page.locator('#reading').innerText()).includes('291.78'));
await page.selectOption('#seed','4');
assert.deepEqual(await check(()=>runs('P4').map(t=>t.seed)),[4]);
assert((await page.locator('#reading').innerText()).includes('294.57'));
await page.locator('#tasks button[data-id="sea"]').click();
await page.selectOption('#metric','score');
assert.equal(await check(()=>runs('VecEnv').length),5);
assert((await page.locator('#seaScope').innerText()).includes('每个训练种子都采样 5,001,216'));
assert((await page.locator('#triadNote').innerText()).includes('VecEnv 在 MLP84'));
assert((await page.locator('#legend').innerText()).includes('VecEnv · MLP84'));
const cleanrl=await page.locator('#reading div:first-child').innerText();
for(const field of ['第三方公开成绩','CleanRL JAX + EnvPool','1240.30 ± 419.36','9,999,360'])assert(cleanrl.includes(field));
const hasExtraCNN=await check(()=>runs('CNN84').length===5);
if(hasExtraCNN){
  assert.equal(await page.locator('#reading div:nth-child(3) b').innerText(),'912.67 ± 467.70');
  assert.equal(await check(()=>downloadRows.find(r=>r[2]==='P4 + CNN')[5].toFixed(2)),'785.60');
}
await check(()=>byId('tasks').scrollIntoView());await snap('seabudget');
assert.equal(await check(()=>downloadRows.find(r=>r[2]==='VecEnv · MLP84')[5].toFixed(2)),'550.80');
await page.selectOption('#metric','p4_delta');
assert.equal(await check(()=>downloadRows.find(r=>r[2]==='VecEnv · MLP84')[4]),3);
await page.selectOption('#seed','4');
assert.equal(await check(()=>traces[0].seeds[0]),4);
assert.equal(await check(()=>downloadRows.find(r=>r[2]==='VecEnv · MLP84')[4]),0);
assert((await page.locator('#readingTitle').textContent()).includes('没有配对'));
await page.locator('#pick').click();
assert.deepEqual(await check(()=>traces.map(t=>t.name)),hasExtraCNN?['P4 + CNN','VecEnv · MLP84']:['VecEnv · MLP84']);
await page.selectOption('#cohort','extended');
assert.equal(await page.locator('#seed').inputValue(),hasExtraCNN?'4':'all');
if(hasExtraCNN)assert.equal(await page.locator('#reading div:nth-child(3) b').innerText(),'1,138.67');
await page.selectOption('#seed','first3');
assert.equal(await page.locator('#reading div:first-child').innerText(),cleanrl);
assert.equal(await page.locator('#reading div:nth-child(4) b').innerText(),'+124.44');
assert((await page.locator('#selectionNote').innerText()).includes('4,883 次更新'));
await page.selectOption('#seed','all');
assert.equal(await check(()=>runs('CNN84').length),hasExtraCNN?5:3);
if(hasExtraCNN){
  assert.deepEqual(await page.locator('#reading div b').allInnerTexts(),[
    '1240.30 ± 419.36','785.60 ± 387.75','1,085.07 ± 300.18','+299.47']);
  assert((await page.locator('#reading').innerText()).includes('5 / 5 个种子已复评'));
  assert(await check(()=>runs('CNN84').every(r=>r.y.length===4883&&r.fixed.length===30&&mean(r.fixed)===r.score)));
}
assert(await check(()=>traces.length===1&&traces[0].m.length>2442));
assert.equal(await page.locator('#scores tbody tr').count(),1);
await check(()=>byId('tasks').scrollIntoView());await snap('cnnprogress');
await page.locator('#protocol-list').evaluate(el=>{el.closest('details').open=true;el.parentElement.scrollIntoView()});await snap('methods');
await page.locator('#tasks button[data-id="shift"]').click();
assert.equal(await page.locator('#cohort option').count(),2);
assert.equal(await page.locator('#axis').inputValue(),'env');
assert((await page.locator('#reading').textContent()).includes('0.5679'));
await page.selectOption('#cohort','transfer_score');
assert((await page.locator('#reading').textContent()).includes('0.3800'));
await check(()=>byId('triad').scrollIntoView());await snap('shiftcard');
await page.selectOption('#cohort','score');
for (const [metric,ref,value] of [['p4_delta','P4','0.00000'],['delta','Count','0.56071']]) {
 await page.selectOption('#metric',metric);
 const row=page.locator('#scores tbody tr').filter({hasText:'CountGlobal'});
 assert.equal(await row.locator('td').nth(0).innerText(),'CountGlobal − '+ref);
 assert.equal(await row.locator('td b').last().innerText(),value);
 assert.equal(await check(()=>downloadRows.find(cols=>cols[2]==='CountGlobal')[3]),ref);
 assert.equal(await page.locator('#scores tbody tr').filter({hasText:'LinearLR'}).locator('td b').last().innerText(),'0.00571');
 await page.locator('#scores').evaluate(el=>el.parentElement.scrollIntoView());
 await snap('shift_'+metric);
}
await page.selectOption('#axis','it');
await page.locator('#tasks button[data-id="human"]').click();
await page.selectOption('#cohort','early'); await page.selectOption('#seed','3');
await page.selectOption('#axis','env'); await page.selectOption('#window','1');
await page.check('#individual');
await page.locator('#none').click();assert.equal(await check(()=>traces.length),0);
await page.locator('#pick').click();assert.equal(await check(()=>traces.length),4);
await page.selectOption('#seed','all');
await page.selectOption('#metric','score');
await check(()=>byId('scores').closest('.workspace').scrollIntoView());await snap('scores');
let [dl]=await Promise.all([page.waitForEvent('download'),page.click('#csv')]);
console.log(dl.suggestedFilename());assert.equal(await dl.failure(),null);
await check(()=>{document.querySelectorAll('article details').forEach(d=>d.open=true);document.querySelectorAll('article img').forEach(i=>i.loading='eager')});
await page.waitForFunction(()=>[...document.querySelectorAll('article img')].every(i=>i.naturalWidth>0));
for(const [i,title] of (await page.locator('article img').evaluateAll(els=>els.map(i=>i.alt))).entries()){
 const img=page.locator('article img').nth(i);await img.click();
 assert(await page.locator('#viewer').isVisible());
 await snap('figure'+i);
 await page.click('#zoom');await page.keyboard.press('Escape');
 console.log(i,title.slice(0,28))
}
await page.locator('nav a[href="#sec09"]').click();
await snap("diagnose");
await page.locator('a[href="#comparison"]').first().click();
await snap("public");
await page.locator('#compare-list').evaluate(el=>el.parentElement.scrollIntoView());
await snap("compare");
const comparisonTable=page.locator('#compare-list');
const comparisonFilter=comparisonTable.locator('..').locator('xpath=preceding-sibling::div[1]');
await comparisonFilter.locator('select').first().selectOption('Seaquest');
const seaRows=comparisonTable.locator('tbody tr:visible');
assert.equal(await seaRows.count(),hasExtraCNN?3:1);
assert.equal(await seaRows.first().locator('td').nth(5).innerText(),'-327.63');
assert((await seaRows.first().locator('td').nth(6).innerText()).includes('+425.11'));
if(hasExtraCNN){
  for(const [i,steps,score,gap] of [[1,'5,001,216','785.60 ± 387.75','-454.70'],[2,'10,000,384','1,085.07 ± 300.18','-155.23']]){
    const cells=await seaRows.nth(i).locator('td').allInnerTexts();
    assert(cells[1].includes(steps)&&cells[1].includes('n=5')&&cells[4].includes(score));
    assert.deepEqual([cells[3],cells[5],cells[6]],['—',gap,'—']);
  }
}
await comparisonFilter.evaluate(el=>el.scrollIntoView({block:'start'}));await snap('compare_sea');
const seedCountFilter=comparisonFilter.getByRole('combobox',{name:'全部种子数'});
await seedCountFilter.selectOption('n=5');
assert.equal(await seaRows.count(),hasExtraCNN?2:0);
if(hasExtraCNN){
  await comparisonFilter.getByRole('searchbox').fill('10,000,384');
  assert.equal(await seaRows.count(),1);
  assert((await seaRows.first().innerText()).includes('1,085.07'));
}
await comparisonFilter.locator('button').click();
assert.equal(await seedCountFilter.inputValue(),'');
const allComparisons=await seaRows.count();
await seedCountFilter.selectOption('n=5');
const fiveRows=await comparisonTable.locator('tbody tr:visible td:nth-child(2)').allInnerTexts();
assert.equal(fiveRows.length,6+(hasExtraCNN?2:0)+(roomSeeds===5?1:0));
assert(fiveRows.every(cell=>cell.includes('n=5')));
assert.equal(await seaRows.filter({hasText:'MultiRoom N6'}).count(),roomSeeds===5?1:0);
assert.equal(await comparisonFilter.locator('small').innerText(),fiveRows.length+' / '+allComparisons+' 项');
await snap('compare_five');
await seedCountFilter.selectOption('n=3');
assert.equal(await seaRows.count(),6);
await comparisonFilter.locator('button').click();
assert.equal(await seaRows.count(),allComparisons);
for(const [id,idx,value,count] of [['task-list',1,'核心',3],['ability-list',1,'6',1],['grade-list',0,'S',7],['compare-list',0,'Humanoid',4]]){
  const wrap=page.locator('#'+id).locator('..');
  const f=wrap.locator('xpath=preceding-sibling::div[1]');
  await f.locator('select').nth(idx).selectOption(value);
  assert.equal(await page.locator('#'+id+' tbody tr:visible').count(),count);
  await f.locator('button').click();
}
await page.locator('#task-list').evaluate(el=>el.parentElement.previousElementSibling.scrollIntoView());await snap("candidates");
await page.locator('#tasks button[data-id="history"]').click();assert((await page.locator('#legend').innerText()).includes('固定 LR'));
assert.equal(await page.locator('#triad').isVisible(),false);await page.locator('#topiclinks a').click(); assert(page.url().endsWith('#walker-keys'));
await page.locator('#walker-list').evaluate(el=>el.parentElement.scrollIntoView());await snap('walker');
await page.locator('#tasks button[data-id="shift"]').click();
await page.selectOption('#cohort','transfer_score');await page.locator('#scores').evaluate(el=>el.parentElement.scrollIntoView());await snap('transfer');

await page.setViewportSize({width:390,height:844});
await check(()=>window.scrollTo(0,0));await snap("mobileTop");
await page.locator('#menu').click();
await page.locator('nav a[href="#explore"]').click();
await page.locator('#tasks button[data-id="sea"]').click();
await snap('mobile');
console.log(await check(()=>[document.body.scrollWidth,innerWidth,document.querySelector('#scores').innerText.substring(0,200)]));
assert(await check(()=>document.body.scrollWidth===innerWidth));
assert.equal(errors.length,0);
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
