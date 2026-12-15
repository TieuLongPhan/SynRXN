'use strict';
const rows = window.SOURCE_REVIEW.tables;
const labels = {
  clean:'No discrepancy', resolved:'Resolved', documented_limitation:'Green with notes',
  flagged_for_removal:'Excluded from benchmarking', incomplete:'Retained · source review incomplete',
  excluded:'Retained · manual repair'
};
const groups = {A:'Verified', B:'Generated labels', C:'FlowER', D:'Follow-up checks',
  E:'Row differences', F:'Source history', G:'Partial comparison'};
const benchmark = {reported:'Benchmark reported', not_reported:'No matching benchmark found', pending:'Reporting unverified'};
const get = id => document.getElementById(id);
const fmt = n => n.toLocaleString('en-US');
const esc = x => String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
  .replaceAll('"','&quot;').replaceAll("'",'&#39;');
const link = (url, text) => /^https:\/\//i.test(url)
  ? '<a href="'+esc(url)+'" target="_blank" rel="noopener noreferrer">'+esc(text)+'</a>' : esc(text);
const para = (name, value) => value ? '<h4>'+esc(name)+'</h4><p>'+esc(value)+'</p>' : '';
const fold = (label, body) => '<details><summary>'+esc(label)+'</summary><div class="detail">'+body+'</div></details>';
const familyNames = [...new Set(rows.flatMap(r => r.tasks.map(t => t.family)))].sort();
const count = test => rows.filter(test).length;

function taskView(t) {
  const b = t.benchmark;
  const evidence = b.citations.map(c => '<li>'+link(c.source,c.locator || 'Source')+'<br>'+esc(c.finding)+'</li>').join('');
  return fold(t.id.replaceAll('_',' ')+' · '+t.family+' · '+benchmark[b.status],
    para('Question', t.question)+para('Prediction target', t.target)+para('Task support',t.support)+
    para('Family assignment',t.rationale)+para('Author methods',b.methods.join(' · '))+
    para('Author metrics',b.metrics.join(' · '))+para('Population',b.population)+
    para('Reported protocol',b.protocol)+para('Relevance',b.relevance)+para('Search scope',b.search)+
    para('SynRXN catalog metrics · evaluation deferred',t.catalogMetrics.join(' · '))+
    '<h4>Evidence</h4><ul>'+evidence+'</ul>');
}

function logView(title, log) {
  const text = log.scope==='complete' ? 'Complete log' : 'Only exceptions retained';
  return '<h4>'+title+' · '+text+'</h4><p>'+fmt(log.rows)+' saved rows · '+fmt(log.matched)+
    ' marked matched · '+fmt(log.discrepancy)+' marked discrepant<br><code>'+esc(log.sha256)+'</code></p>';
}

function detail(r) {
  const follow = r.logs.followup;
  const sources = r.sources.map(s => '<li>'+link(s.url,s.name)+'<br><code>'+esc(s.sha256)+'</code></li>').join('');
  const cells = r.workbookQuestions.length ? para(r.number===66?'Workbook cells requiring evidence':'Workbook rows with differences',r.workbookQuestions.join(', ')) : '';
  return '<h3>'+esc(labels[r.status])+'</h3><p>'+esc(r.outcome)+'</p>'+para('Retained limitation',r.note)+cells+
    '<p>'+link(r.releaseUrl,'Original release file')+' · <code>'+esc(r.id)+'</code></p>'+
    '<h3>Tasks and author benchmarks</h3>'+r.tasks.map(taskView).join('')+
    fold('Original comparison · before later decisions',
      '<p>'+fmt(r.checked)+' checked · '+fmt(r.matched)+' matched · '+fmt(r.flagged)+' flagged · '+
      fmt(r.idsChecked)+' of '+fmt(r.idsExpected)+' source identifiers checked</p>'+
      para('Record check',r.sourceCheck)+para('Initial findings',r.historicalFindings)+para('Initial assessment',r.usability))+
    fold('Evidence files and SHA-256 fingerprints',
      '<p>Log counts describe saved comparison results. The decision above includes later review. A fingerprint identifies exact file contents.</p>'+
      logView('Initial comparison',r.logs.initial)+
      (follow ? logView('Follow-up comparison',follow.log)+para('Reviewed file',follow.dataSha256) : '')+
      para('Original prepared file',r.releaseSha256)+para('Original comparison before compaction',r.originalLogSha256)+
      para('Original comparison code',r.historicalCodeSha256)+'<h4>Source files</h4><ol>'+sources+'</ol>');
}

function card(r) {
  const el = document.createElement('details');
  el.id='table-'+r.number;
  const subtitle = fmt(r.rows)+' rows · '+r.tasks.length+(r.tasks.length===1?' task':' tasks')+(r.case?' · Case '+r.case:'');
  el.innerHTML='<summary><span class="num">'+r.group+' / '+r.number+'</span><span class="title">'+esc(r.title)+
    '<small>'+subtitle+'</small></span><span class="badge '+r.status+'">'+labels[r.status]+'</span></summary>';
  const fill = () => {
    if (!el.querySelector('.detail')) el.insertAdjacentHTML('beforeend','<div class="detail">'+detail(r)+'</div>');
  };
  el.addEventListener('toggle',()=>{if(el.open) fill();});
  get('list').appendChild(el);
  return {el, r, fill, keywords:[r.number, r.id, r.title, r.case?'case '+r.case:'',
    ...r.tasks.map(t => t.id+' '+t.id.replaceAll('_',' '))].join(' ').toLowerCase()};
}

const cards = rows.map(card);
get('scope').textContent=rows.length+' tables · '+fmt(rows.reduce((a,r)=>a+r.rows,0))+
  ' stored rows · '+rows.reduce((a,r)=>a+r.tasks.length,0)+' task assignments · '+familyNames.length+' families';
for (const [value,label] of Object.entries(labels)) {
  get('status').add(new Option(label,value));
  get('counts').insertAdjacentHTML('beforeend','<button class="'+value+'" data-filter="'+value+'"><b>'+
    count(r=>r.status===value)+'</b>'+label+'</button>');
}
for (const [id,name] of Object.entries(groups)) get('group').add(new Option(id+' · '+name+' ('+count(r=>r.group===id)+')',id));
for (const name of familyNames) get('family').add(new Option(name,name));

function filter() {
  const [q,g,f,s]=['search','group','family','status'].map(k=>get(k).value.trim().toLowerCase());
  let total=0;
  for (const {el,r,keywords} of cards) {
    el.hidden=Boolean((q && !keywords.includes(q)) || (g && r.group.toLowerCase()!==g) ||
      (f && !r.tasks.some(t=>t.family===f)) || (s && s!==r.status));
    if (!el.hidden) total++;
  }
  get('total').textContent=total+' of '+rows.length+' tables';
  get('expand').disabled=!total;
  get('expand').textContent=total && cards.every(c=>c.el.hidden||c.el.open)?'Collapse results':'Expand results';
  for(const btn of document.querySelectorAll('#counts button')) btn.setAttribute('aria-pressed',String(btn.dataset.filter===s));
}
function reset(status='') {
  for (const key of ['search','group','family']) get(key).value='';
  get('status').value=status;
  for(const {el} of cards) el.open=false;
  filter();
}
for(const k of ['group','family','status']) get(k).onchange=filter;
get('search').oninput=filter;
get('reset').onclick=()=>reset();
for(const btn of document.querySelectorAll('[data-filter]')) btn.onclick=()=>reset(btn.dataset.filter);
get('expand').onclick=()=>{
  const open=cards.some(c=>!c.el.hidden&&!c.el.open);
  for(const {el,fill} of cards) if(!el.hidden){if(open)fill();el.open=open;}
  filter();
};
get('list').addEventListener('toggle',filter,true);
function jump() {
  const match=cards.find(c=>'#'+c.el.id===location.hash);
  if(match){reset();match.el.open=true;match.el.scrollIntoView();}
}
window.addEventListener('hashchange',jump);
filter();
jump();
