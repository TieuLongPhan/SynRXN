"use strict";
const $=id=>document.getElementById(id);
const put=(id,text)=>{$(id).innerHTML=text};
const escapeText=value=>String(value).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const f=(x,n=2)=>x==null?'—':x.toFixed(n).replace(/^-0\.00$/,'0.00');
const signed=x=>(x>0?'+':'')+f(x);
const num=x=>x.toLocaleString('en-US');
const sum=a=>a.reduce((x,y)=>x+y,0);
const cap=s=>s[0].toUpperCase()+s.slice(1);
const bounds=b=>b?`[${f(b[0])}, ${f(b[1])}]`:'No interval';
const minor=s=>`<small>${s}</small>`;
const badge=(s,c='')=>`<span class="flag ${c}">${s}</span>`;
const diff=(v,band)=>`<strong class="${band?.[0]>0?'positive':band?.[1]<0?'negative':''}">${signed(v)}</strong>${minor(bounds(band))}`;
const table=(head,rows,txt=[])=>{
  const tr=(r,t)=>'<tr>'+r.map((c,i)=>`<${t} class="${txt.includes(i)?'txt':''}">${c}</${t}>`).join('')+'</tr>';
  return `<div class="table" tabindex="0"><table><thead>${tr(head,'th')}</thead><tbody>${rows.map(r=>tr(r,'td')).join('')}</tbody></table></div>`;
};
const D=window.S4,R=D.results,B=D.bridge,A=D.audit,X=window.S4Expanded,M=X.rows;
const names={median:'Median',ridge:'Ridge',knn:'Neighbors',mpnn:'Chemprop',forest:'Forest'};
const models=['knn','ridge','forest','mpnn'];
const row=(job,m)=>R.records.find(x=>x.job===job&&x.model===m);
const metricLabel={component:'Group MAE',regret1:'Loss at 1',row:'Row MAE'};
const stage=M.filter(x=>x.stage==='Compared');
const both=x=>x.versus_control==='ahead'&&x.versus_other==='ahead';
const lost=x=>x.versus_control==='ahead'&&x.versus_other==='behind';
const seen=(job,key)=>sum(D.exposure[job].map(v=>v.shared[key]));
const count=R.primary.filter(x=>x.simultaneous[0]>0).length;
const worse=R.primary.filter(x=>x.simultaneous[1]<0).length;
put('stats',[[M.length,'S3 evaluations'],[X.summary.tables,'Source tables'],[X.summary.scores,'Separate scores'],[X.main.tasks,'Main comparisons']].map(([a,b])=>`<div><b>${a}</b>${b}</div>`).join(''));
put('findings',[
  ['Forest prediction error',f(row('row','forest').component_mae)+' → '+f(row('source','forest').component_mae),`points on random rows and on held-out groups. With random rows, ${num(seen('row','component_id'))} test records had a related training record. Grouping reduced this to zero.`],
  ['More condition detail',count+' / 8',`comparisons clearly favor the original fields. The forest cut first-choice loss by ${f(R.primary.find(x=>x.model==="forest"&&x.metric==="regret1").gain)} points. The other ${8-worse-count} results remain uncertain.`],
  ['Prediction and selection','1 / 4',`phases had lower loss for the network after five choices. It predicted more accurately than ridge in all four Minot phases. The choice differences remain uncertain.`]
].map(([h,v,t])=>`<div><h3>${h}</h3><b class="big">${v}</b><p>${t}</p></div>`).join(''));
const limit=Math.ceil(Math.max(...R.primary.flatMap(r=>r.simultaneous.map(Math.abs))))||1;
const pos=x=>50+50*x/limit;
put('effects',['component','regret1'].map(k=>`<div class="sub">${k==='component'?'Prediction · Group MAE':'Selection · Loss at 1'}</div>`+
  R.primary.filter(r=>r.metric===k).map(r=>{
    const [a,b]=r.simultaneous;
    return `<div class="effect"><span>${names[r.model]}</span><div aria-hidden="true" class="plot ${a>0?'positive':b<0?'negative':''}"><i style="left:${pos(a)}%;width:${pos(b)-pos(a)}%"></i><b style="left:${pos(r.gain)}%"></b></div><div><strong>${signed(r.gain)}</strong> ${bounds(r.simultaneous)}</div></div>`
  }).join('')).join(''));
put('effect-note',`Both charts span −${limit} to +${limit} points. We resampled 285 whole groups 2,000 times. The plan used 2 points for prediction and 5 for selection as reference sizes. These are planning values, without a chemical pass threshold.`);
function scores(){
  const filter=$('context-picker').value;
  const rows=R.records.filter(r=>['flat','retained','source'].includes(r.job)&&(filter==='all'||filter===r.job));
  const value=(r,k)=>{
    const a=r.seeds.map(x=>x[k]);
    return f(r[k])+(k==='within5'?'%':'')+(a.length===1?'':minor(`${f(Math.min(...a))}–${f(Math.max(...a))}`));
  };
  put('scores',table(['Model','Group MAE ↓','Row MAE ↓','Cell MAE ↓','RMSE ↓','Loss at 1 ↓','Loss at 3 ↓','Within 5 ↑','Fallback'],
    rows.map(r=>[names[r.model]+minor(cap(r.job)),...['component_mae','row_mae','cell_mae','rmse','regret1','regret3','within5'].map(k=>value(r,k)),num(r.fallback)])));
  const sizes=[['5_9',5,10],['10_24',10,25],['25_49',25,50],['50plus',50,Infinity]];
  const families=Object.keys(rows[0].families);
  put('breakdown',`<p>Loss at 1 by number of candidates. Each panel counts once.</p>`+
    table(['Model',...sizes.map(([s,l,h])=>(h===Infinity?'50+':l+'–'+(h-1))+minor(D.panel_sizes.filter(n=>n>=l&&n<h).length+' panels'))],rows.map(r=>[names[r.model]+minor(cap(r.job)),...sizes.map(([s])=>f(r['regret1_'+s]))]))+
    '<p>Mean absolute error per row by reaction class.</p>'+table(['Reaction class',...rows.map(r=>names[r.model]+minor(cap(r.job)))],families.map(k=>[escapeText(k||'Unknown'),...rows.map(r=>f(r.families[k]))]),[0])+
    `<p>The main scores include every test row, using the training median if a supplied structure cannot be read. Below we also score only the ${num(R.common)} records in ${R.common_groups} groups and ${R.common_panels} complete panels that all three inputs can represent. Outside counts cover all seed predictions below 0 or above 100. We kept those predictions as made.</p>`+
    table(['Model','Usable predictions','Outside','Common group MAE','Common loss at 1'],rows.map(r=>[names[r.model]+minor(cap(r.job)),r.model==='median'?'Constant':num(r.rows-r.fallback),num(r.outside),f(r.common_mae),f(r.common_regret1)]))+
    table(['Input','Fallback rows','Fields that failed to parse'],['flat','retained','corrected','source'].map(k=>[cap(k),num(R.categories[k].rows),Object.entries(R.categories[k].by_field).map(([field,n])=>field.replace(/_invalid$/,'')+' ('+num(n)+')').join(', ')||'None']),[2]));
}
$('context-picker').onchange=scores;scores();
const extra=R.secondary.filter(x=>x.second!=='row');
put('secondary',`<p>The first two comparisons explain the change from flat to source. The last checks the three corrected catalyst lookups with the same ridge settings and folds. Positive gains favor the second input. Intervals here and below are descriptive 95% intervals for one comparison at a time.</p>`+
  table(['Input change','Model','Group MAE gain','Loss at 1 gain'], extra.filter(x=>x.metric==='component').map(x=>{
    const y=extra.find(r=>r.first===x.first&&r.second===x.second&&r.model===x.model&&r.metric==='regret1');
    return [cap(x.first)+' → '+x.second,names[x.model],diff(x.gain,x.pointwise),diff(y.gain,y.pointwise)];
  }))+`<p>The correction changed condition details and duplicate groups on ${num(D.encoding.changed.conditions_json)} rows and catalyst values on ${num(D.encoding.changed.catalyst)}. All other fields stayed the same. The corrected ridge scores are ${f(row('corrected','ridge').component_mae)} for group MAE and ${f(row('corrected','ridge').regret1)} for loss at 1.</p>`);
put('pairs','<p>Original fields only. A positive difference favors the first named method. The direction describes the point estimates. The intervals have no adjustment for comparing several pairs.</p>'+
  table(['First model','Compared with','Group MAE gain','Loss at 1 gain','Point estimates'],R.model_pairs.map(x=>[names[x.a],names[x.b],diff(x.mae.gain,x.mae.pointwise),diff(x.regret.gain,x.regret.pointwise),x.reversed?'Opposite directions':'Same direction']))+
  '<p>Gains over the constant training median. The constant has tied scores, so its ranking gives uniform random choice in expectation.</p>'+
  table(['Model','Group MAE gain','Loss at 1 gain'],models.map(m=>[names[m],...R.controls.filter(r=>r.model===m).map(v=>diff(v.gain,v.pointwise))])));
const ex=D.panel,c=ex.choices[0];
put('worked',`<p>Ridge used the original fields on test fold ${ex.fold}. For ${ex.rows} rows there were ${ex.candidates} distinct condition sets. Its top prediction was <strong>${f(c.prediction)}</strong> for candidate ${c.candidate}. The measured readings were ${c.measurements.join(' and ')}, giving a median of <strong>${f(c.measured)}</strong>.</p><p>The best measured setting reached ${f(ex.best)}. The model missed the best by <strong>${f(ex.best)} − ${f(c.measured)} = ${f(ex.regret)} points</strong>, even though it badly underestimated the reading.</p><p class="caption">First eligible panel in identifier order with a repeated setting, variation in readings and no source fallback. Candidate numbers are local to this panel. <code>${ex.panel}</code></p>`);
put('candidate-list',table(['Candidate','Rows','Prediction','Measured median','Readings'],ex.choices.map(x=>[x.candidate+(x.chosen?' · Chosen':x.measured===ex.best?' · Best':''),x.rows,f(x.prediction),f(x.measured),x.measurements.join(', ')])));

const legend=items=>'<div class="key">'+items.map(([s,col])=>`<span><i style="background:${col}"></i>${s}</span>`).join('')+'</div>';
const splitColors=['#ac4d20','#006c65'];
function renderSplit(){
  const key=$('weight').value,macro=key==='component_mae',kind=macro?'component':'row';
  const scale=Math.max(...R.records.filter(x=>['source','row'].includes(x.job)).map(x=>x[key]));
  const order=['forest','knn','ridge','mpnn','median'];
  put('weight-note',`Average absolute error in percentage points of the recorded UV detector response. ${macro?'Each of the 285 connected groups counts equally.':'Each record counts equally, giving large screens more influence.'}`);
  put('split-chart',legend([['Random rows',splitColors[0]],['Held-out groups',splitColors[1]]])+order.map(m=>
    `<div class="barrow"><b>${names[m]}</b><div>`+['row','source'].map((job,i)=>{
      const v=row(job,m)[key];
      return `<div class="barline" aria-label="${job==='row'?'Random rows':'Held-out groups'} ${f(v)}"><span style="width:${78*v/scale}%;background:${splitColors[i]}"></span><b>${f(v)}</b></div>`;
    }).join('')+'</div></div>').join(''));
  put('split-table',table(['Model','Random rows','Held-out groups','Increase in error','95% interval'],order.map(m=>{
    const a=row('row',m)[key],b=row('source',m)[key];
    const pair=R.secondary.find(x=>x.model===m&&x.metric===kind&&x.second==='row');
    return [names[m],f(a),f(b),signed(b-a),pair?bounds(pair.pointwise):'Control'];
  })));
}
$('weight').onchange=renderSplit;
renderSplit();
const follow=window.SPLIT;
if(follow){
  const fixed=follow.comparisons.filter(x=>x.kind==='fixed');
  const tuned=follow.comparisons.filter(x=>x.kind==='tuned');
  const range=v=>v.map(x=>f(x)).join(' to ');
  const gaps=fixed.map(r=>r.gap);
  put('fixed-check',`<p><strong>Grouping increased error by ${range([Math.min(...gaps),Math.max(...gaps)])} points across the eight settings.</strong> The model family and numerical settings stayed the same within each comparison.</p>`+
    table(['Penalty','Weight','Random rows','Held-out groups','Increase','95% interval'],fixed.map(r=>[...r.config,f(r.row),f(r.grouped),signed(r.gap),bounds(r.interval)])));
  put('robust',`<p>Of ${follow.groups} groups, how many had higher error under the grouped split? The last column uses only the ${num(follow.valid)} records with readable inputs across ${follow.valid_groups} groups.</p>`+
    table(['Model','Higher','Tied','Lower','Gap and 95% interval','Omit one group','Readable inputs'],tuned.map(r=>[names[r.model],r.higher,r.tied,r.lower,signed(r.gap)+minor(bounds(r.interval)),range(r.leave_one_out),signed(r.valid_gap)])));
}else{
  for(const id of ['fixed-check','robust'])put(id,'Additional matched comparisons are unavailable.');
}
const links={screen_id:'Screen',notebook_id:'Notebook',chemical_split_group:'Transformation',duplicate_group:'Duplicate group',reactants:'Reactants',component_id:'Any connected group',cell_id:'Same recorded inputs'};
put('exposure',table(['Shared with training','Grouped','Row split','Share under row split'],Object.entries(links).map(([key,label])=>[label,num(seen('source',key)),num(seen('row',key)),f(100*seen('row',key)/A.source.eligible_rows)+'%'])));
put('transfer-table',table(['Held-out source','Records','Groups','Median MAE','Ridge MAE','Forest MAE'],D.bh.map(t=>[t.source,num(t.rows),num(t.groups),...['median','ridge','forest'].map(k=>f(t.models[k].component_mae))]))+'<p class="caption">Each connected reactant or transformation group carries equal weight. Lower errors are better. Some sources have very few independent groups.</p>');
put('transfer-detail',table(['Source','Measurement (records)','Train','Validation','Shared groups removed, rows','Ridge gain','Forest gain'],D.bh.map(t=>[t.source,Object.entries(t.measurements).map(([k,n])=>escapeText(k||'Unspecified')+' ('+num(n)+')').join(', '),num(t.training),num(t.validation),num(t.removed),...['ridge','forest'].map(k=>{const v=t.models[k].vs_median;return diff(v.gain,v.pointwise)})]),[1])+'<p>Gains compare each model with the training median. The intervals resample groups inside a single test source. A single group cannot estimate variation across groups. Shared keys beyond the recorded links may remain.</p>');
const phaseNames={56:'Pre-AL',53:'AL1',54:'AL2',55:'AL3'};
const methods={mlp:'Network',ridge:'Ridge',morgan:'Morgan ridge',model:'Upper confidence',greedy:'Greedy',control:'Random'};
const colors=['#006859','#c85423','#7555b9','#2873ab','#be3280','#596b72'];
$('phase').innerHTML=B.panels.map(x=>`<option value="${x.table}">${phaseNames[x.table]} · #${x.table}</option>`).join('');
function minot(){
  const phases=B.panels.map(v=>$('minot-scope').value==='all'?v:v.varying);
  const phase=phases.find(v=>String(v.table)===$('phase').value);
  put('minot-summary',table(['Phase','Substrates','Median MAE','Network MAE','Ridge MAE','Network loss at 5','Ridge loss at 5','Network gain at 5'],phases.map(p=>[
    phaseNames[p.table]+minor('#'+p.table),p.groups,...['median','mlp','ridge'].map(k=>f(p.methods[k].mae.mean)),
    f(p.curves.mlp.mean[4]),f(p.curves.ridge.mean[4]),diff(p.paired[0].after5.mean,p.paired[0].after5.interval)
  ]))+'<p class="caption">Pre-AL is the first screen. AL1 to AL3 are later active learning phases. Each substrate counts once. The gain is ridge loss minus network loss. The simple median cannot rank conditions. In 31 of 93 cases all readings tie.</p>');
  const curves=Object.keys(methods).map(k=>phase.curves[k].mean);
  const max=Math.max(5,Math.ceil(Math.max(...curves.flat())/5)*5);
  const X=i=>55+i*158, Y=v=>270-v/max*238;
  let chart=`<div class="spark"><svg role="img" aria-label="Missed conversion in percentage points for five observations. See exact scores in the table." viewBox="0 0 736 320">`;
  for(let i=0;i<6;i++){
    const v=i*max/5;
    chart+=`<path d="M55 ${Y(v)} H687" stroke="#dee6e4"/><text x="42" y="${Y(v)+5}" text-anchor="end">${v}</text>`;
  }
  for(let i=0;i<5;i++) chart+=`<text x="${X(i)}" y="298" text-anchor="middle">${i<2?'Start':'Pick'} ${i+1}</text>`;
  curves.forEach((a,i)=>{
    const points=a.map((v,j)=>X(j)+','+Y(v)).join(' ');
    chart+=`<polyline points="${points}" fill="none" stroke="${colors[i]}" stroke-width="${i<2?3.6:2.2}" stroke-dasharray="${i<2?'none':i===2?'4 6':'9 5'}"/>`+
      a.map((v,j)=>`<circle cx="${X(j)}" cy="${Y(v)}" r="${i===1?6:i===2?3:4}" fill="${colors[i]}" stroke="white"><title>${Object.values(methods)[i]} · ${j+1} observations · ${f(v)}</title></circle>`).join('');
  });
  put('curve',chart+'</svg></div>'+legend(Object.values(methods).map((v,i)=>[v,colors[i]])));
  put('policies',table(['Method','Start 1','Start 2','Pick 3','Pick 4','Pick 5','Gain vs random'],Object.entries(methods).map(([k,label])=>{
    const v=phase.curves[k];return [label,...v.mean.map(x=>f(x)),k==='control'?'Reference':diff(v.vs_random.mean,v.vs_random.interval)];
  })));
  put('phasenote',`<p>${num(phase.rows)} wells, ${phase.groups} substrates, ${phase.informative} with variation. The two ridge models use the same regularization and split. Only the chemical representation changes. Equal curves can overlap.</p>`+
    table(['Prediction model','MAE and 95% interval','Loss at first choice','Loss after five'],Object.entries(phase.methods).map(([k,v])=>[methods[k]||'Median',f(v.mae.mean)+minor(bounds(v.mae.interval)),f(v.regret.mean)+minor(bounds(v.regret.interval)),k==='median'?'—':f(phase.curves[k].mean[4])]))+
    table(['Compared with ridge','MAE gain','First choice gain','Five choices gain'],phase.paired.map(v=>[methods[v.a],...['mae','regret','after5'].map(k=>diff(v[k].mean,v[k].interval))])));
}
$('phase').onchange=minot;$('minot-scope').onchange=minot;minot();
const e=B.example;
put('example',`<p>The first pre-AL substrate with varying results has ${e.count} choices. In the first replay, wells ${e.start.join(' and ')} give conversions of ${e.measured.join('% and ')}%. The best available conversion is ${e.best}%. The first two observations miss that by ${f(e.best-Math.max(...e.measured))} points.</p>`+
  table(['Fixed ranking','Third well','Predicted %','Measured %','Loss after three','Loss after five'],Object.entries(e.methods).map(([k,v])=>[methods[k],v.first.join(', '),f(v.estimated),v.measured.join(', '),f(v.curve[2]),f(v.curve[4])]))+
  '<p>Well numbers refer to the recorded order for this substrate. The methods may assign very different values to the same well and still choose it first. The main score averages all 20 starts for each substrate.</p>');

put('family',table(['Compared tasks','Tasks','Tables','Ahead of control','Ahead of other','Ahead of both','Ahead of control only*'],X.families.map(x=>[cap(x.family),x.tasks,x.tables,x.ahead_control,x.ahead_other,x.ahead_both,x.ahead_control_behind_other]).concat([['Total',stage.length,X.main.tables,stage.filter(x=>x.versus_control==='ahead').length,stage.filter(x=>x.versus_other==='ahead').length,stage.filter(both).length,stage.filter(lost).length]]))+
  '<p class="caption">* Counts the cases where the second model beats the main model. One additional task beats the control but ties or changes direction against the second model. Tables may appear in multiple families. The summary excludes Limited and Check first. The explorer below retains them.</p>');
$('group').innerHTML='<option value="">All families</option>'+[...new Set(M.map(x=>x.family))].sort().map(v=>`<option value="${v}">${cap(v)}</option>`).join('');
const fmtGain=(v,b)=>f(v,4)+(b?' ['+b.map(a=>f(a,4)).join(', ')+']':' · Interval withheld');
function matrix(){
  const q=$('query').value.toLowerCase().trim(),stage=$('stage').value,family=$('group').value,kind=$('result').value;
  const rows=M.filter(x=>(!$('batch').value||x.batch===$('batch').value)&&(!q||[x.id,x.task,x.primary,x.dataset,x.other,x.family].join(' ').toLowerCase().includes(q))&&(!stage||x.stage===stage)&&(!family||x.family===family)&&(!kind||({both,lost,mixed:t=>t.versus_other==='mixed'})[kind](x)));
  $('count').textContent=rows.length+' / '+M.length+' tasks';
  const tag=t=>badge(cap(t),t==='ahead'?'positive':t==='behind'?'negative':'');
  put('matrix',rows.length?table(['Task and table','Status','Main and second model','Vs control','Vs second','Scores'],rows.map(x=>[
    `<a href="../s3/index.html#${encodeURIComponent(x.id)}">#${escapeText(x.number)} · ${escapeText(x.task)}</a>`+minor(escapeText(x.dataset))+minor(cap(x.family)+' · '+x.batch),
    badge(x.stage),escapeText(x.primary)+minor('vs '+escapeText(x.other))+minor('Control · '+escapeText(x.control)),tag(x.versus_control),tag(x.versus_other),
    `<details><summary>${x.endpoints.length} result${x.endpoints.length===1?'':'s'}</summary>`+x.endpoints.map(s=>`<p><b>${escapeText(s.name)}</b> (${escapeText(x.unit)}, ${x.better.toLowerCase()} is better)<br>Main ${f(s.primary,4)} · Control ${f(s.control,4)} · Second ${f(s.other,4)}<br>Gain over control ${fmtGain(s.control_gain,s.control_interval)}<br>Gain over second ${fmtGain(s.gain,s.interval)}${minor(num(s.test)+' test or pool · '+num(s.groups)+' groups · '+(s.repeat_equal?'Same scores on repeat':'Scores changed, same ordering'))}</p>`).join('')+'</details>']),[0,2,5]):'<p>No tasks match those filters.</p>');
}
for(const id of ['stage','group','result','query','batch']) $(id).oninput=matrix;
$('reset').onclick=()=>{for(const id of ['stage','group','result','query','batch'])$(id).value='';matrix()};matrix();
put('run-summary',`<p>Across ${X.summary.scores} S3 scores, ${X.summary.exact_scores} repeated all three values exactly. Rankings held on every repeat. Changing the training seed affected ${X.summary.changed_control} of ${X.summary.seed_checks} rankings against the control and ${X.summary.changed_alternative} against the alternative. The 30 new follow-ups used every eligible test example. The center check also ran twice on all 1,924 SynEPD annotations.</p><p>All ${num(A.source.exact_id_and_target_matches)} HiTEA source identifiers and targets matched. ${A.source.excluded_rows} rows lacked recorded reactants. We ranked ${num(A.ranking_panel_rows)} eligible observations in ${D.groups_with_panels} connected groups. ${A.panels-A.ranking_panels_at_least_5_candidates} small panels contribute to prediction only.</p>
<p>In the original S4 study, ${D.ledger.length} run records cover ${num(sum(D.ledger.filter(r=>r.model!=='median').map(r=>r.n_trials)))} fitted models and ${D.ledger.filter(r=>r.model==='median').length} constant controls. Only validation performance determined the selected configuration. The follow-up adds 80 fixed ridge fits with no new model selection. We kept all five test folds, all three training seeds for the forest and Chemprop, and a separate record for every failed input.</p>
<p>We loaded all 60 Chemprop checkpoints on CPU and checked 472,248 individual predictions against the original run. The largest absolute difference was ${f(Math.max(...D.replay.records.map(x=>x.max_difference)),5)} points. The replay allows less than 0.01 point per prediction and validation score.</p>
<p>Minot includes ${num(B.screening-B.failed)} of ${num(B.screening)} screening wells. ${B.failed} failed chemical parsing and ${num(B.literature)} literature records were outside the screen. All ${sum(B.panels.map(x=>x.replayed_checkpoints))} saved neural models and corresponding ridge fits were checked against S3. We converted S3 neural predictions from fractions to percentage points.</p>
<aside>Review cards are ready for ${A.panels} HiTEA panels. The plan calls for an independent random sample of 200 and a separate set of 60 with conditions that look identical after simplification. No human sign-off is recorded. Unmeasured alternatives and hidden links between experiments remain unknown.</aside>`);
put('ledger',table(['Setting','Test fold or source','Model','Train','Validation','Test','Trials','Configuration','Validation MAE','Seeds'],D.ledger.map(t=>[
  cap(t.job),t.job==='bh'?D.bh[t.fold].source:t.fold,names[t.model],num(t.training),num(t.validation_rows),num(t.test),t.n_trials,t.config.join(' / ')||'—',f(t.validation),t.seeds.join(', ')
])));
put('provenance',`<p>Source preparation only. <a href="${A.source.upstream_url}">Original HiTEA CSV</a></p>`+
  table(['Original field','Nonempty records'],A.source_context_fields.map(k=>[k,num(A.source_context_field_nonempty[k]||0)]))+
  '<h3>SHA-256 file checks</h3>'+Object.entries(D.inputs).map(([k,v])=>`<p>${cap(k)}<br><code>${v}</code></p>`).join('')+
  '<p>'+Object.entries(D.versions).map(([k,v])=>k+' '+v).join(' · ')+'</p>');
const sections=[...document.querySelectorAll('main section')];
function onScroll(){
  const id=sections.filter(s=>s.getBoundingClientRect().top<110).at(-1)?.id||'summary';
  for(const el of document.querySelectorAll('.bar a'))el.classList.toggle('on',el.hash==='#'+id);
}
window.addEventListener('scroll',onScroll,{passive:true});onScroll();

function subsets(){
  const entries=R.sensitivity.filter(r=>r.model===$('panel-model').value);
  put('subset',table(['Panels','Count','Flat loss at 1','Source loss at 1','Gain','Better','Tied','Worse'],entries.map(r=>[r.subset,r.panels,f(r.flat),f(r.source),signed(r.gain),r.better,r.tied,r.worse]))+
    '<p>Better means lower loss with source fields, after averaging scores over seeds. Ties allow a difference of one millionth of a point. Folds, wavelength and parsing are separate ways to view the same panels. These checks were added after fitting.</p>');
}
$('panel-model').onchange=subsets;subsets();

put('recipes','<p>The S3 ranking task combines identical recipes by averaging their readings, omits flat and singleton panels and resolves tied predictions in recipe order. We reran that scorer and matched all four phases. The five-observation study follows the S3 sequential experiment and treats each well as an available observation. For fixed predictions we average ties. All scores below are loss at the first choice.</p>'+
  table(['Phase','Wells','Recipes','S3 panels','S3 network','S3 ridge','S4 network, all','S4 ridge, all'],B.panels.map(p=>{
    const r=p.recipe_check;
    return [phaseNames[p.table],num(r.wells),num(r.unique),r.scored,f(r.network),f(r.ridge),f(p.methods.mlp.regret.mean),f(p.methods.ridge.regret.mean)];
  })));
