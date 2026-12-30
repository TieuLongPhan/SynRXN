"use strict";
const rows = window.S3.map(r=>({...r,records:window.S3Extra.originalRecords[r.id]}))
  .concat(window.S3Extra.added).sort((a,b)=>parseInt(a.id)-parseInt(b.id)||a.id.localeCompare(b.id));
const el = id => document.getElementById(id);
const safe = value => String(value ?? "").replace(/[&<>"']/g, c =>
  ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
const fmt = n => n == null ? "—" : Number(n).toLocaleString("en-US",{maximumFractionDigits:4});
const tag = s => '<span class="tag '+s.split(" ")[0].toLowerCase()+'">'+safe(s)+'</span>';
const arrow = r => r.better === "Higher" ? " ↑" : " ↓";
function precision(r){
  const n=r.scores.filter(s=>s.paired?.replicates).length;
  if(!r.scores.length || r.scores.some(s=>!s.paired))return "Unchecked";
  return !n?"All withheld":n===r.scores.length?"All available":"Partial";
}
function repeatState(r){
  if(!r.scores.length||r.scores.some(s=>!s.replication))return "Pending";
  if(r.scores.some(s=>s.replication.changed_order.length))return "Ranking changed";
  if(r.scores.every(s=>s.replication.equal_scores))return "Same scores";
  return "Scores changed, same ranking";
}
function field(r,k){
  if(k==="vsOther"){
    if(!r.scores.length)return "Pending";
    const signs=new Set(r.scores.map(s=>Math.sign(s.paired.alternative.gain)));
    return signs.size>1||signs.has(0)?"Mixed or tied":signs.has(1)?"Ahead":"Behind";
  }
  if(k==="batch")return r.batch?"Added 30":"Original 63";
  if(k==="precision")return precision(r);
  if(k==="repeatState")return repeatState(r);
  if(k==="gap")return r.gap[0];
  return r[k];
}
const filters = {batch:"Both batches",task:"All task types",stage:"All statuses",outcome:"Against control",vsOther:"Against alternative",family:"All families",gap:"All pilot changes",precision:"Interval coverage",repeatState:"All repeat checks"};
let visible = [], active = "";
const totals = [
  ["Keep evaluations", r => true],
  ["Main comparisons", r => r.stage === "Compared"],
  ["Limited evidence", r => r.stage === "Limited"],
  ["Check first", r => r.stage === "Check first"],
  ["Pending", r => r.stage === "Pending"],
  ["Behind control¹", r => r.outcome === "Behind"]
];
function summary(r, field) {
  if (!r.scores.length) return "—";
  if (r.scores.length === 1) return fmt(r.scores[0][field]);
  if (r.id === "13-yield_conversion") return fmt(r.scores.reduce((a,b)=>a+b[field],0)/r.scores.length)+"<small>8 cohorts</small>";
  return r.scores.length+"<small>separate results</small>";
}
function contrast(d){
  const interval=d.interval;
  return fmt(d.gain)+"<small>"+(interval?"["+interval.map(fmt).join(", ")+"]":"Interval withheld")+"</small>";
}
function uncertainty(r){
  const body=r.scores.filter(s=>s.paired).map(s=>{
    const e=s.paired;
    const reason=e.replicates?fmt(e.replicates)+" draws":e.groups<10?"Fewer than ten groups":"At least one cohort lacks enough groups or valid draws";
    return "<tr><td>"+safe(s.label)+"<small>"+safe(e.basis)+"</small></td><td>"+fmt(e.groups)+" × "+safe(e.grouping)+
      "<small>"+fmt(e.items)+" scoring units · "+reason+"</small></td><td class='num'>"+contrast(e.control)+"</td><td class='num'>"+contrast(e.alternative)+"</td></tr>";
  }).join("");
  return body?"<p>Primary model gain and 95% interval · Positive favors the primary model</p><table><thead><tr><th>Score checked against</th><th>Groups sampled</th><th class='num'>vs control</th><th class='num'>vs other method</th></tr></thead><tbody>"+body+"</tbody></table>":"";
}
function seedState(s){
  if(!s.seeds)return "";
  const signs=new Set(Object.entries(s.seeds.models).map(([k,x])=>Math.sign(x-(s.seeds.controls?.[k]??s.control))));
  return signs.size>1?"Ordering varies across seeds":signs.has(Math.sign(s.model-s.control))?"Same ordering":"All seeds differ from original ordering";
}
function alternativeChanges(s){
  if(!s.seeds)return [];
  return Object.entries(s.seeds.models).filter(([key,value])=>
    Math.sign(value-s.seeds.alternatives[key])!==Math.sign(s.model-s.alt)).map(([key])=>key);
}
function stability(r){
  const entries=r.scores.filter(s=>s.replication);
  const repeats=entries.map(s=>{
    const rep=s.replication;
    const order=rep.changed_order.map(x=>x==="alt"?"other method":"control").join(" and ");
    const state=rep.equal_scores?"Same scores":order?"Changed vs "+order:"Same ordering";
    const files=rep.all_files_equal?"Identical recorded outputs":"Recorded outputs differ";
    return "<tr><td>"+safe(s.label)+"<small>"+safe(rep.population)+"</small></td>"+
      rep.repeat.map(x=>"<td class='num'>"+fmt(x)+"</td>").join("")+
      "<td>"+safe(state)+"<small>"+files+"</small></td></tr>";
  }).join("");
  const seeds=r.scores.filter(s=>s.seeds).map(s=>{
    const grid=s.seeds;
    const changes=alternativeChanges(s);
    return "<tr><td>"+safe(s.label)+"<small>"+(grid.original_fits?"Original fits":"Additional fits")+" · "+seedState(s)+" against control</small><small>"+
      (changes.length?"Ordering against alternative changed at seeds "+changes.join(", "):"Same ordering against alternative")+"</small></td>"+["17","29","43"].map(k=>
      "<td class='num'>"+fmt(grid.models[k])+"<small>Control "+fmt(grid.controls?.[k]??s.control)+"<br>Other "+fmt(grid.alternatives[k])+"</small></td>").join("")+
      "<td class='num'>"+fmt(s.control)+"</td></tr>";
  }).join("");
  const g=r.scores[0]?.geometry;
  const geometry=g?"<p>Atom matching sensitivity · Allowing permutations that preserve estimated bonds at both endpoints changed "+
    fmt(g.changed[0])+" of "+fmt(g.rows)+" midpoint errors. Mean error moved from "+fmt(g.ordered[0])+" to "+
    fmt(g.sensitivity[0])+" Å. Estimated bonds cannot establish chemical equivalence. The ordered score remains primary.</p>":"";
  return (repeats?"<p>Fresh run · Same settings</p><table><thead><tr><th>Matched population</th><th class='num'>Primary</th><th class='num'>Control</th><th class='num'>Other</th><th>Repeat check</th></tr></thead><tbody>"+repeats+"</tbody></table>":"")+
    (seeds?"<p>Training seeds · Fixed test population</p><table><thead><tr><th>Endpoint</th><th class='num'>Seed 17</th><th class='num'>Seed 29</th><th class='num'>Seed 43</th><th class='num'>Original control</th></tr></thead><tbody>"+seeds+"</tbody></table>":"")+geometry;
}
function secondary(r){
  const e=r.details[0]?.evidence;
  if(!e||!r.batch)return "";
  const items=[];
  let title="",explain="";
  if(r.batch==="mapping9"){
    title="Mapping coverage and agreement in the proposal";
    explain="The comparison above uses the same set of inputs for all three methods. The planned valid-only percentage below can use different denominators.";
    const arms=["model","control","alt"].map(k=>e.diagnostics[0][k]);
    for(const [k,name] of [["coverage_rows","Valid outputs · all source rows (%)"],["coverage_inputs","Valid outputs · distinct inputs (%)"],
                           ["valid_comparable","Valid inputs with a comparable reference"],["matched","Correct heavy-atom maps"],
                           ["agreement_if_valid","Agreement among valid comparable predictions (%)"]])
      items.push([name,arms.map(x=>x[k])]);
    const populations=e.reconciliation?.populations;
    if(populations?.recovered.inputs){
      items.push(["Hits on "+fmt(populations.common.inputs)+" inputs shared with the pilot",populations.common.hits]);
      items.push(["Hits on "+fmt(populations.recovered.inputs)+" additional verified inputs",populations.recovered.hits]);
    }
  }else if(r.batch==="balance3"){
    title="Reference match and balance";
    explain="Conservation checks the elements and total charge. A balanced answer can still differ from the recorded molecules.";
    const arms=["model","control","alt"].map(k=>e.metrics[k]);
    for(const [k,name] of [["exact","Exact answers"],["conserved_pct","Conserved elements and charge (%)"],["returned_pct","Returned an answer (%)"]])
      items.push([name,arms.map(x=>x[k])]);
  }else if(r.batch==="class16"){
    const cluster=r.task==="reaction_clustering";
    title=cluster?"Cluster quality by level":"Classification by level";
    explain=cluster?"Normalized mutual information measures shared information with the reference labels. Stability compares the resulting groups across seeds. Higher is better for both.":"Accuracy is the fraction of correct labels. Weighted F1 gives frequent labels more weight. Matthews correlation measures how closely the predictions track the labels. Higher is better for all three.";
    for(const [level,d] of Object.entries(e.metrics)){
      const fields=cluster?[["used_clusters","Groups used out of "+d.k],["nmi","Normalized mutual information"]]:
        [["accuracy","Accuracy"],["weighted_f1","Weighted F1"],["mcc","Matthews correlation"]];
      for(const [k,label] of fields)items.push([level+" · "+label,d.primary.map(x=>x[k])]);
      if(cluster&&d.stability_mean_pairwise_ari?.length)items.push([level+" · Stability",d.stability_mean_pairwise_ari]);
    }
  }else if(r.batch==="mech2"){
    title="Reference quality and arrow replay";
    explain="Exact and normalized refer to how the recorded mechanism replays. Every row in a group contributes, even if the method produced no usable answer.";
    for(const [level,d] of Object.entries(e.by_reference)){
      for(const [k,label] of [["top1_pct","Top 1"],["top5_pct","Top 5"],["event_f1_pct","Event F1"],["strict_replay_pct","Strict replay"],["prediction_coverage_pct","Coverage"]])
        items.push([level+" · "+fmt(d.rows)+" rows · "+label+" (%)",d[k]]);
    }
  }
  if(!items.length)return "";
  return '<p>'+safe(title)+'</p><small>'+safe(explain)+'</small><table><thead><tr><th>Measure</th><th class="num">Primary</th><th class="num">Control</th><th class="num">Alternative</th></tr></thead><tbody>'+
    items.map(([label,values])=>'<tr><td>'+safe(label)+'</td>'+values.map(v=>'<td class="num">'+fmt(v)+'</td>').join("")+'</tr>').join("")+'</tbody></table>';
}
function detail(r) {
  const p = r.pilot;
  const scores = r.scores.map(s=>'<tr><td>'+safe(s.label)+'</td><td>'+fmt(s.count)+'</td><td class="num">'+fmt(s.model)+'</td><td class="num">'+fmt(s.control)+'</td><td>'+safe(s.other)+'</td><td class="num">'+fmt(s.alt)+'</td></tr>').join("");
  const grid = scores ? '<table><thead><tr><th>Endpoint</th><th>Test / pool</th><th class="num">Primary</th><th class="num">Control</th><th>Other method</th><th class="num">Other score</th></tr></thead><tbody>'+scores+'</tbody></table>' : "";
  const before = Object.entries(p.scores).map(([k,v])=>safe(k)+" "+fmt(v)).join("<br>");
  const notes = r.notes.map(v=>"<li>"+safe(v)+"</li>").join("");
  const control = r.details[0]?.control || r.plan.control;
  const d=r.details[0]||{};
  const sizes=["<strong>"+fmt(r.records)+" source rows</strong>"];
  if(Array.isArray(d.train))sizes.push("Training rows by fold · "+d.train.map(fmt).join(" / "));
  else if(Number.isFinite(d.train)&&d.train>0)sizes.push(fmt(d.train)+" training");
  if(Number.isFinite(d.valid)&&d.valid>0)sizes.push(fmt(d.valid)+" validation");
  if(Number.isFinite(d.test))sizes.push(fmt(d.test)+" test or pool");
  if(Number.isFinite(d.excluded)&&d.excluded>0)sizes.push(fmt(d.excluded)+" outside the run");
  const split=typeof d.split==="string"?"<small>"+safe(d.split)+"</small>":"";
  return '<div class="details"><h3>'+safe(r.dataset)+'</h3>'+
    '<small>'+safe(r.id)+' · '+safe(r.status)+' · '+safe(r.family)+' · '+field(r,"batch")+'</small>'+
    '<div class="population">'+sizes.join(" · ")+split+'</div>'+
    '<div class="cards"><div>Proposed baseline<p>'+safe(r.baseline)+'</p><small>'+safe(r.protocol)+'</small></div>'+
    '<div>Historical pilot<p>'+safe(p.model)+'</p><small>'+before+'<br>Test or pool '+safe(p.test)+'</small></div>'+
    '<div>S3 comparison<p>'+safe(r.method)+'</p><small>'+safe(r.gap[1])+'</small><small>Control · '+safe(control)+'</small></div></div>'+
    '<p>'+safe(r.metric)+arrow(r)+' · '+safe(r.unit)+'</p>'+grid+secondary(r)+uncertainty(r)+stability(r)+
    '<ul><li>'+safe(r.rule)+'</li>'+notes+'</ul>'+
    '<details><summary>Inputs, pilot limitations and run evidence</summary>'+
    '<p>Inputs · '+safe(r.inputs)+'<br>Target · '+safe(r.targets)+'</p><p>Family guide · '+safe(r.plan.fit)+'</p>'+
    '<p>Pilot · '+safe(p.split)+' '+safe(p.limitations)+'</p><pre>'+safe(JSON.stringify({runs:r.details,audit:r.audit,checks:r.scores.map(s=>({paired:s.paired,replication:s.replication,seeds:s.seeds,geometry:s.geometry}))},null,2))+'</pre></details></div>';
}
function show() {
  const term = el("q").value.trim().toLowerCase();
  visible = rows.filter(r=>Object.keys(filters).every(k=>!el(k).value || field(r,k)===el(k).value) &&
    [r.number,r.id,r.dataset,r.task,r.name,r.method,r.pilot.model,r.metric,r.baseline].join(" ").toLowerCase().includes(term));
  el("count").textContent = visible.length+" of "+rows.length+" evaluations · "+visible.filter(r=>r.scores.length).length+" with comparisons and repeats · Select a row for details. ¹ Includes provisional runs.";
  el("rows").innerHTML = visible.map(r=>{
    const open = r.id === active;
    return '<tr class="line '+(open?"open":"")+'" data-id="'+safe(r.id)+'"><td>'+safe(r.number)+'</td><td><button aria-expanded="'+open+'">'+safe(r.name)+'</button><small>'+safe(r.dataset)+'</small></td>'+
      '<td class="small">'+safe(r.gap[0])+'</td><td>'+safe(r.method)+'<small>'+safe(r.metric)+arrow(r)+' · '+safe(r.unit)+'</small></td>'+
      '<td class="num">'+summary(r,"model")+'</td><td class="num">'+summary(r,"control")+'</td><td class="num">'+summary(r,"alt")+'</td><td>'+tag(r.outcome)+'</td><td>'+tag(r.stage)+'</td></tr>'+
      (open ? '<tr><td colspan="9" style="padding:0">'+detail(r)+'</td></tr>' : "");
  }).join("") || '<tr><td colspan="9">No matching evaluations. Reset the filters to see all 93.</td></tr>';
  document.querySelectorAll("#stats button").forEach((b,i)=>b.setAttribute("aria-pressed",
    visible.length === rows.filter(totals[i][1]).length && visible.every(totals[i][1])));
}
function reset(){
  active="";
  for(const k of ["q",...Object.keys(filters)]) el(k).value="";
  show();
}
const eligible=rows.filter(r=>r.status!=="Check first");
const compared=rows.filter(r=>r.stage==="Compared");
const endpoints=compared.flatMap(r=>r.scores);
const bands=endpoints.map(s=>s.paired?.control.interval).filter(Boolean);
const up=bands.filter(d=>d[0]>0).length,down=bands.filter(d=>d[1]<0).length;
el("certainty").textContent="The "+compared.length+" comparisons contain "+endpoints.length+
  " separate scores. Against the control, "+up+" intervals favor the primary model, "+down+" favor the control, "+
  (bands.length-up-down)+" include zero and "+(endpoints.length-bands.length)+" have no interval.";
const versus=compared.map(r=>field(r,"vsOther"));
el("alternative").textContent="Against the alternative model, the proposed method is ahead on every score for "+
  versus.filter(x=>x==="Ahead").length+" main evaluations, behind on "+versus.filter(x=>x==="Behind").length+
  " and mixed or tied on "+versus.filter(x=>x==="Mixed or tied").length+".";
const completed=rows.flatMap(r=>r.scores).filter(s=>s.replication);
const finished=rows.filter(r=>r.scores.length&&r.scores.every(s=>s.replication));
el("progress").textContent=finished.length+" of "+rows.length+" evaluations have both comparisons and repeats · "+
  finished.filter(r=>r.batch).length+" of 30 additions verified · "+completed.length+" separate scores";
if(completed.length){
  const changes=completed.filter(s=>s.replication.changed_order.length).length;
  el("repeat").textContent="Of "+completed.length+" scores repeated across all statuses, "+
    completed.filter(s=>s.replication.equal_scores).length+" matched exactly. The primary model’s ordering against at least one comparison method changed on "+changes+
    ". Each task shows the fresh scores and which records were checked.";
}
const seeded=rows.flatMap(r=>r.scores).filter(s=>s.seeds);
if(seeded.length){
  const varied=seeded.filter(s=>seedState(s)!=="Same ordering").length;
  el("seed").textContent="Seed checks cover "+seeded.length+" scores with seeds 17, 29 and 43. For at least one seed, the original ordering changed on "+
    varied+" scores against the control and "+seeded.filter(s=>alternativeChanges(s).length).length+" against the alternative.";
}
const count=(set,x)=>set.filter(r=>r.outcome===x).length;
const gaps=eligible.filter(r=>r.gap[0].startsWith("Different")).length;
el("change").textContent="Of "+eligible.length+" proposed or external evaluations, "+gaps+
  " used different features, models or selection rules in the pilot. Across "+compared.length+
  " complete comparisons, the planned method beat the control on every reported endpoint in "+
  count(compared,"Ahead")+", trailed in "+count(compared,"Behind")+" and had mixed results or ties in "+
  count(compared,"Mixed or tied")+".";
const yieldNames={13:"13 · BH screens",15:"15 · USPTO",53:"53–56 · Minot",58:"58 · Cernak"};
for(const [n,title] of Object.entries(yieldNames)){
  const r=rows.find(t=>t.id===n+"-yield_conversion");
  if(!r?.scores.length)continue;
  const pilot=Object.values(r.pilot.scores)[0];
  const average=key=>r.scores.reduce((s,row)=>s+row[key],0)/r.scores.length;
  const tr=document.createElement("tr");
  tr.innerHTML="<td><button>"+title+"</button></td>"+[r.details[0].test,pilot,average("model"),
    r.scores.every(row=>row.alt!=null)?average("alt"):null,average("control")].map(v=>
      '<td class="num">'+fmt(v)+'</td>').join("")+"<td>"+tag(average("model")<pilot?"Ahead":"Behind")+"</td>";
  tr.querySelector("button").onclick=()=>{reset();el("q").value=r.id;active=r.id;show();el("filters").scrollIntoView();};
  el("yields").appendChild(tr);
}
for(const [k,name] of Object.entries(filters)){
  el(k).add(new Option(name,""));
  for(const value of [...new Set(rows.map(r=>field(r,k)))].sort()){
    const label=k==="vsOther"?"Alternative · "+value:k==="outcome"?"Control · "+value:value;
    el(k).add(new Option(label,value));
  }
  el(k).onchange=show;
}
for(const name of [...new Set(rows.map(r=>r.family))].sort()){
  const group=rows.filter(r=>r.family===name);
  const qualified=group.filter(r=>r.stage==="Compared");
  const tr=document.createElement("tr");
  tr.innerHTML="<td><button>"+safe(name)+"</button></td>"+[
    group.length,qualified.length,group.filter(r=>r.stage==="Limited").length,
    group.filter(r=>r.stage==="Check first").length,group.filter(r=>r.stage==="Pending").length,
    qualified.flatMap(r=>r.scores).length
  ].map(v=>"<td>"+v+"</td>").join("");
  tr.querySelector("button").onclick=()=>{reset();el("family").value=name;show();el("filters").scrollIntoView();};
  el("families").appendChild(tr);
}
el("q").oninput=show;
el("reset").onclick=reset;
el("stats").innerHTML=totals.map(([label,test])=>"<button><strong>"+rows.filter(test).length+"</strong>"+label+"</button>").join("");
document.querySelectorAll("#stats button").forEach((b,i)=>b.onclick=()=>{
  reset();
  if(i>0&&i<5)el("stage").value=["","Compared","Limited","Check first","Pending"][i];
  if(i===5)el("outcome").value="Behind";
  show();
});
el("rows").onclick=e=>{
  const row=e.target.closest("tr.line");
  if(!row)return;
  active=active===row.dataset.id?"":row.dataset.id;
  show();
  document.querySelector('tr[data-id="'+row.dataset.id+'"] button').focus({preventScroll:true});
};
el("download").onclick=()=>{
  const data = [["id","dataset","proposal_status","stage","pilot_method","pilot_scores","plan","primary","endpoint","unit","direction","score","control_method","control","alternative","alternative_score","test_or_pool","group_unit","groups","scored_items","draws","gain_vs_control","low_vs_control","high_vs_control","gain_vs_other","low_vs_other","high_vs_other","checked_against","repeat_primary","repeat_control","repeat_other","equal_scores","equal_outputs","changed_order","seed_comparison","seed_basis","primary_17","primary_29","primary_43","other_17","other_29","other_43","notes","source_records","batch","task_type","family","protocol","rule"]];
  data[0].push("control_17","control_29","control_43");
  for(const r of visible) for(const s of r.scores.length?r.scores:[{}]){
    const e=s.paired;
    data.push([r.id,r.dataset,r.status,r.stage,r.pilot.model,JSON.stringify(r.pilot.scores),r.baseline,r.method,s.label,r.unit,r.better,s.model,r.details[0]?.control??r.plan.control,s.control,s.other,s.alt,s.count,e?.grouping,e?.groups,e?.items,e?.replicates,e?.control.gain,...(e?.control.interval??["",""]),e?.alternative.gain,...(e?.alternative.interval??["",""]),e?.basis,...(s.replication?.repeat??["","",""]),s.replication?.equal_scores,s.replication?.all_files_equal,s.replication?.changed_order.join(","),seedState(s),s.seeds?(s.seeds.original_fits?"Original fits":"Additional fits"):"",
      ...["17","29","43"].map(k=>s.seeds?.models[k]),...["17","29","43"].map(k=>s.seeds?.alternatives[k]),r.notes.join(" "),r.records,field(r,"batch"),r.task,r.family,r.protocol,r.rule,
      ...["17","29","43"].map(k=>s.seeds?(s.seeds.controls?.[k]??s.control):"")]);
  }
  const csv=data.map(v=>v.map(s=>'"'+String(s??"").replaceAll('"','""')+'"').join(",")).join("\r\n");
  const url=URL.createObjectURL(new Blob(["\uFEFF"+csv],{type:"text/csv;charset=utf-8"}));
  const a=document.createElement("a");
  a.href=url;
  a.download="SynRXN-S3.csv";
  a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
};
function openLinkedEvaluation(){
  const target=rows.find(r=>encodeURIComponent(r.id)===location.hash.slice(1));
  if(!target)return;
  reset();
  el("q").value=active=target.id;
  show();
  el("filters").scrollIntoView();
}
show();
openLinkedEvaluation();
window.addEventListener("hashchange",openLinkedEvaluation);
