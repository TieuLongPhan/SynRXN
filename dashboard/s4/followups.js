"use strict";
(()=>{
  const {views,balance,maps,mechanisms}=X.studies;
  const main=X.main;
  const card=(label,value,description)=>'<div><h3>'+label+'</h3><b class="big">'+value+'</b><p>'+description+'</p></div>';
  put("main-summary",[
    card("Ahead of the control",main.ahead_control+" / "+main.tasks,"The proposed model wins against a simple reference such as the most common label."),
    card("Ahead of both",main.both+" / "+main.tasks,"These proposed models also outperform the alternative on every reported score."),
    card("Conclusion reversed",main.reversals.length+" / "+main.tasks,"The primary method beats the control but trails the alternative. One more evaluation ties the alternative.")
  ].join(""));
  function explore(batch,stageValue,result){
    $("reset").click();
    $("batch").value=batch;$("stage").value=stageValue;$("result").value=result;
    matrix();$("explorer").scrollIntoView();
  }
  $("see-reversals").onclick=()=>explore("","Compared","lost");
  $("see-added").onclick=()=>explore("Added 30","","");
  const method=(i)=>["Edit template","Frequent pattern","Local environment"][i];
  const rate=(h,n)=>f(100*h/n)+"%"+minor(num(h)+" / "+num(n));
  const effect=(v,ci,d=2)=>'<strong class="'+(ci?.[0]>0?"positive":ci?.[1]<0?"negative":"")+'">'+
    (v>0?"+":"")+f(v,d)+'</strong>'+minor(ci?"["+ci.map(k=>f(k,d)).join(", ")+"]":"No interval");
  const evidence=(k)=>'<div class="downloads"><a href="expanded/'+k+'.md">Method and findings</a><a href="expanded/'+k+'.json" download>Detailed results</a></div>';
  const [syn,mc]=mechanisms.rows;
  const res=syn.restricted,thin=syn.size_control,adjusted=thin.restricted_minus_random;
  const net=syn.counts.top1[0]-res.counts.top1[0],related=res.strata.find(s=>s.previously_related);
  const bars=(label,h)=>'<div class="path-bar"><span>'+label+'</span><div><i style="width:'+(h/syn.test*100)+'%"></i></div><b>'+f(100*h/syn.test)+'%</b></div>';
  const strata=res.strata.map(g=>[g.previously_related?"Related center in training":"No related center in training",
    num(g.rows),rate(g.original.top1[0],g.rows),rate(g.restricted.top1[0],g.rows)]);
  put("study-paths",'<h3>Can a method predict electron moves for unfamiliar reaction centers?</h3>'+
    '<p>A reaction center is the part of a molecule where bonds change. We kept all 1,924 SynEPD test records in their original folds. In each fold we removed training examples linked to a test reaction by its reaction center or mechanism center.</p>'+
    '<div class="path-bars">'+bars("Original split",syn.counts.top1[0])+bars("Random removal · mean",thin.mean[0]*syn.test/100)+bars("Related centers removed",res.counts.top1[0])+'</div>'+
    '<p>The proposed method lost <b>'+f(-res.effect.gain[0])+' percentage points</b> in first-choice recovery. The net loss was '+net+' correct predictions, including '+(related.original.top1[0]-related.restricted.top1[0])+' among the '+related.rows+' test records that previously had related training examples.</p>'+
    '<p>We then removed random groups of training examples to match the smaller training sets. Removing related centers reduced recovery by <b>'+f(-adjusted.gain[0])+' points</b> compared with the mean of those three random runs.</p>'+
    table(["Method","Original","Random removal","Related centers removed","Change vs original","Change vs random"],
      [0,1,2].map(i=>[method(i),rate(syn.counts.top1[i],syn.test),f(thin.mean[i])+"%",rate(res.counts.top1[i],syn.test),
                      effect(res.effect.gain[i],res.effect.interval[i]),effect(adjusted.gain[i],adjusted.interval[i])]))+
    '<p class="caption">Changes are percentage points with 95% intervals from resampling 1,506 connected groups. The three sampled training sets stay fixed. Other differences in training composition may contribute.</p>'+
    '<details><summary>Which reactions changed? Inspect groups and training counts</summary>'+
      table(["Original exposure","Test rows","Original recovery","After removal"],strata,[0])+
      table(["Fold","Test","Original training","Remaining training","Removed"],res.folds.map(v=>[v.fold+1,...[v.test,v.original_train,v.restricted_train,v.removed].map(num)]))+
      table(["Random seed","Edit template","Frequent pattern","Local environment","Test records with related training"],
        thin.runs.map(r=>[r.seed,...r.counts.top1.map(n=>rate(n,syn.test)),num(r.related)]))+
      '<p>Both restricted runs produced identical predictions for all three methods. Each random run matches the remaining training row count and the distribution of endpoint group sizes within each fold. Center identifiers only determine which rows are eligible for training and how we group the analysis.</p></details>'+
    '<h3>Can replay catch bad first guesses?</h3><p>We inspected up to five predictions in order and selected the first one that passed the recorded chemical replay checks. A valid path can still differ from the source answer. The final column shows how often any of the five matched.</p>'+
    table(["Table and method","First guess","First valid path","Gain in points · 95% interval","Any of five"],
      [syn,mc].flatMap(t=>[0,1,2].map(i=>["#"+t.number+" · "+method(i)+minor(t.number===10?"SynEPD":"M-CSA · Check first"),
        rate(t.counts.top1[i],t.test),rate(t.counts.screened[i],t.test),effect(t.screening.gain[i],t.screening.interval[i]),rate(t.counts.top5[i],t.test)])))+
    '<p class="caption">This retrospective check uses the replay policy recorded with each reference. It measures agreement with an annotation. M-CSA has 78 eligible proposals out of 278 and stays diagnostic.</p>'+evidence("mechanisms"));
  const viewRows=views.pairs.map(p=>["#"+p.balanced+" / "+p.unbalanced+" · "+escapeText(p.dataset)+minor(p.stage==="Compared"?"Main pair":"Diagnostic · Check first"),
    num(p.test)+minor(num(p.groups)+" groups"),...[p.classification,p.clustering].map(v=>effect(v.delta,v.interval,5)),
    p.same_direction?"Same":"Opposite"]);
  put("study-views",'<h3>Does balancing the reaction equation help both tasks?</h3>'+
    '<p>Each pair contains the same test reactions and labels in two representations. Classification learns from labels. Clustering groups reactions without seeing those labels. Positive changes favor the balanced representation.</p>'+
    table(["Balanced / unbalanced","Test rows","Change in macro F1","Change in adjusted Rand index","Direction"],viewRows,[0])+
    '<p>Both main pairs improved on clustering. Template classification fell slightly. The USPTO-50K classification interval includes zero. The signs of all six differences persisted at seeds 17, 29, 42 and 43.</p>'+
    '<p class="caption">Macro F1 gives each class equal weight. The adjusted Rand index compares cluster assignments with labels after accounting for chance. Interpret the changes separately. Intervals resample matched reaction groups 2,000 times.</p>'+
    '<details><summary>Original scores for each matched pair</summary>'+
    table(["Pair","Measure","Balanced","Unbalanced","Change at seeds 17 / 29 / 42 / 43"],
      views.pairs.flatMap(p=>[p.classification,p.clustering].map(v=>["#"+p.balanced+" / "+p.unbalanced,v.metric,
        f(v.balanced,5),f(v.unbalanced,5),[17,29,42,43].map(k=>f(v.seed_deltas[k],5)).join(" / ")])))+'</details>'+
    '<h3>How stable are the individual label levels?</h3><p>ECReact and SynTemp have three levels each. The main model beat the alternative at every seed for 11 of 12 scores. The first ECReact clustering level reversed at seeds 29 and 43.</p>'+
    table(["Dataset and level","Measure","Main","Alternative","Difference","Lead at all seeds"],
      views.levels.map(v=>[escapeText(v.dataset)+" · "+escapeText(v.level),v.metric,f(v.model,5),f(v.alternative,5),f(v.delta,5),v.stable?"Yes":"No"]))+
      evidence("views"));
  const labels={exact:"Exact molecules",halide:"Allow hydrogen halide forms",conservation:"Elements and charge only"};
  put("study-balance",'<h3>Does the same method win when the scoring rule changes?</h3>'+
    '<p>The S3 score requires the exact completed equation. We also checked an alternative that accepts equivalent hydrogen halide forms, then a weaker test that checks only elements and net charge. Each method faces the same rule on the same equations.</p>'+
    table(["Source","Rule","SynRBL","Unchanged","Training edit","SynRBL lead in points · 95% interval"],
      balance.tables.flatMap(t=>Object.entries(labels).map(([k,label])=>{
        const v=t.first[k];return ["#"+t.number+minor(num(t.test)+" inputs"),label,
          ...v.scores.map(x=>f(x,3)+"%"),effect(v.gain,v.interval,3)];
      })),[1])+
    '<p><b>Table 91 changed leaders.</b> The training edit led by 51.416 points on exact matches. Accepting separate ions for forms such as HCl credited 3,218 additional SynRBL answers. The gap fell to 2.144 points. Under conservation alone SynRBL led by one equation, with an interval that includes a tie.</p>'+
    '<aside>Conserving atoms and charge cannot establish that the right molecules were recovered. The exact S3 score stays unchanged.</aside>'+
    '<p class="caption">The table uses first-run predictions. Two table 92 answers changed in the repeat. Both runs still had 2,317 exact SynRBL matches and the same leader.</p>'+evidence("balance"));
  const rules={distinct:"Distinct inputs · S3",valid:"Each method’s valid inputs",common_valid:"Valid for every method",
    rows_any:"Weight repeated inputs by row count",rows:"Each source row",valid_rows:"Each method’s valid rows"};
  put("study-maps",'<div class="toolbar"><h3>Does the ranking depend on how inputs count?</h3><label>Rule <select id="map-rule">'+
    Object.entries(rules).map(([k,v])=>'<option value="'+k+'">'+v+'</option>').join("")+'</select></label></div>'+
    '<p>RXNMapper led on every table under all six rules, followed by neighbor assignment and the element-order control. These results measure agreement with recorded heavy-atom maps. They cannot establish that a reference is chemically correct.</p>'+
    '<p id="map-definition"></p><div id="map-data"></div>'+
    '<p>Counting only valid predictions raised RXNMapper agreement by at most 1.03 percentage points, on BRENDA. Counting individual source rows instead of distinct inputs moved it by at most 0.65 points, on EHreact.</p>'+
    '<p class="caption">Each percentage shows matches over the applicable inputs. The last column compares RXNMapper to neighbor assignment. FlowER keeps two diagnostic labels because of hydrogen handling. USPTO3k remains limited because mapper flags influenced reference selection.</p>'+evidence("maps"));
  function mapping(){
    const k=$("map-rule").value;
    $("map-definition").textContent=maps.definitions[k];
    put("map-data",table(["Table and status","RXNMapper","Control","Neighbor assignment","Lead in points · 95% interval"],
      maps.rows.map(t=>{
        const v=t.scenarios[k];
        return ["#"+t.number+" · "+escapeText(t.dataset)+minor(t.stage),...v.scores.map((score,i)=>f(score)+"%"+minor(num(v.hits[i])+" / "+num(v.denominators[i]))),
          effect(v.margin[1],v.margin_ci[1])];
      }),[0]));
  }
  $("map-rule").onchange=mapping;mapping();
  const controls=document.querySelectorAll("#chooser button");
  function choose(id){
    controls.forEach(b=>{
      const on=b.dataset.test===id;
      b.setAttribute("aria-pressed",String(on));
      $("study-"+b.dataset.test).hidden=!on;
    });
  }
  controls.forEach(b=>b.onclick=()=>choose(b.dataset.test));
  choose("paths");
})();
