"""Build the S4 paper figure, two-page research brief, CSV and LaTeX from verified results."""
from pathlib import Path
import csv
import hashlib
import json
import math
import sys

from evidence_s4 import require

HERE=Path(__file__).resolve().parent
NAMES={"forest":"Random forest","knn":"Neighbors","ridge":"Ridge","mpnn":"Chemprop"}
INK="#102E36"
TEAL="#00685A"
RUST="#A6431A"
MUTED="#435F67"
LIGHT="#D9E3E1"
PALE="#EFF6F3"
W=595
H=842
X=38
WIDTH=W-2*X


def read(path,prefix):
    content=(HERE/path).read_text()
    require(content.startswith(prefix),"Unexpected script")
    return json.loads(content[len(prefix):].rstrip(";\n"))


def load():
    d=read("data.js","window.S4 = ")
    follow=read("split-data.js","window.SPLIT = ")
    require(hashlib.sha256((HERE/"data.js").read_bytes()).hexdigest()==follow["source"],"Stale split follow-up")
    require(len(follow["predictions"])==10 and len(follow["comparisons"])==12,"Expected all ten fold files")
    tuned={r["model"]:r for r in follow["comparisons"] if r["kind"]=="tuned"}
    fixed=[r for r in follow["comparisons"] if r["kind"]=="fixed"]
    require(set(tuned)==set(NAMES) and len(tuned)==4 and len(fixed)==8,"Split comparison scope")
    require([r["config"] for r in fixed]==[[a,b] for a in (.1,1.,10.,100.) for b in (.5,1.)],"Ridge grid")
    data={(r["job"],r["model"]):r for r in d["results"]["records"]}
    median=data["row","median"]["component_mae"]
    require(median==data["source","median"]["component_mae"],"Review control scores")
    for r in follow["comparisons"]:
        require(r["higher"]+r["tied"]+r["lower"]==follow["groups"]==285,"Group coverage")
        require(math.isclose(r["grouped"]-r["row"],r["gap"]),"Incorrect gap")
        require(math.isclose(sum(r["interval"])/2,r["gap"]),"Incorrect interval")
        require(r["leave_one_out"][0]<=r["gap"]<=r["leave_one_out"][1],"Omission range")
    for m,r in tuned.items():
        for k,j in [("row","row"),("source","grouped")]:
            require(math.isclose(data[k,m]["component_mae"],r[j]),"Wrong tuned score")
        require(r["row"]<median<=r["grouped"],"Review split conclusion")
    require(min(r["gap"] for r in fixed)>0,"Review fixed settings")
    require(follow["rows"]==39354 and follow["valid"]==37957,"Check coverage")
    return d,follow,tuned,fixed,median


def csv_records(follow):
    for r in follow["comparisons"]:
        yield dict(method=NAMES[r["model"]],setting=r["kind"],penalty=(r["config"] or [""])[0],
                   context_weight=(r["config"] or [""])[-1],random_row_mae=r["row"],grouped_mae=r["grouped"],
                   increase=r["gap"],simultaneous_low=r["interval"][0],simultaneous_high=r["interval"][1],
                   groups_higher=r["higher"],groups_tied=r["tied"],groups_lower=r["lower"],
                   omit_one_min=r["leave_one_out"][0],omit_one_max=r["leave_one_out"][1],
                   readable_only_increase=r["valid_gap"],record_weighted_increase=r["per_record_gap"])


def check_csv(follow):
    with (HERE/"split-comparisons.csv").open(newline="") as stream:
        for observed,expected in zip(csv.DictReader(stream),csv_records(follow),strict=True):
            require(observed=={k:str(v) for k,v in expected.items()},"Split CSV differs from verified data")


def setup():
    import reportlab
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    root=Path(reportlab.__file__).parent/"fonts"
    for name,file in [("Text","Vera.ttf"),("Bold","VeraBd.ttf")]:
        pdfmetrics.registerFont(TTFont(name,str(root/file)))


def text(c,x,y,s,size=10,bold=False,color=INK,align="left"):
    c.setFillColor(color)
    c.setFont("Bold" if bold else "Text",size)
    {"left":c.drawString,"right":c.drawRightString,"center":c.drawCentredString}[align](x,y,s)


def rule(c,x1,y1,x2,y2,color=LIGHT,width=.65):
    c.setStrokeColor(color)
    c.setLineWidth(width)
    c.line(x1,y1,x2,y2)


def para(c,x,y,value,w=WIDTH,size=10,step=14.4,color=INK):
    from reportlab.lib.utils import simpleSplit
    for line in simpleSplit(value,"Text",size,w):
        text(c,x,y,line,size,color=color)
        y-=step
    return y


def figure(c,tuned,median):
    def xp(v):
        return 99+10.3*v
    text(c,0,182,"Mean absolute error",10.6,True)
    text(c,136,182,"Percentage points, lower is better",9,color=MUTED)
    text(c,WIDTH,182,"Increase",9.5,True,align="right")
    c.setFillColor(RUST)
    c.circle(7,158,4,stroke=0,fill=1)
    text(c,17,155,"Random rows",9.5,True,RUST)
    c.setFillColor(TEAL)
    c.rect(134,154,8,8,stroke=0,fill=1)
    text(c,149,155,"Held-out groups",9.5,True,TEAL)
    c.saveState()
    c.setDash([3,2])
    rule(c,320,158,334,158,MUTED,1.2)
    c.restoreState()
    text(c,340,155,f"Training median  {median:.2f}",9.3,True,MUTED)
    for tick in range(0,31,5):
        rule(c,xp(tick),23,xp(tick),140)
        text(c,xp(tick),6,str(tick),9,color=MUTED,align="center")
    c.saveState()
    c.setDash([3,2])
    rule(c,xp(median),23,xp(median),140,MUTED,1.1)
    c.restoreState()
    for j,m in enumerate(NAMES):
        y=126-j*29
        r=tuned[m]
        x1,x2=xp(r["row"]),xp(r["grouped"])
        text(c,0,y-3.5,NAMES[m],10,True)
        rule(c,x1,y,x2,y,"#829C9C",1.8)
        c.setFillColor(RUST)
        c.circle(x1,y,4.7,stroke=0,fill=1)
        c.setFillColor(TEAL)
        c.rect(x2-4.4,y-4.4,8.8,8.8,stroke=0,fill=1)
        text(c,x1-10,y-3.5,f'{r["row"]:.2f}',10.1,True,RUST,"right")
        text(c,x2+10,y-3.5,f'{r["grouped"]:.2f}',10.1,True,TEAL)
        text(c,WIDTH,y-3.5,f'+{r["gap"]:.2f}',10.5,True,align="right")


def header(c,page,label,title):
    text(c,X,800,"SynRXN   /   1.5.0",11,True,TEAL)
    text(c,W-X,800,"S4     /     "+label,9,True,MUTED,"right")
    rule(c,X,785,W-X,785,INK,1.1)
    text(c,X,746,title,21.5,True)
    rule(c,X,47,W-X,47)
    text(c,X,27,"Exploratory analysis    /    25 December 2026",8.4,color=MUTED)
    text(c,W-X,27,f"SynRXN    •    {page} / 2",8.4,True,TEAL,"right")


def grid(c,top,cols,labels,rows):
    for i,row in enumerate([labels]+rows):
        y=top-i*22
        if not i:
            c.setFillColor(PALE)
            c.rect(X,y-6,WIDTH,22,fill=1,stroke=0)
        for j,(x,string) in enumerate(zip(cols,row,strict=True)):
            text(c,X+x,y,str(string),8.7 if not i else 9.4,not i or j==0,TEAL if not i else INK,
                 "right" if j else "left")
        rule(c,X,y-6,X+WIDTH,y-6)


def render(d,follow,tuned,fixed,median):
    from reportlab.pdfgen.canvas import Canvas
    setup()
    fig=Canvas(str(HERE/"split-figure.pdf"),pagesize=(WIDTH+16,205),invariant=1)
    fig.setTitle("HiTEA prediction error by split")
    fig.translate(8,5)
    figure(fig,tuned,median)
    fig.showPage()
    fig.save()
    c=Canvas(str(HERE/"brief.pdf"),pagesize=(W,H),invariant=1)
    c.setTitle("SynRXN S4 | How the test split changes prediction error")
    header(c,1,"HiTEA","The split changes the model comparison")
    para(c,X,717,f"All four models beat the training median when we split individual rows. When we held out related experiments together, none had lower average error than the median. Both tests used the same {follow['rows']:,} HiTEA records and the same 21 preparation fields.",size=10.7,step=15.7)
    c.saveState()
    c.translate(X,449)
    figure(c,tuned,median)
    c.restoreState()
    forest=tuned["forest"]
    para(c,X,429,f"Read the first line from left to right. Forest error rose by {forest['gap']:.2f} points. The 95% interval adjusted across four models was {forest['interval'][0]:.2f} to {forest['interval'][1]:.2f}. We averaged errors within 285 connected groups, then gave each group equal weight. Differences use unrounded values.",size=9.3,color=MUTED)
    text(c,X,364,"What changed between the tests?",13,True)
    exposed=sum(v["shared"]["component_id"] for v in d["exposure"]["row"])
    para(c,X,342,f"Under random splitting, {exposed:,} test records shared a connected group with training data. Under grouped splitting, that count was zero. A shared screen, notebook, transformation, duplicate group or set of reactants linked records, including through indirect connections.")
    text(c,X,277,"Could different tuning choices explain the gap?",13,True)
    gaps=[v["gap"] for v in fixed]
    para(c,X,255,f"We originally selected model settings separately on each split. In a follow-up, we held each of eight ridge settings fixed across both splits. Grouped error was {min(gaps):.2f} to {max(gaps):.2f} points higher across those eight settings. This check was added after reviewing the first results.")
    c.setFillColor(PALE)
    c.rect(X,119,WIDTH,75,stroke=0,fill=1)
    text(c,X+12,174,"How to report the result",10.8,True,TEAL)
    para(c,X+12,155,"Use grouped error when asking about new groups of experiments. Random rows describe performance when related examples may already be familiar. The gap cannot isolate the effect of one shared feature.",WIDTH-24,9.5,13.3)
    para(c,X,95,"Scope. The models see the recorded reactants and product. They predict the recorded UV detector response. The five recorded links cannot rule out undocumented experimental connections. Human assessment of panel comparability is still open.",size=8.6,step=12.2,color=MUTED)
    c.showPage()
    header(c,2,"Experiment selection","Does accuracy lead to better choices?")
    para(c,X,717,"Prediction error asks how closely a model estimates each reading. First-choice loss asks how far the chosen condition falls below the best measured result. These questions can give different answers for the same model.",size=10.5,step=15.4)
    text(c,X,651,"HiTEA   /   429 panels of measured conditions",13,True)
    matrix={(v["job"],v["model"]):v for v in d["results"]["records"]}
    rows=[[NAMES[m]]+[f'{matrix[j,m][k]:.2f}' for k in ["component_mae","regret1"] for j in ["flat","source"]] for m in NAMES]
    grid(c,620,[7,191,288,403,510],["Model","Error, 6 fields","Error, 21 fields","Loss, 6 fields","Loss, 21 fields"],rows)
    z=next(r for r in d["results"]["primary"] if r["model"]=="forest" and r["metric"]=="regret1")
    lo,hi=z["simultaneous"]
    para(c,X,505,f"Using the original 21 fields instead of six flat fields reduced the forest’s first-choice loss by {z['gain']:.2f} points. Its adjusted 95% interval ran from {lo:.2f} to {hi:.2f}. This was the only one of eight planned input comparisons whose interval excluded zero. Its prediction error rose slightly.")
    text(c,X,438,"Minot   /   Five observed experiments per substrate",13,True)
    para(c,X,417,"The network had lower prediction error than ridge in all four phases. Each policy began with the same two observations and chose three more wells. Loss measures the conversion missed compared with the best recorded well.")
    phases=d["bridge"]["panels"]
    rows=[[name,str(v["groups"])]+[f'{v["methods"][k]["mae"]["mean"]:.2f}' for k in ("mlp","ridge")]+
          [f'{v["curves"][k]["mean"][-1]:.2f}' for k in ("mlp","ridge")] for name,v in zip(["Pre-AL","AL1","AL2","AL3"],phases,strict=True)]
    grid(c,349,[7,127,230,318,420,510],["Phase","Substrates","Network error","Ridge error","Network loss","Ridge loss"],rows)
    para(c,X,235,"After five observations, the network had lower loss in one phase, tied in one and had higher loss in two. All four paired 95% intervals included zero. These measurements cannot establish a consistent winner. The median had the lowest prediction error in every phase but gave every well the same score.")
    text(c,X,155,"What this supports",12.5,True,TEAL)
    para(c,X,134,"Report prediction and selection separately. Both tests compare observed conditions only. Neither test establishes the performance of untried experiments.",size=10.1)
    para(c,X,87,"Sources. SynRXN 1.5.0, HiTEA table 14 and Minot tables 56, 53, 54 and 55. For exact settings, uncertainty and saved model checks, see dashboard/s4/README.md and the accompanying dashboard.",size=8.6,step=12.2,color=MUTED)
    c.showPage()
    c.save()


def latex(d,tuned,fixed,median):
    f=tuned["forest"]
    gaps=[v["gap"] for v in fixed]
    z=next(r for r in d["results"]["primary"] if r["model"]=="forest" and r["metric"]=="regret1")
    lower,upper=z["simultaneous"]
    return rf"""% Requires graphicx. Place split-figure.pdf next to the main TeX file.
\subsection{{How the test split affects HiTEA prediction error}}
We compared five-fold evaluation on individual rows with five-fold evaluation
on connected groups of experiments. Both tests used 39,354 HiTEA records,
the recorded reactants and product, and the same 21 preparation fields.
We linked records by screen, notebook, chemical transformation, duplicate
group, or identical reactants, including indirect links. Under the row split,
39,350 test records belonged to a group also represented in training. Holding
out whole groups reduced this count to zero.

\begin{{figure*}}[t]
  \centering
  \includegraphics[width=0.95\textwidth]{{split-figure.pdf}}
  \caption{{HiTEA prediction error on the same records under two splits.
  Circles denote random rows and squares denote held-out groups.
  The vertical dashed line shows the training median's error under both
  splits. We averaged absolute errors within each of 285 groups, then
  averaged groups equally. The final column uses unrounded scores.}}
  \label{{fig:synrxn-hitea-split}}
\end{{figure*}}

All four predictive models had lower mean absolute error than the training
median ({median:.2f} percentage points) under row splitting. None had a lower
point estimate with grouped splitting (Figure~\ref{{fig:synrxn-hitea-split}}).
Random forest error increased from {f["row"]:.2f} to {f["grouped"]:.2f} points.
The estimated increase was {f["gap"]:.2f} points, with a descriptive 95\%
interval of {f["interval"][0]:.2f} to {f["interval"][1]:.2f} after adjusting across four models.
We resampled whole groups 2,000 times, preserving the pairing across splits,
and used the maximum absolute standardized deviation across the four
comparisons. This interval analysis was added after inspecting the results.
Model selection used separate validation folds in each setting. A follow-up
holding each of eight ridge configurations fixed across splits found
increases of {min(gaps):.2f} to {max(gaps):.2f} points. These differences describe the two
evaluation settings and cannot identify the causal contribution of a
specific link between experiments.

\paragraph{{Observed condition selection.}}
Among 429 HiTEA panels with at least five candidate settings, replacing six
flat fields with the original 21 fields reduced the forest's mean
first-choice loss by {z["gain"]:.2f} points (simultaneous 95\% interval
{lower:.2f} to {upper:.2f}). This was the only interval excluding zero among the
eight planned field comparisons. Loss is the difference between the best
recorded candidate median and the median for the selected candidate.
The recorded UV response does not establish isolated yield. The physical
comparability of the panels still awaits human review.

\paragraph{{Decisions under a fixed budget.}}
On 5,968 Minot screening wells across 93 substrates, the neural network
had lower absolute prediction error than ridge in each of four phases.
With two shared starting observations and three additional choices, it
had lower mean loss in one phase, tied in one, and had higher loss in two.
All four paired 95\% intervals for the five-observation difference included
zero. The comparison covers measured candidates only.
"""


if __name__=="__main__":
    data,follow,tuned,fixed,median=load()
    fragment=latex(data,tuned,fixed,median)
    if "--write" in sys.argv:
        render(data,follow,tuned,fixed,median)
        with (HERE/"split-comparisons.csv").open("w",newline="") as stream:
            rows=list(csv_records(follow))
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        (HERE/"results.tex").write_text(fragment)
    check_csv(follow)
    require(fragment==(HERE/"results.tex").read_text(),"Rebuild results.tex")
    for name in ("brief.pdf","split-figure.pdf"):
        require((HERE/name).read_bytes().startswith(b"%PDF-"),"Missing PDF")
    print("PASS · split results, 12 CSV comparisons and LaTeX checked against S4")
