"""Self-contained local HTML report generator."""

import html
import json
from pathlib import Path
from typing import cast


def generate_report(rows: list[dict[str, object]], output: Path) -> None:
    if not rows:
        raise ValueError("No results available to report")
    groups: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault(str(row["group"]), []).append(row)
    summary = []
    t_critical = {
        1: 12.706,
        2: 4.303,
        3: 3.182,
        4: 2.776,
        5: 2.571,
        6: 2.447,
        7: 2.365,
        8: 2.306,
        9: 2.262,
    }
    for name, values in sorted(groups.items()):
        accuracies = [cast(float, row["accuracy"]) for row in values]
        mean = sum(accuracies) / len(accuracies)
        sd = (sum((x - mean) ** 2 for x in accuracies) / max(1, len(accuracies) - 1)) ** 0.5
        if len(values) < 2:
            interval = "not estimable"
        else:
            margin = t_critical.get(len(values) - 1, 1.96) * sd / len(values) ** 0.5
            interval = f"[{max(0.0, mean - margin):.3f}, {min(1.0, mean + margin):.3f}]"
        summary.append((name, len(values), mean, sd, interval))
    table = "".join(
        "<tr>"
        f"<td>{html.escape(name)}</td><td>{n}</td><td>{mean:.3f}</td>"
        f"<td>{sd:.3f}</td><td>{interval}</td></tr>"
        for name, n, mean, sd, interval in summary
    )
    payload = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>Genesis E01 results</title>
<style>
body{{font:16px system-ui;max-width:1000px;margin:3rem auto;padding:0 1rem;color:#17202a}}
table{{border-collapse:collapse;width:100%}}
td,th{{padding:.65rem;border-bottom:1px solid #ccd1d1;text-align:left}}
svg{{width:100%;height:340px}}.bar{{fill:#2674a8}}.grid{{stroke:#d5d8dc}}</style>
<h1>E01 · Emergent communication</h1>
<p>Per-seed accuracy; predefined protocol is an ideal reference.</p>
<table><thead><tr><th>Group</th><th>Seeds</th><th>Mean accuracy</th>
<th>Sample SD</th><th>95% t interval</th></tr></thead><tbody>{table}</tbody></table>
<h2>Accuracy distribution</h2>
<svg id="chart" viewBox="0 0 900 340" role="img"
 aria-label="Accuracy per seed by group"></svg>
<h2>Learned-group learning curves</h2>
<svg id="learning" viewBox="0 0 900 340" role="img"
 aria-label="Accuracy over training episodes"></svg>
<h2>Episode inspection</h2>
<label>Group and seed <select id="record"></select></label>
<h3>Stimulus and message counts</h3><table id="association"></table>
<h3>Evaluation episodes</h3><button id="previous">Previous 50</button>
<button id="next">Next 50</button><span id="page"></span>
<table id="episodes"></table>
<h2>Raw records</h2><details><summary>Show JSON</summary><pre id="raw"></pre></details>
<script>
const data={payload};
document.querySelector('#raw').textContent=JSON.stringify(data,null,2);
const svg=document.querySelector('#chart'),ns='http://www.w3.org/2000/svg';
for(let tick=0;tick<=4;tick++){{
 const y=300-tick*65,line=document.createElementNS(ns,'line');
 line.setAttribute('x1','55');line.setAttribute('x2','880');
 line.setAttribute('y1',y);line.setAttribute('y2',y);
 line.setAttribute('class','grid');svg.append(line);
 const label=document.createElementNS(ns,'text');
 label.setAttribute('x','10');label.setAttribute('y',y+5);
 label.textContent=(tick*.25).toFixed(2);svg.append(label);
}}
const names=[...new Set(data.map(x=>x.group))];
names.forEach((name,i)=>{{
 const group=data.filter(x=>x.group===name),x=80+i*200;
 group.forEach((v,j)=>{{
  const bar=document.createElementNS(ns,'rect');bar.setAttribute('x',x+j*24);
  bar.setAttribute('y',300-v.accuracy*260);bar.setAttribute('width','18');
  bar.setAttribute('height',v.accuracy*260);bar.setAttribute('class','bar');svg.append(bar);
 }});
 const label=document.createElementNS(ns,'text');label.setAttribute('x',x);
 label.setAttribute('y','325');label.textContent=name.replaceAll('_',' ');
 label.setAttribute('font-size','11');svg.append(label);
}});
const curve=document.querySelector('#learning');
const colors=['#2674a8','#d35400','#239b56','#884ea0','#b7950b'];
for(let tick=0;tick<=4;tick++){{
 const y=300-tick*65,line=document.createElementNS(ns,'line');
 line.setAttribute('x1','55');line.setAttribute('x2','880');
 line.setAttribute('y1',y);line.setAttribute('y2',y);line.setAttribute('class','grid');curve.append(line);
 const label=document.createElementNS(ns,'text');label.setAttribute('x','10');
 label.setAttribute('y',y+5);label.textContent=(tick*.25).toFixed(2);curve.append(label);
}}
data.filter(row=>row.group==='learned_communication').forEach((row,index)=>{{
 const points=row.learning_curve.map(point=>{{
  const x=55+825*point.episode/row.episodes,y=300-260*point.accuracy;
  return `${{x}},${{y}}`;
 }}).join(' ');
 const line=document.createElementNS(ns,'polyline');line.setAttribute('points',points);
 line.setAttribute('fill','none');line.setAttribute('stroke',colors[index%colors.length]);
 line.setAttribute('stroke-width','2');curve.append(line);
 const label=document.createElementNS(ns,'text');label.setAttribute('x',70+index*110);
 label.setAttribute('y','325');label.setAttribute('fill',colors[index%colors.length]);
 label.textContent=`seed ${{row.seed}}`;label.setAttribute('font-size','11');curve.append(label);
}});
const picker=document.querySelector('#record');
data.forEach((row,index)=>{{const option=document.createElement('option');option.value=index;
 option.textContent=`${{row.group}} · seed ${{row.seed}}`;picker.append(option);}});
let page=0;
function renderDetails(){{
 const row=data[Number(picker.value)],matrix=row.association;
 const association=document.querySelector('#association');association.replaceChildren();
 const header=document.createElement('tr');
 ['Stimulus \\ Symbol',...matrix[0].map((_,i)=>`m${{i}}`)].forEach(value=>{{
  const cell=document.createElement('th');cell.textContent=value;header.append(cell);
 }});association.append(header);
 matrix.forEach((values,index)=>{{const tr=document.createElement('tr');
  const label=document.createElement('th');label.textContent=`stimulus ${{index}}`;tr.append(label);
  values.forEach(value=>{{
   const td=document.createElement('td');td.textContent=value;tr.append(td);
  }});
  association.append(tr);
 }});
 const rows=row.episode_trace.slice(page*50,page*50+50),table=document.querySelector('#episodes');
 table.replaceChildren();const head=document.createElement('tr');
 ['Episode','Stimulus','Message','Answer','Correct'].forEach(value=>{{
  const cell=document.createElement('th');cell.textContent=value;head.append(cell);
 }});table.append(head);
 rows.forEach((episode,index)=>{{const tr=document.createElement('tr');
  [page*50+index,episode.stimulus,episode.message,episode.answer,episode.correct?'yes':'no'].forEach(value=>{{
   const td=document.createElement('td');td.textContent=value;tr.append(td);
  }});table.append(tr);
 }});
 const first=page*50+1,last=Math.min((page+1)*50,row.episode_trace.length);
 document.querySelector('#page').textContent=
  ` ${{first}}–${{last}} of ${{row.episode_trace.length}}`;
}}
picker.addEventListener('change',()=>{{page=0;renderDetails();}});
document.querySelector('#previous').addEventListener('click',()=>{{page=Math.max(0,page-1);renderDetails();}});
document.querySelector('#next').addEventListener('click',()=>{{
 page=Math.min(Math.ceil(data[Number(picker.value)].episode_trace.length/50)-1,page+1);renderDetails();
}});
renderDetails();
</script></html>""",
        encoding="utf-8",
    )
