"""
Week 3: builds an interactive HR dashboard as one HTML file (works offline).
Input : hr_cleaned_data.csv (simulated data from Week 1)
Output: hr_dashboard.html
Run   : python 4_dashboard.py
"""
import json
import pandas as pd

df = pd.read_csv("hr_cleaned_data.csv")
# Hide values that were filled in during Week 1, to match the Week 2 statistics
for col in ["Annual_Salary_INR", "Training_Hours"]:
    df.loc[df[f"{col}_Imputed_Flag"], col] = None

records = pd.DataFrame({
    "dept": df["Department"], "level": df["Job_Level"], "city": df["City"],
    "salary": df["Annual_Salary_INR"], "rating": df["Performance_Rating"],
    "training": df["Training_Hours"],
    "exited": (df["Employment_Status"] == "Exited").astype(int),
    "year": pd.to_datetime(df["Date_of_Joining"]).dt.year,
})
data = records.to_json(orient="records")     # blank values become null

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>HR Dashboard</title>
<style>
:root{--bg:#f4f4f2;--card:#fcfcfb;--ink:#1f1f1d;--soft:#5f5e5a;--line:#dedcd6;--bar:#2a78d6}
@media (prefers-color-scheme:dark){:root{--bg:#111110;--card:#1a1a19;--ink:#f1f0ec;--soft:#b5b3ac;--line:#383734;--bar:#3987e5}}
*{box-sizing:border-box}body{margin:0;padding:16px;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,sans-serif}
main{max-width:1100px;margin:auto}h1{margin:0;font-size:22px}h2{margin:0;font-size:15px}
.soft{color:var(--soft);font-size:12.5px;margin:4px 0 10px}
.filters{display:flex;flex-wrap:wrap;gap:12px;margin:10px 0}label{font-size:12px;color:var(--soft);display:block}
select,button{font:inherit;padding:6px 10px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--ink)}
button{align-self:end;cursor:pointer}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:12px;margin-bottom:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;min-width:0}
.value{font-size:26px;font-weight:650}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(440px,100%),1fr));gap:12px}
.row{display:grid;grid-template-columns:112px 1fr 92px;align-items:center;gap:8px;margin:5px 0;font-size:13px}
.track{height:18px;position:relative}.fill{height:100%;background:var(--bar);border-radius:0 4px 4px 0}
.mark{position:absolute;top:-3px;bottom:-3px;border-left:2px dashed var(--ink)}
.row:hover,.row:focus{background:var(--bg)}
.note{border-left:3px solid var(--bar);padding-left:8px;font-size:12.5px;margin:10px 0 0}
details{font-size:12.5px;margin-top:8px}table{border-collapse:collapse;width:100%}td{border-bottom:1px solid var(--line);padding:3px}
#tip{position:fixed;display:none;pointer-events:none;background:var(--ink);color:var(--card);padding:6px 9px;border-radius:6px;font-size:12px;max-width:240px}
#warn{display:none;font-weight:600;margin-bottom:10px}
</style></head><body><main>
<h1>HR Workforce Dashboard</h1>
<p class="soft">Simulated data, for learning purposes only. Joining dates up to 30 November 2026. Hover or tap a bar for details.</p>
<div class="filters">
<div><label for="dept">Department</label><select id="dept"></select></div>
<div><label for="level">Job level</label><select id="level"></select></div>
<div><label for="city">City</label><select id="city"></select></div>
<button id="reset">Reset filters</button></div>
<div id="warn">Small group (fewer than 30 employees): read these figures with caution.</div>
<div class="kpis" id="kpis"></div><div class="grid" id="charts"></div><div id="tip"></div>
</main><script>
const DATA = __DATA__;
const $ = id => document.getElementById(id);
const LEVELS = ["Junior","Mid","Senior"];
const uniq = k => [...new Set(DATA.map(r => r[k]))].sort((a,b) => a > b ? 1 : -1);
const vals = (rows,k) => rows.map(r => r[k]).filter(v => v !== null);
const mean = a => a.length ? a.reduce((s,v) => s+v, 0)/a.length : null;
const median = a => { if(!a.length) return null; const s=[...a].sort((x,y)=>x-y), m=s.length>>1;
  return s.length%2 ? s[m] : (s[m-1]+s[m])/2; };
const rate = rows => rows.length ? 100*rows.filter(r => r.exited).length/rows.length : null;
const fix = (v,d) => v === null ? "No data" : v.toFixed(d);
const lakh = v => v === null ? "No data" : "\\u20b9" + (v/100000).toFixed(2) + " L";

for (const k of ["dept","level","city"]) {
  const options = k === "level" ? LEVELS : uniq(k);
  $(k).innerHTML = "<option value=''>All</option>" + options.map(o => `<option>${o}</option>`).join("");
  $(k).onchange = draw;
}
$("reset").onclick = () => { ["dept","level","city"].forEach(k => $(k).value = ""); draw(); };

// One reusable horizontal bar chart: items = [label, value, text, detail]
function chart(title, subtitle, items, note, reference) {
  const max = Math.max(...items.map(i => i[1] || 0), reference || 0) || 1;
  const bars = items.map(([label,value,text,detail]) =>
    `<div class="row" tabindex="0" data-tip="${label}: ${text}. ${detail}"><span>${label}</span>
     <div class="track"><div class="fill" style="width:${100*(value||0)/max}%"></div>
     ${reference ? `<div class="mark" style="left:${100*reference/max}%"></div>` : ""}</div><span>${text}</span></div>`).join("");
  const table = items.map(i => `<tr><td>${i[0]}</td><td>${i[2]}</td><td>${i[3]}</td></tr>`).join("");
  return `<section class="card"><h2>${title}</h2><p class="soft">${subtitle}</p>${bars || "No data"}
    <p class="note">${note}</p><details><summary>View as table</summary><table>${table}</table></details></section>`;
}

function draw() {
  const f = {dept:$("dept").value, level:$("level").value, city:$("city").value};
  const rows = DATA.filter(r => Object.keys(f).every(k => !f[k] || r[k] === f[k]));
  $("warn").style.display = rows.length < 30 ? "block" : "none";
  const kpi = (name, fn) => `<div class="card"><label>${name}</label><div class="value">${fn(rows)}</div>
     <div class="soft">Company: ${fn(DATA)}</div></div>`;
  $("kpis").innerHTML =
    kpi("Employee records", r => r.length) +
    kpi("Exit rate", r => r.length ? fix(rate(r),1)+"%" : "No data") +
    kpi("Median annual salary", r => lakh(median(vals(r,"salary")))) +
    kpi("Average rating (1 to 5)", r => fix(mean(vals(r,"rating")),2)) +
    kpi("Average training hours", r => fix(mean(vals(r,"training")),1));

  const group = (key, names, fn) => names.map(n => {
    const g = rows.filter(r => r[key] === n); return g.length ? fn(String(n), g) : null; }).filter(Boolean);
  const bands = [["0-20",0,20],["21-40",21,40],["41-60",41,60],["61-80",61,80]];
  const rated = vals(rows,"rating");

  $("charts").innerHTML =
    chart("Headcount by department", "All records, including exited employees",
      group("dept", uniq("dept"), (n,g) => [n, g.length, String(g.length), (100*g.length/rows.length).toFixed(1)+"% of this view"]).sort((a,b)=>b[1]-a[1]),
      "Company view: departments are similar in size (69 to 91).") +
    chart("Exit rate by department", "Share who have exited. Dashed line: company average",
      group("dept", uniq("dept"), (n,g) => [n, rate(g), fix(rate(g),1)+"%", `${g.filter(r=>r.exited).length} of ${g.length} exited`]).sort((a,b)=>b[1]-a[1]),
      "Week 2 test: company-wide differences between departments are not significant.", rate(DATA)) +
    chart("Median salary by job level", "Annual, in lakh rupees",
      group("level", LEVELS, (n,g) => { const s=vals(g,"salary"); return [n, median(s), lakh(median(s)), `${s.length} salaries`]; }),
      "Week 2 test: salary differs significantly between job levels.") +
    chart("Performance ratings", "Number of employees at each rating",
      [1,2,3,4,5].map(k => { const c=rated.filter(v=>v===k).length;
        return ["Rating "+k, c, String(c), (rated.length ? (100*c/rated.length).toFixed(1) : 0)+"% of rated employees"]; }),
      `${rows.length-rated.length} record(s) in this view have no rating.`) +
    chart("Rating by training hours", "Average rating within each training band",
      bands.map(([n,lo,hi]) => { const v=vals(rows.filter(r => r.training!==null && r.training>=lo && r.training<=hi),"rating");
        return [n+" hours", mean(v), fix(mean(v),2), `${v.length} rated employees`]; }),
      "Week 2 test: no significant link between training hours and rating.") +
    chart("Records by joining year", "2026 covers January to November",
      group("year", uniq("year"), (n,g) => [n, g.length, String(g.length), `${g.filter(r=>r.exited).length} have since exited`]),
      "Earlier joiners have had more time to leave, so compare years with care.");
}

document.addEventListener("pointermove", show); document.addEventListener("pointerdown", show);
document.addEventListener("focusin", show);
function show(e) {
  const row = e.target.closest ? e.target.closest("[data-tip]") : null, tip = $("tip");
  if (!row) { tip.style.display = "none"; return; }
  const box = row.getBoundingClientRect();
  tip.textContent = row.dataset.tip; tip.style.display = "block";
  tip.style.left = Math.max(8, Math.min(e.clientX || box.left, innerWidth-250)) + "px";
  tip.style.top = ((e.clientY || box.top) + 14) + "px";
}
draw();
</script></body></html>"""

with open("hr_dashboard.html", "w", encoding="utf-8") as f:
    f.write(PAGE.replace("__DATA__", data))
print("Saved hr_dashboard.html with", len(records), "records")
