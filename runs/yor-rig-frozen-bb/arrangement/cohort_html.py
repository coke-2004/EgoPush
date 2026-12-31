"""Fill the results section of an experiment's HTML report from a complete cohort."""
import argparse
import csv
from html import escape
import json
from pathlib import Path
import re
from statistics import median

from .report import histogram


def populate(folder, first, count):
    report=folder/"REPORT.html"
    template=report.read_text()
    authored=re.sub(r'<section id="scores">.*?</section>',"",template,flags=re.S)
    seeds=range(first,first+count)
    rows=[]
    for seed in seeds:
        trial=folder/f"seed_{seed}"
        row=json.loads((trial/"result.json").read_text())
        config=json.loads((trial/"config.json").read_text())
        if row["seed"]!=seed or config["seed"]!=seed:
            raise ValueError(f"Seed mismatch in {trial}")
        rows.append(row)
    passed=[row for row in rows if row["passed"]]
    complete=[r for r in rows if r["placed"]==r["distinct"]==r["grounded"]==len(r["slot_to_box"])]
    content=[f"<p><strong>{len(passed)} / {count} 场通过（{len(passed)/count:.0%}）。</strong>"
             f"其中 {len(complete)} 场完成了所有不同箱子的搬运并全部落地。</p>"]
    if complete:
        values=[r["position_rmse_cm"] for r in complete]
        histogram(values,folder/"histogram.png")
        content.append(f'<p>完整场次的箱心 RMSE 中位数为 {median(values):.2f} 厘米。</p>'
                       '<img style="max-width:100%" src="histogram.png" alt="完整场次箱心 RMSE 分布">')
    if len(passed)>=2:
        typical=min(passed,key=lambda r:abs(r["position_rmse_cm"]-median(x["position_rmse_cm"] for x in passed)))
        critical=max((r for r in passed if r!=typical),key=lambda r:r["yaw_max_deg"])
        representatives=[typical["seed"],critical["seed"]]
        (folder/"representatives.json").write_text(json.dumps(representatives))
        for seed,label in zip(representatives,("箱心误差接近中位数","其余成功场次中最大朝向偏差最高")):
            video=f"seed_{seed}/replay.mp4"
            if (folder/video).is_file() and f'src="{video}"' not in authored:
                content.append(f'<p>{label} · 种子 {seed}</p><video controls preload="metadata" style="width:100%" src="{video}"></video>')
    fields="seed passed placed distinct grounded position_rmse_cm position_max_cm yaw_rms_deg yaw_max_deg failure".split()
    with (folder/"trials.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    content.append('<p><a href="trials.csv">下载逐场指标</a>。中途停止的场次也对现场全部箱子评分，其中包含尚未搬运的箱子。</p>'
                   '<table><thead><tr><th>种子</th><th>放置 / 不同实体 / 落地</th><th>RMSE（厘米）</th><th>最大角差</th><th>结果</th></tr></thead><tbody>')
    for row in rows:
        seed=row["seed"]
        status="通过" if row["passed"] else escape(row["failure"] or "终态误差超限")
        content.append(f'<tr><td><a href="seed_{seed}/result.json">{seed}</a></td>'
                       f'<td>{row["placed"]} / {row["distinct"]} / {row["grounded"]}</td>'
                       f'<td>{row["position_rmse_cm"]:.2f}</td><td>{row["yaw_max_deg"]:.2f}°</td><td>{status}</td></tr>')
    content.append("</tbody></table>")
    new,matches=re.subn(r'<p id="results">.*?</p>|<section id="scores">.*?</section>',
                        lambda _: '<section id="scores">'+"".join(content)+"</section>",
                        template,flags=re.S)
    if matches!=1:raise ValueError("Expected a single results section in REPORT.html")
    report.write_text(new)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("first",type=int)
    parser.add_argument("count",type=int)
    args=parser.parse_args()
    populate(args.folder,args.first,args.count)
