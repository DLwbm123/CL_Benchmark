"""Regenerate tables, an SVG and the public note from non-patient-level results."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
from xml.sax.saxutils import escape
from xml.etree import ElementTree

ROOT = Path.cwd()
ARMS = {
    "full": "JointTrain · 全标注",
    "pnn": "PNN",
    "mib": "MiB",
    "er_ml": "ER",
    "protect_O": "GPM · O",
}
METRICS = ["A-Dice", "foreground", "old5", "new2", "WCD"]
TASKS = ["T1", "T2", "T3"]
ORGANS = ["MYO", "LA", "LV", "RA", "RV", "AO", "PA"]
NAMES = ["心肌", "左心房", "左心室", "右心房", "右心室", "主动脉", "肺动脉"]
HEAD = METRICS + TASKS + ORGANS
TITLES = {"A-Dice": "局部 A-Dice", "foreground": "七类前景", "old5": "前五类", "new2": "后两类", "WCD": "WCD"}


def close(a, b):
    assert math.isclose(a, b, abs_tol=1e-7, rel_tol=0), (a, b)


def series(rows, name):
    if name in TASKS:
        return [r["local"][TASKS.index(name)] for r in rows]
    if name in ORGANS:
        return [r["structures"][ORGANS.index(name)] for r in rows]
    return [r[name] for r in rows]


def verify(data):
    check = data["verification"]
    assert check["deterministic"] and check["permutation_checks"] == 20
    assert check["max_loss_error"] < 5e-4 and check["max_state_error"] < 5e-4
    assert check["ce_error"] < 1e-6 and check["ce_gradient_error"] < 1e-7
    a, d = data["cohort"], data["design"]
    assert a["patients"] == [45, 6, 9] and a["split_intersections"] == [0] * 3
    assert a["exact_label_matches"] == [15] * 3 and a["test_order_matches"]
    assert a["full_blocks"] == a["complete_cases"] == 45
    assert a["full_voxels"] == sum(a["training_voxels_by_channel"]) == 4500*256**2
    assert min(a["training_voxels_by_channel"]) > 0
    assert d["subjects"] == 9 and d["slices"] == [900]*3 + [1350]
    assert d["seed_ids"] == [1, 2, 3, 4, 5] and d["resamples"] == 20000
    assert d["same_target_counts_by_subject"]
    assert [x["seed"] for x in data["training"]] == d["seed_ids"]
    for info in data["training"]:
        assert info["complete"] and info["epochs"] == len(info["losses"]) == 150
        assert info["parameters"] == 2916000 and info["steps"] == 84450
        assert all(math.isfinite(y) and y >= 0 for y in info["losses"])
    groups = data["scores"]
    assert "full" in groups and set(groups) <= set(ARMS)
    assert set(groups) - {"full"} == set(data["paired"])
    assert d["checked_local_cells"] == 15*len(groups) and d["checked_whole_outputs"] == 5*len(groups)
    for key, rows in groups.items():
        assert [r["seed"] for r in rows] == d["seed_ids"]
        for r in rows:
            assert len(r["local"]) == 3 and len(r["structures"]) == 7
            assert all(0 <= v <= 100 for v in r["local"] + r["structures"] + [r["WCD"]])
            close(r["A-Dice"], mean(r["local"]))
            close(r["foreground"], mean(r["structures"]))
            close(r["old5"], mean(r["structures"][:5]))
            close(r["new2"], mean(r["structures"][5:]))
        for m in METRICS[:-1]:
            target = series(groups["full"], m)
            if key == "full":
                stat = data["uncertainty"][m]
            else:
                stat = data["paired"][key][m]
                target = [a-b for a, b in zip(target, series(rows, m))]
                assert [stat["positive"], stat["zero"], stat["negative"]] == [
                    sum(x > 0 for x in target), sum(x == 0 for x in target), sum(x < 0 for x in target)]
                assert len(stat["delta_by_seed"]) == 5
                for a, b in zip(stat["delta_by_seed"], target):
                    close(a, b)
            close(stat["mean"], mean(target))
            close(stat["sd"], stdev(target))
            omit = [mean(target[:i] + target[i+1:]) for i in range(5)]
            close(stat["omit_seed"][0], min(omit))
            close(stat["omit_seed"][1], max(omit))
            for k in ["omit_case", "omit_seed", "interval"]:
                lo, hi = stat[k]
                assert -100 <= lo <= hi <= 100
    return groups


def write_csv(filename, header, rows):
    folder = ROOT / "tables"
    folder.mkdir(exist_ok=True)
    with (folder / filename).open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            assert len(row) == len(header)
            writer.writerow([round(q, 9) if isinstance(q, float) else q for q in row])


def tables(data):
    groups = data["scores"]
    seeds, method, uncertainty, delta = [], [], [], []
    for key, rows in groups.items():
        for record in rows:
            seeds.append([key, ARMS[key], record["seed"]] + [series([record], m)[0] for m in HEAD])
        for m in HEAD:
            v = series(rows, m)
            method.append([key, ARMS[key], m, len(v), mean(v), stdev(v), min(v), max(v)])
        for m in METRICS[:-1]:
            single = key == "full"
            q = data["uncertainty"][m] if single else data["paired"][key][m]
            name = "full" if single else "full minus " + key
            uncertainty.append([name, m, q["mean"], q["sd"], *q["interval"], *q["omit_seed"], *q["omit_case"]])
            if not single:
                delta.append([key, m, *q["delta_by_seed"], q["positive"], q["zero"], q["negative"]])
    write_csv("seeds.csv", ["key", "method", "seed"] + HEAD, seeds)
    write_csv("summary.csv", ["key", "method", "metric", "n", "mean", "sample_sd", "min", "max"], method)
    write_csv("sensitivity.csv", ["estimate", "metric", "mean", "seed_sd", "resample_p025", "resample_p975",
              "omit_seed_min", "omit_seed_max", "omit_subject_min", "omit_subject_max"], uncertainty)
    write_csv("differences.csv", ["reference", "metric", "s1", "s2", "s3", "s4", "s5",
              "positive", "tied", "negative"], delta)
    write_csv("training.csv", ["seed", "epoch", "learning_rate", "steps", "mean_pixel_ce"],
              ([r["seed"], e, .008 if e <= 80 else .004, 563*e, value]
               for r in data["training"] for e, value in enumerate(r["losses"], 1)))


def pretty(values):
    return f"{mean(values):.2f} ± {stdev(values):.2f}"


def interval(pair, signed=False):
    return " 至 ".join(f"{v:+.2f}" if signed else f"{v:.2f}" for v in pair)


def table(header, rows):
    parts = ["| " + " | ".join(header) + " |", "|:---|" + "---:|" * (len(header) - 1)]
    for row in rows:
        assert len(row) == len(header)
        parts.append("| " + " | ".join(map(str, row)) + " |")
    return "\n".join(parts)

def chart(groups):
    ink = "#102f40"
    slate = "#536c79"
    teal = "#087b71"
    grey = "#c6d7df"
    rows = list(groups)
    first, stride = 205, 45
    split = first + len(rows) * stride + 12
    h = split + 437
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{h}" viewBox="0 0 1120 {h}" role="img" aria-labelledby="title desc">',
           '<title id="title">Class-CL reference on the shared held-out set</title>',
           '<desc id="desc">Each row shows all five seed scores. The lower panel separates seven whole-heart structures under full supervision.</desc>',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="Inter, Segoe UI, DejaVu Sans, sans-serif" font-variant-numeric="tabular-nums">']
    def text(x,y,s,size=15,color=ink,bold=False,anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-weight="{700 if bold else 400}" font-size="{size}">{escape(s)}</text>')
    def line(x1,y1,x2,y2,color=grey,width=1):
        svg.append(f'<path d="M{x1},{y1} L{x2},{y2}" stroke="{color}" stroke-width="{width}"/>')
    upper_panel = [r[m] for rows_ in groups.values() for r in rows_ for m in ("A-Dice","foreground")]
    lower_panel = [v for r in groups["full"] for v in r["structures"]]
    common = (30,90,10) if min(upper_panel) >= 30 and max(upper_panel) <= 90 else (0,100,20)
    detail = (75,90,3) if min(lower_panel) >= 75 and max(lower_panel) <= 90 else (0,100,20)
    def axes(x, w, y, end, scale=common):
        low,high,by=scale
        for i in range(low,high+1,by):
            px=x+(i-low)*w/(high-low)
            line(px,y+7,px,end,"#dee7eb")
            text(px,y,str(i),13,slate,anchor="middle")
    def scores(x, w, y, data, color, scale=common):
        low,high,_=scale
        assert low <= min(data) <= max(data) <= high
        px = lambda a: round(x+w*(a-low)/(high-low),2)
        line(px(min(data)),y,px(max(data)),y,color,2)
        for pos, value in enumerate(data):
            svg.append(f'<circle cx="{px(value)}" cy="{y+5.5*(pos-2)}" r="3.1" fill="{color}" opacity=".75"/>')
        line(px(mean(data)),y-12,px(mean(data)),y+12,ink,2)
        text(x+w+139,y+5,pretty(data),15,color,True,"end")
    text(40,43,"Full supervision on the Class-CL test set",29,ink,True)
    text(40,76,"MMWHS CT    /    45 training patients    /    9 shared test patients    /    5 seeds per row",16,slate)
    line(40,98,1080,98)
    text(40,137,"Training setting",17,ink,True)
    text(240,137,"Local A-Dice (%)",17,ink,True)
    text(680,137,"Whole-heart foreground Dice (%)",17,ink,True)
    text(40,165,"Fixed display order",13,slate)
    axes(240,252,165,split-36)
    axes(680,252,165,split-36)
    labels={"full":"JointTrain · full", "pnn":"PNN", "mib":"MiB", "er_ml":"ER", "protect_O":"GPM · O"}
    for j,k in enumerate(rows):
        y=first+j*stride
        color=teal if k=="full" else slate
        if k=="full":svg.append(f'<rect x="28" y="{y-21}" width="1064" height="42" rx="5" fill="#008071" fill-opacity=".07"/>')
        text(40,y+6,labels[k],16,color,True)
        for x,m in ((240,"A-Dice"),(680,"foreground")):
            scores(x,252,y,series(groups[k],m),color)
    line(40,split,1080,split)
    text(40,split+40,"Whole-heart Dice by structure under full supervision (%)",21,ink,True)
    axes(270,662,split+78,split+355,detail)
    for i,title in enumerate(["Myocardium","Left atrium","Left ventricle","Right atrium","Right ventricle","Aorta","Pulmonary artery"]):
        y=split+111+38*i
        text(40,y+5,title)
        scores(270,662,y,series(groups["full"],ORGANS[i]),teal,detail)
    line(40,split+367,1080,split+367)
    text(40,split+395,"Dots show seeds 1–5 from top to bottom in each row. Vertical ticks show means. Values give mean ± sample SD.",14,slate)
    text(40,split+419,"Local scores include background and use task-specific channel limits. Whole-heart foreground excludes background.",14,slate)
    svg.extend(["</g>","</svg>"])
    source="\n".join(svg)+"\n"
    ElementTree.fromstring(source)
    (ROOT/"scores.svg").write_text(source,encoding="utf-8")

def report(data):
    g = data["scores"]
    u = data["uncertainty"]
    full = g["full"]
    main = pretty(series(full, "A-Dice"))
    fg = pretty(series(full, "foreground"))
    sections = [
        "# 全监督 JointTrain 在 Class-CL 测试集上的结果",
        f"**A-Dice 为 {main}%，整心七类前景 Dice 为 {fg}%。** 五次训练均从头开始，每次取第 150 轮。"
        "所有分数使用同一批 9 名测试患者。全监督模型拥有额外标注，作为独立参照，不参与持续学习方法排名。",
        "[训练协议](协议.md) · [逐次分数](tables/seeds.csv) · [统计汇总](tables/summary.csv) · [配对差值](tables/differences.csv) · [敏感性分析](tables/sensitivity.csv) · [训练曲线数据](tables/training.csv)",
        "![A-Dice、七类前景及各结构的五次分布](scores.svg)",
        "## 计分口径",
        "局部 A-Dice 按患者体积计算，先在一个任务内平均各类（含背景）与患者，再等权平均三个任务。"
        "按任务次序保留前 4、6、8 个通道，取最大通道索引后分别减 0、3、5，并把负值归入背景。"
        "每个局部文件覆盖 900 张切片。任务一为心肌、左心房和左心室，任务二为右心房和右心室，任务三为主动脉和肺动脉。",
        "整心文件有 1,350 张切片，仍是同样 9 名患者。七类前景 Dice 让全部八个通道共同竞争，计分时排除背景，按七种结构和患者等权平均体积 Dice。"
        "前五类与后两类按结构顺序拆分。WCD 则逐切片平均八类，包含背景和预测、真值均为空的情况。三个指标的绝对值不能直接比较。",
        "## 五次训练的完整结果",
        table(["Seed", *TASKS, "A-Dice", "七类前景", "前五类", "后两类", "WCD"],
              [[r["seed"], *[f"{v:.2f}" for v in r["local"]], *[f"{r[m]:.2f}" for m in METRICS]] for r in full]),
        "下表均为五次均值 ± 样本标准差，单位为 %。每行包含五个训练种子，九名测试患者在各行相同。单阶段联合训练没有阶段间转移量，本次不计算 BWTR 或 RMA。",
        table(["训练方式", *[TITLES[m] for m in METRICS]],
              [[ARMS[k], *[pretty(series(rows, m)) for m in METRICS]] for k,rows in g.items()]),
        "## 整心结构分解",
        table(["结构", "Seed 1", "Seed 2", "Seed 3", "Seed 4", "Seed 5", "均值 ± SD"],
              [[name+" "+key, *[f"{v:.2f}" for v in series(full,key)], pretty(series(full,key))]
               for name,key in zip(NAMES, ORGANS)]),
        "## 患者和训练种子的敏感性",
        "重复 20,000 次有放回抽样，每次抽取 5 个训练种子和 9 名患者，按两组抽样索引的笛卡尔积计算均值。"
        "不同任务和方法共用患者索引，按相同种子编号配对。表中区间取重采样分布的 2.5% 和 97.5% 分位点。"
        "逐一剔除分析分别报告去掉一个种子或一名患者时均值的最小与最大值。WCD 按切片计分，未纳入这项体积指标的重采样分析。",
        table(["全监督指标", "均值 ± SD", "重采样区间", "去一个 seed", "去一名患者"],
              [[TITLES[m], pretty(series(full,m)), interval(stat["interval"]),
                interval(stat["omit_seed"]), interval(stat["omit_case"])] for m,stat in u.items()]),
    ]
    if data["paired"]:
        sections.extend([
            "## 全监督相对历史对照的差值",
            "差值为全标注 JointTrain 减去该行对照，单位为百分点。正、平、负统计五个编号配对差值的方向。"
            "对照来自已有末阶段的测试计数，只有全标注模型在本轮重训。训练种子同号不能保证不同实现的初始化和样本次序完全相同。",
            table(["A-Dice 对照", "差值", "正 / 平 / 负", "重采样区间", "去一个 seed", "去一名患者"],
                  [[ARMS[k], f"{z['mean']:+.2f}", f"{z['positive']} / {z['zero']} / {z['negative']}",
                    interval(z["interval"], True), interval(z["omit_seed"], True), interval(z["omit_case"], True)]
                   for k,s in data["paired"].items() for z in [s["A-Dice"]]]),
            "ER 沿用历史无偏损失版本。GPM 沿用此前查看前三个种子的验证成绩后选定的 O 配置，原规则会保留 F。本轮没有重选。"
            "各方案的标注量、训练策略及模型容量可能不同，无法从这些差值中分离出增加标注本身的作用。"
            "同一批测试数据已用于其他方法的评估，区间只描述本次小样本结果的敏感性。",
        ])
    sections.extend(["## 标注与训练核验",
        "从原始标注恢复七类后，把每例掩膜投影回其原局部文件的标签集合。三个文件各 15 例全数吻合，"
        "合计 294,912,000 个体素无差异。核验范围限于旧文件实际标出的结构。其余结构来自原始多类别掩膜，每例裁剪后仍含七类前景。"
        "45 名训练、6 名验证和 9 名测试患者互斥。验证和测试图像均未用于本次训练。",
        "每次训练遍历 4,500 张切片 150 遍，每轮 563 步，含末批 4 张。每个模型训练 84,450 步，合计 422,250 步。"
        "训练前快速更新与标准 SGD 的损失和状态最大差异均为 0。最终五份权重均严格装载，并逐一核对批归一化计数、输出有限性和分割计数。",
        "[复算与运行说明](README.md) · [汇总数据](results.json)"])
    (ROOT/"结果.md").write_text("\n\n".join(sections)+"\n",encoding="utf-8")


if __name__ == "__main__":
    payload=json.loads((ROOT/"results.json").read_text(encoding="utf-8"))
    methods=verify(payload)
    tables(payload)
    chart(methods)
    report(payload)
    print("Checked",len(methods),"groups and",len(payload["training"]),"training histories.")
