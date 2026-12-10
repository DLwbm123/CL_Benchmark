"""Compute metric sensitivity without pooling incompatible protocols."""
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import json
import math
import sys

NAMES = {"seq-prostate": "Domain-CL", "seq-mmwhs": "Class-CL",
         "seq-taskincre": "Organ-CL"}


def describe(values):
    return {"n": len(values), "mean": mean(values),
            "sd": stdev(values) if len(values) > 1 else None}


def summaries(rows, keys, metrics):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    return [dict(zip(keys, group), **{
        metric: describe([r[metric] for r in rs])
        for metric in metrics if all(r[metric] is not None for r in rs)})
        for group, rs in grouped.items()]


def rma_analysis(data):
    rows, references = [], {}
    for setting, seeds in data["independent_references"].items():
        vectors = {seed: [row[i] for i, row in enumerate(ref["matrix"])]
                   for seed, ref in seeds.items()}
        refs = list(zip(*vectors.values()))
        minimum = min(range(1, len(refs)), key=lambda i: mean(refs[i]))
        references[setting] = {"per_seed": vectors, "per_stage": [
            {"mean": mean(values), "min": min(values), "max": max(values)} for values in refs
        ], "left_out_stage": minimum + 1}
    for run in data["rma_runs"]:
        setting = run["setting"]
        ref = references[setting]
        denominator = ref["per_seed"][str(run["seed"])][1:]
        diagonal = [row[i] for i, row in enumerate(run["matrix"])][1:]
        assert all(0 < n <= 1 for n in denominator) and len(denominator) == len(diagonal)
        ratio = [observed / baseline for observed, baseline in zip(diagonal, denominator)]
        gap = [observed - baseline for observed, baseline in zip(diagonal, denominator)]
        omitted = ref["left_out_stage"] - 2
        result = {k: run[k] for k in ("track", "seed", "method", "setting", "source")}
        rows.append(dict(result, diagonal=diagonal, independent=denominator, ratios=ratio,
                         stage_gap=gap, rma=mean(ratio), new_task_dice=mean(diagonal),
                         absolute_gap=mean(gap), rma_without_weakest=mean(
                             x for i, x in enumerate(ratio) if i != omitted)))
    summary = summaries(rows, ("setting", "track", "method"),
                        ("rma", "new_task_dice", "absolute_gap", "rma_without_weakest"))
    return {"references": references, "rows": rows, "summary": summary}


def transfer(run):
    matrix, initial, order = run["matrix"], run["initial"], run["order"]
    n = len(matrix)
    assert n == len(order) and sorted(order) == list("123456")
    future = [[matrix[i][j] for i in range(j)] for j in range(1, n)]
    assert all(math.isfinite(a) and 0 <= a <= 1 for domain in future for a in domain)
    raw_pairs = mean(score for values in future for score in values)
    raw_domains = mean(mean(values) for values in future)
    adjacent_raw = mean(values[-1] for values in future)
    row = {k: run[k] for k in ("seed", "method", "source", "order")}
    row.update(future_pair_dice=raw_pairs, future_domain_dice=raw_domains,
               adjacent_dice=adjacent_raw,
               future_without_last=mean(score for values in future[:-1] for score in values),
               final_adice=mean(matrix[-1]), efwt=run.get("efwt_logged"),
               fwt=None, efwt_equal=None, efwt_without_last=None,
               by_domain=[{"domain": name, "weight": i / (n * (n - 1) / 2),
                           "absolute_dice": mean(values), "delta": None}
                          for i, (name, values) in enumerate(zip(order[1:], future), 1)])
    if initial is not None:
        assert len(initial) == n and all(math.isfinite(p) and 0 <= p <= 1 for p in initial)
        deltas = [[p - init for p in values] for values, init in zip(future, initial[1:])]
        efwt = mean(p for values in deltas for p in values)
        if row["efwt"] is not None:
            assert abs(efwt - row["efwt"]) < 1e-6
        row.update(efwt=efwt, fwt=mean(values[-1] for values in deltas),
                   efwt_equal=mean(mean(values) for values in deltas),
                   efwt_without_last=mean(p for values in deltas[:-1] for p in values))
        for domain, gaps, init in zip(row["by_domain"], deltas, initial[1:]):
            domain.update(initial=init, delta=mean(gaps))
    return row


def route_summary(folder):
    paths = [folder / name for name in ("D2-test.json", "O2-test.json")]
    if not all(path.is_file() for path in paths):
        return None
    runs = [json.loads(path.read_text()) for path in paths]
    assert runs[0]["router"] == runs[1]["router"], "Shared deterministic route differs"
    routing = []
    for entry in runs[0]["router"]:
        confusion = entry["confusion"]
        hit = sum(row[i] for i, row in enumerate(confusion))
        count = sum(map(sum, confusion))
        routing.append(dict(entry, correct=hit, n=count, accuracy=hit / count,
                            macro_accuracy=mean(row[i] / sum(row) for i, row in enumerate(confusion))))
    rows = []
    for run in runs:
        assert sorted(run["seeds"]) == list("12345")
        for seed, matrix in run["seeds"].items():
            row = {"method": run["method"], "seed": int(seed)}
            adice = {}
            for source in ("oracle", "image"):
                adice[source] = mean(x[source] for x in matrix[-1])
                row[f"{source}_adice"] = adice[source]
                row[f"{source}_bwt"] = mean(matrix[-1][i][source] - matrix[i][i][source]
                                           for i in range(len(matrix) - 1))
            row["adice_delta"] = adice["image"] - adice["oracle"]
            row["bwt_delta"] = row["image_bwt"] - row["oracle_bwt"]
            rows.append(row)
    return {"tasks": runs[0]["tasks"], "routing": routing, "rows": rows,
            "stage_matrices": {run["method"]: run["seeds"] for run in runs},
            "summary": summaries(rows, ("method",), [
                "oracle_adice", "image_adice", "adice_delta", "oracle_bwt", "image_bwt", "bwt_delta"])}


def pct(value):
    return f"{100 * value:.2f}"


def stat(stats):
    if stats is None:
        return "—"
    value = pct(stats["mean"])
    return f"{value} ± {pct(stats['sd'])}" if stats["sd"] is not None else value


def paired_transfer(rows):
    sam = {(row["method"], row["seed"]): row for row in rows if row["track"] == "SAM no box"}
    differences = {}
    for metric in ("fwt", "efwt", "efwt_equal", "efwt_without_last"):
        values = [sam["SAM LoRA + ER", seed][metric] - sam["SAM LoRA", seed][metric]
                  for seed in range(1, 6)]
        differences[metric] = dict(describe(values), positive=sum(value > 0 for value in values))
    return differences


def render(result):
    lines = ["# 转投补实验 2 和 3", "",
             "所有 Dice 和转移量以百分数或百分点列出，RMA 为无量纲比例。± 为五个固定 seed 的样本标准差。", ""]
    route = result["organ_routing"]
    if route is not None:
        lines += ["## 2. Organ-CL 图像路由", "",
                  "冻结无框 SAM 分割 checkpoint。每阶段的路由器只使用已到达任务的训练图像，验证集用于置信度校准。",
                  "图像路由按病例选择一个已见器官头。误路由的目标器官 Dice 计 0。", "",
                  "| 阶段 | 正确 / 总病例 | 路由准确率 | 器官等权准确率 |",
                  "| --- | ---: | ---: | ---: |"]
        for i, row in enumerate(route["routing"], 1):
            lines.append(f"| {i} | {row['correct']} / {row['n']} | {pct(row['accuracy'])} | {pct(row['macro_accuracy'])} |")
        lines += ["", "| SAM 配置 | 已知 ID A-Dice | 图像路由 A-Dice | 配对差 | 已知 ID BWT | 图像路由 BWT |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for row in route["summary"]:
            method = {"D2": "Decoder-only", "O2": "LoRA"}[row["method"]]
            metrics = ("oracle_adice", "image_adice", "adice_delta", "oracle_bwt", "image_bwt")
            lines.append("| " + " | ".join([method, *[stat(row[key]) for key in metrics]]) + " |")
        lines += ["", "末阶段路由混淆如下，行为真实器官，列为预测器官。", "",
                  "| 真实器官 | 左房 | 前列腺 | 肝脏 | 脑肿瘤 |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for name, counts in zip(("左房", "前列腺", "肝脏", "脑肿瘤"),
                                route["routing"][-1]["confusion"]):
            lines.append("| " + " | ".join([name, *map(str, counts)]) + " |")
        lines += ["", "三个 MRI 数据源的解剖和采集特征不同，另一个任务使用 CT。"
                  "这组结果验证了当前任务流中的无已知测试 ID 推理，仍需以知道训练阶段和已到达标签为前提。"
                  "路由器可访问截至当时的历史训练图像，患者级端到端性能只在现有划分上估计。", ""]

    lines += ["## 3. 指标敏感性", "", "### RMA",
              "", "任务数按 Domain／Class／Organ 分别为 6／3／4。RMA 与绝对差均从第二阶段开始平均。"
              "敏感性分析在每个场景里去掉平均独立 Dice 最低的任务，排除规则只看参照分母。",
              "框架适配行使用相同 setting、seed 和划分的公共 ResUNet 独立训练参照，适配训练细节可能不同。", ""]
    for setting, refs in result["rma"]["references"].items():
        ranges = ", ".join(f"{i}={pct(x['min'])}–{pct(x['max'])}"
                           for i, x in enumerate(refs["per_stage"], 1) if i > 1)
        lines += [f"**{NAMES[setting]}** 独立训练 Dice 跨 seed 范围（阶段） {ranges}。"
                  f"敏感性分析去掉阶段 {refs['left_out_stage']}。", "",
                  "| 方法 | 协议 | 新任务 Dice | 相对独立训练差 | RMA | 去掉最低参照阶段的 RMA |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"]
        for row in result["rma"]["summary"]:
            if row["setting"] != setting:
                continue
            ratio = row["rma"]
            omitted = row["rma_without_weakest"]
            lines.append(f"| {row['method']} | {'旧协议' if row['track'] == 'ResUNet legacy' else '框架适配'} | "
                         f"{stat(row['new_task_dice'])} | {stat(row['absolute_gap'])} | "
                         f"{ratio['mean']:.4f} ± {ratio['sd']:.4f} | {omitted['mean']:.4f} ± {omitted['sd']:.4f} |")
        lines += [""]
    lines += ["Domain-CL 的四个旧方法在去掉最低参照域后保持均值排序。Class-CL 的 CIT 和 NeST、"
              "Organ-CL 的 CIT 和 CLIP-CIS 的 RMA 均值在排除相应低参照任务后由高于 1 变为低于 1。"
              "这里的 1 表示匹配独立训练参照。保留原 RMA，并与新任务绝对 Dice 和逐任务差值共同解读。", ""]
    lines += ["### Domain-CL 前向迁移", "",
              "标准 FWT 只比较紧邻的下一域。原 E-FWT 对所有阶段和未来域配对等权，"
              "未来域等权版本先在每个未来域内部平均。删末域按余下的上三角配对重新平均。"
              "真值框轨道的初始化和所有阶段都使用真值框。旧记录缺少零阶段逐域值时，保留日志中的原 E-FWT，其他差值留空。",
              "", "| 轨道 | 方法 | 标准 FWT | 原 E-FWT | 域等权 E-FWT | 去掉末域 E-FWT | 未来域绝对 Dice¹ |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in result["transfer_summary"]:
        keys = ("fwt", "efwt", "efwt_equal", "efwt_without_last", "future_pair_dice")
        lines.append("| " + " | ".join([row["track"], row["method"], *[stat(row.get(k)) for k in keys]]) + " |")
    paired = result["sam_er_minus_lora"]
    lines += ["", "¹ 与原 E-FWT 相同的配对权重，上三角直接平均。各域初始化、贡献和等权绝对 Dice 见 JSON。",
              "", "无框 SAM 的 ER 相对 LoRA，各指标同 seed 配对增量如下。", "",
              "| 标准 FWT | 原 E-FWT | 域等权 E-FWT | 去掉末域 E-FWT |",
              "| ---: | ---: | ---: | ---: |",
              "| " + " | ".join(f"{stat(m)}（{m['positive']}/5 提升）" for m in paired.values()) + " |",
              "", "### 旧任务顺序复核", "",
              "可追溯的完整记录覆盖默认顺序 1→2→3→4→5→6 和 Order A 4→5→3→2→6→1，两者共享 seed 1。",
              "旧顺序日志保留了原 E-FWT 与矩阵，零阶段逐域值未随日志归档。表中比较绝对 Dice 的汇总敏感性。",
              "", "| 方法 | 默认 E-FWT | Order A E-FWT | 默认等权未来域 Dice | Order A 等权未来域 Dice |",
              "| --- | ---: | ---: | ---: | ---: |"]
    by_method = defaultdict(dict)
    for row in result["order_rows"]:
        by_method[row["method"]][row["series"]] = row
    for method, orders in by_method.items():
        a, b = orders["Default"], orders["Order A"]
        lines.append("| " + " | ".join([method, pct(a["efwt"]), pct(b["efwt"]),
                                         pct(a["future_domain_dice"]), pct(b["future_domain_dice"])]) + " |")
    lines += ["", "默认顺序中 EWC 的原 E-FWT 最高。Order A 中 GSS 和 ER 接近，"
              "等权绝对 Dice 下两者换位。这里每个顺序只有一个 seed，报告描述性差异。", ""]
    return "\n".join(lines).rstrip() + "\n"


def main(folder):
    data = json.loads((folder / "矩阵输入.json").read_text())
    transfer_rows = [dict(transfer(row), track=row["track"]) for row in data["transfer_runs"]]
    result = {"organ_routing": route_summary(folder), "rma": rma_analysis(data),
              "transfer_rows": transfer_rows,
              "sam_er_minus_lora": paired_transfer(transfer_rows),
              "transfer_summary": summaries(transfer_rows, ("track", "method"), (
                  "fwt", "efwt", "efwt_equal", "efwt_without_last", "future_pair_dice",
                  "future_domain_dice", "adjacent_dice", "future_without_last", "final_adice")),
              "order_rows": [dict(transfer(row), series=row["series"]) for row in data["order_runs"]]}
    (folder / "汇总.json").write_text(json.dumps(result, indent=2) + "\n")
    (folder / "结果.md").write_text(render(result))


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
    main(root)
