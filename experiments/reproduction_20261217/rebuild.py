"""Recreate the reported aggregates from the released seed scores (standard library only)."""
import csv
import itertools
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
STRUCTURES = ("MYO", "LA", "LV", "RA", "RV", "AA", "PA")
COMPARISONS = (("wcd", "sfg"), ("sfg", "nemp"), ("nemp", "fg"), ("wcd", "fg"))


def read(name):
    with (HERE / "scores" / f"{name}.csv").open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def grouped(name, *keys):
    groups = {}
    for row in read(name):
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    for group, rows in groups.items():
        rows.sort(key=lambda r: int(r["seed"]))
        if len(rows) != 5 or len({r["seed"] for r in rows}) != 5:
            raise ValueError(f"Expected five distinct seeds for {group}")
    return groups


def values(rows, key):
    return [float(r[key]) for r in rows]


def summary(xs, digits=2):
    return f"{mean(xs):.{digits}f} +/- {stdev(xs):.{digits}f}"


def bwtr(initial, final):
    if len(initial) != len(final) or not initial or min(initial) <= 0:
        raise ValueError("BWTR needs matched old tasks with positive initial scores")
    return 100 * mean((y - x) / x for x, y in zip(initial, final))


def class_scores(matrix, seed):
    ref = next(r for r in read("reference") if int(r["seed"]) == int(seed))
    return {
        "A-Dice": mean(matrix[-1]),
        "BWTR": bwtr([matrix[0][0], matrix[1][1]], matrix[-1][:2]),
        "RMA": mean([matrix[1][1] / float(ref["d22"]), matrix[2][2] / float(ref["d33"])]),
    }


def table3():
    totals = []
    for row in read("sequential"):
        d = [[float(row[f"d{t}{i}"]) for i in range(1, t + 1)] for t in range(1, 4)]
        result = class_scores(d, row["seed"])
        z = next(x for x in read("cardiac_scoring")
                 if x["method"] == "Sequential" and x["seed"] == row["seed"])
        totals.append(dict(result, WCD=float(z["wcd"]), FG7=float(z["fg"])))
    return {k: summary(values(totals, k), 3 if k == "RMA" else 2) for k in totals[0]}


def retention():
    for (method,), rows in grouped("retention", "method").items():
        before = [values_one(r, "initial", 3) for r in rows]
        after = [values_one(r, "final", 4) for r in rows]
        ratios = [bwtr(a, b[:3]) for a, b in zip(before, after)]
        yield [method, *[summary(x) for x in zip(*after)],
               summary([mean(x) for x in before]), summary([mean(x[:3]) for x in after]),
               summary(ratios), summary([mean(x) for x in after])]


def values_one(row, stem, n):
    return [float(row[f"{stem}_{i}"]) for i in range(1, n + 1)]


def reversals(scores, a, b):
    # Check the direction of both gaps against the full-sample direction.
    for x, y in itertools.combinations(scores, 2):
        left, right = scores[x], scores[y]
        if [r["seed"] for r in left] != [r["seed"] for r in right]:
            raise ValueError("Seed labels must match")
        diffs = [[u - v for u, v in zip(values(left, k), values(right, k))] for k in (a, b)]
        gaps = [mean(d) for d in diffs]
        if gaps[0] * gaps[1] < 0:
            stable = all(t * g > 0 for d, g in zip(diffs, gaps) for t in d)
            yield frozenset((x, y)), stable, min(map(abs, gaps)) > 5


def sensitivity():
    scores = {method: rows for (method,), rows in grouped("retention", "method").items()
              if rows[0]["bwtr_including_background"]}
    for rows in scores.values():
        for r in rows:
            r["foreground_bwtr"] = bwtr(values_one(r, "initial", 3), values_one(r, "final", 3))
    for pair, _, _ in reversals(scores, "bwtr_including_background", "foreground_bwtr"):
        first, second = sorted(pair)
        def gaps(key):
            return [x - y for x, y in zip(values(scores[first], key), values(scores[second], key))]
        x = gaps("bwtr_including_background")
        y = gaps("foreground_bwtr")
        yield [first, second, round(mean(x), 2), round(mean(y), 2),
               sum(i * j < 0 for i, j in zip(x, y))]


def ranks():
    scores = {k: rows for (k,), rows in grouped("cardiac_scoring", "method").items()}
    support = {frozenset((r["higher_WCD"], r["lower_WCD"])): r for r in read("support")}
    ranges = {(r["a"], r["b"]): list(map(int, r["ordered_counts"].split()))
              for r in read("ranges")}
    n = len(scores) * (len(scores) - 1) // 2
    if n != 231 or len(support) != n:
        raise ValueError("Incomplete pair set")
    for a, b in COMPARISONS:
        found = list(reversals(scores, a, b))
        column = f"{a}_{b}_loo_support"
        if {pair for pair, _, _ in found} != {p for p, r in support.items() if r[column]}:
            raise ValueError("Leave-one-out summaries do not match the full-cohort reversals")
        persistent = sum(int(support[p][column]) == 9 for p, _, _ in found)
        counts = ranges[a, b]
        if len(counts) != 9:
            raise ValueError("Expected nine leave-one-out totals")
        yield [a, b, len(found), round(100 * len(found) / n, 1), sum(s for _, s, _ in found),
               sum(lg for _, _, lg in found), min(counts), max(counts), persistent]


def stages():
    for (method, t), rows in grouped("joint_structures", "method", "stage").items():
        yield [method, t, *[summary(values(rows, k)) if rows[0][k] else "--" for k in STRUCTURES]]


def binary(name):
    for (method,), rows in grouped(name, "method").items():
        fg = summary(values(rows, "fg"))
        if name == "organ":
            means = [f"{mean(values(rows, f'organ_{i}')):.1f}" for i in range(1, 5)]
            yield [method, *means, fg]
        else:
            delta = mean(values(rows, "ad_nn")) - mean(values(rows, "ad"))
            yield [method, fg, summary(values(rows, "fg_nn")), f"{delta:.2f}"]


def main():
    print("Table 3  Sequential")
    for k, v in table3().items():
        print(k, v)
    for title, result in [
        ("S7  Atrium / Prostate / Liver / Tumor / Old initial / Old final / Old BWTR / All final",
         retention()),
        ("Known-head BWTR reversals in the five matched methods, first minus second"
         " / Including background / Foreground / Seeds with reversal", sensitivity()),
        ("S13A  From / To / Reversals / % / All seeds / Both > 5 / Min / Max / All subsets", ranks()),
        ("S13B  Method / Stage / " + " / ".join(STRUCTURES), stages()),
        ("S14A  Bilinear / Nearest / Change in A-Dice", binary("domain")),
        ("S14B  Atrium / Prostate / Liver / Tumor / Mean", binary("organ")),
    ]:
        print("\n" + title)
        for row in result:
            print(*row, sep="\t")
    cardiac = {k: rows for (k,), rows in grouped("cardiac_scoring", "method").items()}
    omitted = []
    for seed in range(1, 6):
        kept = {k: [r for r in rows if int(r["seed"]) != seed] for k, rows in cardiac.items()}
        omitted.append(len(list(reversals(kept, "wcd", "fg"))))
    print("\nWCD versus FG-7 reversals, omitting seeds 1 to 5 in order:", *omitted)
    pooled = next(r for r in read("masks") if r["site"] == "All")
    print("\nMask Dice (%), all patients:", round(float(pooled["mask_dice"]), 2))


if __name__ == "__main__":
    main()
