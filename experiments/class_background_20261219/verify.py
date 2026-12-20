"""Recompute the four cells and paired estimates from non-patient-level scores."""
from pathlib import Path
from statistics import mean, stdev
import csv
import math

ROOT = Path(__file__).resolve().parent
DIR = ROOT / "results"
def read(name):
    with (DIR / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def equal(x, y):
    if not math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=1e-8):
        raise ValueError((x, y))

def check():
    raw = read("seeds.csv")
    cells = [(m, l) for m in ["Sequential", "ER"] for l in ["CE", "UCE"]]
    keys = [(s, m, l) for s in range(1, 6) for m, l in cells]
    values = {(int(r["seed"]), r["method"], r["current_loss"]):r for r in raw}
    assert len(raw) == 20 and set(values) == set(keys)
    structures = "MYO LA LV RA RV AA PA".split()
    stages = read("stages.csv")
    tab = {(int(z["seed"]), z["method"], z["current_loss"], int(z["stage"])): z for z in stages}
    assert len(stages) == len(tab) == 60
    for k in keys:
        out = values[k]
        rows = [tab[k + (i,)] for i in [1, 2, 3]]
        first = tab[k[:2] + ("CE", 1)]
        for name in structures + ["task1"]:
            equal(first[name], rows[0][name])
        for row, count in zip(rows, [3, 5, 7]):
            equal(mean(float(row[c]) for c in structures[:count]), row["seen"])
        for c in structures:
            equal(rows[-1][c], out[c])
        fg = [float(out[c]) for c in structures]
        equal(mean(fg), out["FG7"])
        equal(mean(fg[:5]), out["Old5"])
        equal(mean(fg[5:]), out["New2"])
        final = [float(rows[-1][f"task{i}"]) for i in [1, 2, 3]]
        initial = [float(row[f"task{i}"]) for i, row in enumerate(rows, 1)]
        equal(mean(final), out["A_Dice"])
        equal(100*mean(final[i]/initial[i]-1 for i in [0,1]), out["BWTR"])
    labels = ["Sequential_CE", "Sequential_UCE", "ER_CE", "ER_UCE",
              "ER_gain_CE", "ER_gain_UCE", "UCE_gain_Sequential", "UCE_gain_ER", "interaction"]
    fields = list(raw[0])[3:]
    reported = read("summary.csv")
    summary = {(r["contrast"], r["metric"]):r for r in reported}
    assert len(reported) == len(summary) == len(labels)*len(fields)
    for field in fields:
        matrix = []
        for s in range(1, 6):
            a,b,c,d = [float(values[s,m,l][field]) for m,l in cells]
            assert all(math.isfinite(x) for x in (a,b,c,d))
            matrix.append([a,b,c,d,c-a,d-b,b-a,d-c,(d-b)-(c-a)])
        for name, col in zip(labels, zip(*matrix)):
            record = summary[name,field]
            assert int(record["seeds"]) == 5
            equal(mean(col), record["mean"])
            equal(stdev(col), record["sd"])
            if field == "FG7":
                print(f"{name:23} {mean(col):7.2f} ± {stdev(col):.2f}   {sum(x>0 for x in col)}/5 positive")
    print("Verified 20 cells, 60 stage entries and", len(summary), "summary rows.")

if __name__ == "__main__":
    check()
