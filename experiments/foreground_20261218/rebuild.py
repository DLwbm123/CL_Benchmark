"""Reconstruct the foreground results from aggregate task measurements, Python 3.9+."""
import csv
import itertools
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'scores'
avg = st.mean


def rows(table):
    with (ROOT / (table + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def close(a, b):
    if not math.isclose(float(a), float(b), abs_tol=1e-7):
        raise ValueError((a, b))


def grouping(table, keys):
    data = defaultdict(list)
    for row in rows(table):
        data[tuple(row[k] for k in keys.split())].append(row)
    return data


def task_metrics(data):
    data = sorted(data, key=lambda x: int(x['task']))
    final = [float(row['final']) for row in data]
    stats = dict(A_Dice=avg(final))
    if data[0]['method'] == 'Joint':
        return stats
    d = [float(row['acquisition']) for row in data]
    baseline = [float(row['independent']) for row in data[1:]]
    close(d[-1], final[-1])
    ratios = [a / b for a, b in zip(d[1:], baseline)]
    # Include every seed. Only positive acquisition scores define a relative change.
    change = [(b - a) / a for a, b in zip(d[:-1], final[:-1]) if a > 0]
    stats.update(BWTR=100*avg(change), RMA=avg(ratios), initial=avg(d),
                 old_initial=avg(d[:-1]), old_final=avg(final[:-1]),
                 new_Dice=avg(d[1:]), gap=avg(d[1:])-avg(baseline))
    return stats


def transfer(data):
    values = {(int(x['after_stage']), int(x['target'])):
              float(x['future'])-float(x['initial']) for x in data}
    assert set(values) == set(itertools.combinations(range(1, 7), 2))
    return dict(E_FWT=avg(values.values()), future=avg(float(x['future']) for x in data),
                baseline=avg(float(x['initial']) for x in data),
                adjacent=avg(v for (t, j), v in values.items() if t+1 == j),
                equal_target=avg(avg(values[t, j] for t in range(1, j)) for j in range(2, 7)),
                omit_last=avg(v for (t, j), v in values.items() if j < 6))


def rankings():
    data = [d for d in rows('scoring')]
    per_method = defaultdict(dict)
    for row in data:
        per_method[row['method']][row['seed']] = row
    labels = ['WCD', 'slice_fg', 'slice_nonempty', 'FG7']
    assert len(per_method) == 22
    results = []
    for col1, col2 in list(zip(labels, labels[1:])) + [('WCD', 'FG7')]:
        count = consistent = large = 0
        for a, b in itertools.combinations(per_method.values(), 2):
            assert len(a) == len(b) == 5
            u, v = [[float(a[s][col])-float(b[s][col]) for s in a] for col in (col1, col2)]
            x, y = avg(u), avg(v)
            if x*y < 0:
                count += 1
                consistent += all(p*x > 0 and q*y > 0 for p, q in zip(u, v))
                large += min(abs(x), abs(y)) > 5
        results.append((count, consistent, large))
        print(col1, col2, count, 'of 231, consistent', consistent, 'both gaps > 5', large)
    assert results == [tuple(int(x[k]) for k in ['reversed','consistent','both_gaps_gt5'])
                       for x in rows('reversals')]


def main():
    tasks = grouping('tasks', 'scenario method seed')
    heart = grouping('heart', 'method seed')
    future = grouping('future', 'method seed')
    expected = grouping('metrics', 'scenario method seed')
    assert set(tasks) == set(expected)
    table = defaultdict(lambda: defaultdict(list))
    for key, data in tasks.items():
        scenario, name, seed = key
        scores = task_metrics(data)
        if scenario == 'class':
            row, = heart[name, seed]
            scores['FG7'] = avg(float(row[k]) for k in 'MYO LA LV RA RV AA PA'.split())
            close(scores['FG7'], row['FG7'])
            scores['WCD'] = float(row['WCD'])
        if scenario == 'domain' and name != 'Joint':
            scores.update(transfer(future[name, seed]))
        check, = expected[key]
        for metric, v in scores.items():
            close(v, check[metric])
            table[scenario, name][metric].append(v)
    print('Scenario,Method,FG-7,A-Dice,BWTR,RMA,E-FWT,WCD')
    for (scenario, name), summary in table.items():
        values = []
        for metric in ['FG7', 'A_Dice', 'BWTR', 'RMA', 'E_FWT', 'WCD']:
            if metric not in summary:
                values.append('')
                continue
            x = summary[metric]
            assert len(x) == 5
            precision = 3 if metric == 'RMA' else 2
            values.append(f'{avg(x):.{precision}f} +/- {st.stdev(x):.{precision}f}')
        print(scenario, name.replace(',', ' '), *values, sep=',')
    for row in rows('buffer'):
        close(avg(float(row[f'final_{i}_pct']) for i in range(1,7)), row['final_A_Dice_pct'])
        change = [float(row[f'final_{i}_pct'])/float(row[f'initial_{i}_pct'])-1 for i in range(1,6)]
        close(100*avg(change), row['BWTR_pct'])
    rankings()


if __name__ == '__main__':
    main()
