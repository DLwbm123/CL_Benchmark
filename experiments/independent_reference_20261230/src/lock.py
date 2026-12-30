import jobs as J

if __name__ == '__main__':
    if not all(J.valid(i) for i in range(40)):
        raise RuntimeError('Complete all 40 independent fits before scoring.')
    if J.P('state/locked.json').exists():
        raise FileExistsError('Endpoints already locked.')
    J.dump('state/locked.json',dict(count=40,epoch=150))
