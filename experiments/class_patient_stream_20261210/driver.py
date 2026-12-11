"""Run the preflight and fixed paired cohort jobs within a single wall-clock limit."""
from collections import deque
import errno
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import time

ROOT = Path(os.environ["BUNDLE_ROOT"])
HOURS = 23 * 3600 + 55 * 60
SIZE_LIMIT = 2_000_000_000
GPUS = (6, 7)
EXIT = False


def write(path, value):
    target = ROOT / path
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(target)


def cap_file():
    resource.setrlimit(resource.RLIMIT_FSIZE, (40_000_000, 40_000_000))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def size():
    return sum(p.stat().st_blocks * 512 for p in ROOT.rglob("*") if p.is_file())


def handle_stop(_signum, _frame):
    global EXIT
    EXIT = True


def run(queue, lanes, state, deadline, minimum_mib):
    waiting = deque(queue)
    active = {}
    oversize = False
    while waiting or active:
        oversize = size() >= SIZE_LIMIT
        stop = EXIT or time.time() >= deadline - 20 or oversize
        if stop:
            for _, proc in active.values():
                try:
                    proc.terminate()
                except OSError as err:
                    if err.errno != errno.ESRCH:
                        raise
            while waiting:
                job = waiting.popleft()
                state["jobs"][job["name"]] = {"state": "NOT_STARTED", "exit": None}
        for lane, (job, proc) in list(active.items()):
            code = proc.poll()
            if code is None:
                continue
            good = code == 0 and (ROOT / job["name"] / "scores.private.json").is_file()
            state["jobs"][job["name"]].update(state="DONE" if good else "FAILED", exit=code if code else 0 if good else 125,
                                            end_epoch=time.time())
            del active[lane]
        if waiting and not stop:
            free = subprocess.check_output(["nvidia-smi", "-i", "6,7", "--query-gpu=memory.free",
                                            "--format=csv,noheader,nounits"], text=True).splitlines()
            free = dict(zip(GPUS, map(int, free)))
            for lane, gpu in enumerate(lanes):
                if lane in active or not waiting or free[gpu] < minimum_mib:
                    continue
                free[gpu] -= minimum_mib
                job = waiting.popleft()
                child = os.environ.copy()
                child.update(CUDA_VISIBLE_DEVICES=str(gpu), BUNDLE_JOB=json.dumps(job))
                with (ROOT / "worker.py").open("rb") as entry, (ROOT / f"{job['name']}.log").open("xb") as log:
                    process = subprocess.Popen(
                        ["timeout", "--signal=TERM", "--kill-after=10", str(int(deadline - time.time()) - 10),
                         "python", "-"], env=child, stdin=entry, stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True, preexec_fn=cap_file)
                active[lane] = job, process
                state["jobs"][job["name"]] = {"state": "RUNNING", "pid": process.pid,
                                                "gpu": gpu, "start_epoch": time.time()}
        state.update(pending=len(waiting), bytes=size())
        if oversize:
            state["stop_reason"] = "storage"
        write("state.json", state)
        if waiting or active:
            time.sleep(4)
    return all(state["jobs"][job["name"]]["state"] == "DONE" for job in queue)


def main():
    signal.signal(signal.SIGTERM, handle_stop)
    signal.signal(signal.SIGINT, handle_stop)
    with (ROOT / "started").open("x") as f:
        started = time.time()
        f.write(f"{started}\n")
    deadline = started + HOURS
    inputs = [(method, arm) for method in ("sgd", "mib") for arm in ("disjoint", "reuse")]
    probes = [dict(name=f"p{i:02d}", method=method, arm=arm, seed=1, probe=True)
              for i, (method, arm) in enumerate(inputs, 1)]
    formal = [dict(name=f"r{i:02d}", method=method, arm=arm, seed=seed)
              for i, (seed, (method, arm)) in enumerate(
                  ((seed, config) for seed in range(1, 6) for config in inputs), 1)]
    write("jobs.json", {"probes": probes, "formal": formal})
    state = {"status": "PREFLIGHT", "start_epoch": started, "deadline_epoch": deadline,
             "bytes_at_start": size(), "jobs": {}}
    if run(probes, GPUS, state, deadline, 16000):
        peak = max(json.loads((ROOT / job["name"] / "scores.private.json").read_text())["peak_mib"]
                   for job in probes)
        reserve = max(16000, round(1.7 * peak + 4096))
        lanes = (6, 7, 6, 7) if reserve <= 30000 else GPUS
        state.update(status="RUNNING", reserve_mib=reserve, preflight_peak_mib=peak)
        success = run(formal, lanes, state, deadline, reserve)
        state["status"] = "DONE" if success else "FAILED_OR_INCOMPLETE"
    else:
        state["status"] = "PREFLIGHT_FAILED"
    state["end_epoch"] = time.time()
    write("state.json", state)


if __name__ == "__main__":
    main()
