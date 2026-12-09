"""Take over the active queue and fill idle capacity without restarting trainers."""
import fcntl
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import time

root = Path.cwd()
plan = json.loads((root / "protocol.json").read_text())
status = root / plan["status"]
configurations = {
    config["key"]: (int(gpu), index, config)
    for gpu, lane in plan["lanes"].items()
    for index, config in enumerate(lane)
}
children = {}
committed = False
stop = False


def proc(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
    except FileNotFoundError:
        return None
    return {"state": fields[0], "parent": int(fields[1]), "start": int(fields[19]),
            "exit": int(fields[49]) if len(fields) > 49 else None}


def update():
    state["pending"] = sum(key not in state["jobs"] for key in configurations)
    temporary = status.with_suffix(".next")
    temporary.write_text(json.dumps(state, indent=2))
    temporary.replace(status)


def limits():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1_000_000_000, 1_000_000_000))


def completed_file(key):
    cfg = configurations[key][2]
    name = "summary.json"
    if cfg.get("test"):
        name = "val.private.json" if cfg.get("preflight") else "test.private.json"
    return (root / cfg["output"] / name).is_file()


def reap():
    finished = {}
    for key, (job, reader, writer) in list(children.items()):
        rc = job.poll()
        if rc is None:
            continue
        reader.close()
        writer.close()
        finished[key] = rc
        del children[key]
    for key, rc in finished.items():
        if rc == 0 and not completed_file(key):
            rc = 125
        state["jobs"][key].update(status="FINISHED" if rc == 0 else "FAILED",
                                  exit_code=rc, finished_utc_epoch=time.time())


def launch(gpu, config):
    key = config["key"]
    dest = root / config["output"]
    dest.mkdir(parents=True, exist_ok=True)
    logfile = dest / ("evaluate.log" if config.get("test") else "run.log")
    env = os.environ.copy()
    env.update(BUNDLE_CONFIG=json.dumps(config), CUDA_VISIBLE_DEVICES=str(gpu),
               PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    source = (root / config.get("entry", plan["worker"])).open("rb")
    logs = logfile.open("xb")
    remaining = str(max(1, int(deadline - time.time() - 20)))
    job = subprocess.Popen(["timeout", "--signal=TERM", "--kill-after=10", remaining,
                            "python", "-"], stdin=source, stdout=logs, stderr=subprocess.STDOUT,
                           env=env, preexec_fn=limits, start_new_session=True)
    children[key] = job, source, logs
    state["jobs"][key] = {
        "status": "RUNNING", "pid": job.pid, "gpu": gpu,
        "log": str(logfile.relative_to(root)), "started_utc_epoch": time.time(),
    }
    update()


def admit():
    gpu_ids = sorted(plan["lanes"])
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free,temperature.gpu,temperature.gpu.tlimit,utilization.gpu",
         "--format=csv,noheader,nounits", "-i", ",".join(gpu_ids)], text=True)
    caps = json.loads((root / plan.get("slots", "slots.json")).read_text())
    assert set(caps) == set(gpu_ids) and all(1 <= cap <= 3 for cap in caps.values())
    state["slot_limits"] = caps
    sensors = {}
    for row in rows.splitlines():
        gpu, memory, temp, margin, util = map(int, row.split(","))
        sensors[gpu] = {"free_mib": memory, "temp_c": temp, "headroom_c": margin, "util_pct": util}
    state["gpu"] = sensors
    other = Path("../20261208_organ/run67/state.json")
    sam_jobs = json.loads(other.read_text())["jobs"] if other.exists() else {}
    for gpu in map(int, gpu_ids):
        live = [job for job in state["jobs"].values()
                if job["status"] == "RUNNING" and job["gpu"] == gpu]
        before = len(live)
        meter = sensors[gpu]
        sam_live = sum(job["status"] == "RUNNING" and job["gpu"] == gpu for job in sam_jobs.values())
        if (before >= caps[str(gpu)] or before + sam_live >= 3
                or meter["free_mib"] < plan["min_gpu_free_mib"] or meter["headroom_c"] < 7):
            continue
        # A hot or saturated card can retain active jobs until it has room.
        if before >= 2 and (meter["headroom_c"] < 11 or meter["util_pct"] >= 88
                            or time.time() - max(job["started_utc_epoch"] for job in live) < 90):
            continue
        ready = []
        for key, (preferred, priority, config) in configurations.items():
            if key in state["jobs"]:
                continue
            dependency = config.get("depends_on")
            prerequisite = state["jobs"].get(dependency, {}).get("status")
            if prerequisite in ("FAILED", "SKIPPED"):
                state["jobs"][key] = {"status": "SKIPPED", "dependency": prerequisite}
                continue
            if dependency and prerequisite != "FINISHED":
                continue
            anchor = config.get("anchor")
            if anchor and not (root / anchor / "s01.pt").exists():
                if state["jobs"].get(config["anchor_key"], {}).get("status") in ("FAILED", "SKIPPED"):
                    state["jobs"][key] = {"status": "SKIPPED", "dependency": "anchor unavailable"}
                continue
            ready.append((not config.get("test", False), preferred != gpu, priority, key, config))
        if ready:
            launch(gpu, min(ready)[-1])


def on_term(signum, frame):
    global stop
    stop = True


def hard_stop():
    for key in list(children):
        job = state["jobs"][key]
        pid = job["pid"]
        current = proc(pid)
        if current is not None and current["state"] != "Z":
            os.killpg(pid, signal.SIGTERM)


lock = (root / "routing.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
signal.signal(signal.SIGTERM, on_term)
try:
    if status.exists():
        raise FileExistsError(status)
    state = {"status": "RUNNING", "started_utc_epoch": time.time(), "jobs": {},
             "parallel_dispatch_pid": os.getpid(), "scheduler": "parallel"}
    deadline = min(float(os.environ["DEADLINE_EPOCH"]), state["started_utc_epoch"] + plan["seconds"])
    state["deadline_utc_epoch"] = deadline
    update()
    committed = True
    while True:
        extra = root / "ready.json"
        if extra.exists():
            for slot, lane in json.loads(extra.read_text()).items():
                for index, row in enumerate(lane, 100):
                    configurations.setdefault(row["key"], (int(slot), index, row))
        reap()
        probes = ("p_M1_eval", "p_M2_eval", "p_M3_eval")
        if not extra.exists() and not (root / "preflight_failure.json").exists() and all(state["jobs"].get(key, {}).get("status") == "FINISHED" for key in probes):
            with (root / "qualify.py").open("rb") as gate:
                gate_status = subprocess.run(["python", "-"], stdin=gate)
            if gate_status.returncode:
                (root / "preflight_failure.json").write_text(json.dumps({"exit_code": gate_status.returncode}))
                state["scheduler_error"] = "Preflight metric or resource qualification failed"
            else:
                update()
                continue
        used = int(subprocess.check_output(["du", "-s", "-B1", "."], text=True).split()[0])
        state["allocated_bytes"] = used
        if stop or time.time() >= deadline - 25 or used >= plan["stop_bytes"] or shutil.disk_usage(root).free < 5 * 10**9:
            state["reason"] = "stop signal, original elapsed time, or storage limit"
            hard_stop()
            for _ in range(8):
                reap()
                if not children:
                    break
                time.sleep(2)
            break
        unseen = any(key not in state["jobs"] for key in configurations)
        if not unseen and not children:
            break
        if unseen:
            admit()
        update()
        time.sleep(4)
    state["status"] = "FINISHED" if (root / "ready.json").exists() and all(
        state["jobs"].get(key, {}).get("status") == "FINISHED" for key in configurations) else "FAILED"
    state["finished_utc_epoch"] = time.time()
    update()
    if state["status"] != "FINISHED":
        raise SystemExit(1)
except Exception as error:
    if committed:
        state["scheduler_error"] = repr(error)
        update()
    raise
