"""Run the frozen lanes with shared disk and wall-time guards."""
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
plan_file = Path(os.environ["BUNDLE_PLAN"])
plan = json.loads(plan_file.read_text())
status_file = Path(plan["status"])
running = {}
state = {"status": "RUNNING", "started_utc_epoch": time.time(), "jobs": {}}
deadline = state["started_utc_epoch"] + plan["seconds"]
pending = {int(k): v[:] for k, v in plan["lanes"].items()}


def update():
    pending_count = sum(len(queue) for queue in pending.values())
    state["pending"] = pending_count
    tmp = status_file.with_suffix(".part")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(status_file)


def limits():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1_000_000_000, 1_000_000_000))


def stop_current():
    for proc, _, _, _ in running.values():
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
    end = time.monotonic() + 12
    for proc, _, _, _ in running.values():
        if proc.poll() is not None:
            continue
        try:
            proc.wait(timeout=max(0.1, end - time.monotonic()))
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def reap():
    for device, (job, reader, writer, config) in list(running.items()):
        rc = job.poll()
        if rc is None:
            continue
        reader.close()
        writer.close()
        state["jobs"][config["key"]].update(
            status="FINISHED" if rc == 0 else "FAILED",
            exit_code=rc, finished_utc_epoch=time.time())
        del running[device]


def launch(gpu, config):
    dest = Path(config["output"])
    dest.mkdir(parents=True, exist_ok=True)
    logfile = dest / ("evaluate.log" if config.get("test") else "run.log")
    env = os.environ.copy()
    env.update(BUNDLE_CONFIG=json.dumps(config), CUDA_VISIBLE_DEVICES=str(gpu),
               PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    source = (root / plan.get("worker", "worker.py")).open("rb")
    logs = logfile.open("xb")
    seconds = str(max(1, int(deadline - time.time() - 20)))
    proc = subprocess.Popen(
        ["timeout", "--signal=TERM", "--kill-after=10", seconds, "python", "-"],
        stdin=source, stdout=logs, stderr=subprocess.STDOUT, env=env,
        preexec_fn=limits, start_new_session=True)
    running[gpu] = (proc, source, logs, config)
    state["jobs"][config["key"]] = {
        "status": "RUNNING", "pid": proc.pid, "gpu": gpu, "log": str(logfile),
        "started_utc_epoch": time.time(),
    }


def on_term(signum, frame):
    raise InterruptedError(f"received signal {signum}")


signal.signal(signal.SIGTERM, on_term)
lock = (root / "owner.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
if status_file.exists():
    raise FileExistsError(status_file)
update()
try:
    while any(pending.values()) or running:
        reap()
        used = int(subprocess.check_output(["du", "-s", "-B1", "."], text=True).split()[0])
        state["allocated_bytes"] = used
        if (time.time() > deadline - 25 or used >= plan["stop_bytes"]
                or shutil.disk_usage(root).free < 5 * 10**9):
            raise RuntimeError("wall-time or storage guard")
        active_gpus = [gpu for gpu, queue in pending.items() if queue and gpu not in running]
        if active_gpus:
            rows = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                text=True)
            free = dict(tuple(map(int, row.split(","))) for row in rows.splitlines())
            for gpu in active_gpus:
                if free[gpu] < plan["min_gpu_free_mib"]:
                    continue
                config = pending[gpu][0]
                weight = root / "weights" / ("a.pth" if config["method"].startswith("D") else "b.pth")
                if not weight.is_file():
                    continue
                if config.get("depends_on"):
                    dependency = state["jobs"][config["depends_on"]]["status"]
                    if dependency != "FINISHED":
                        state["jobs"][config["key"]] = {"status": "SKIPPED", "dependency": dependency}
                        pending[gpu].pop(0)
                        continue
                launch(gpu, config)
                pending[gpu].pop(0)
        update()
        if any(pending.values()) or running:
            time.sleep(3)
except BaseException as exc:
    state["reason"] = repr(exc)
    stop_current()
    reap()
finally:
    state["status"] = ("FINISHED" if not any(pending.values()) and state["jobs"]
                       and all(job["status"] == "FINISHED" for job in state["jobs"].values())
                       else "FAILED")
    state["finished_utc_epoch"] = time.time()
    update()
if state["status"] != "FINISHED":
    raise SystemExit(1)
