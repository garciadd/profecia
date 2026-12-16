"""Isolated, resumable fitting jobs with epoch-level output."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import codecs
import json
import os
import selectors
import subprocess
import sys
import time
import copy
import pandas as pd

from profecia.data.master import write_json
from profecia.visualization.progress import EpochProgress
from .config import NEURAL


def _run_direct(job, view=None, periodic=None):
    folder = Path(job["directory"])
    folder.mkdir(parents=True, exist_ok=True)
    result = folder / "result.json"
    if result.exists():
        old = json.loads(result.read_text())
        if old["job_id"] != job["job_id"]:
            raise ValueError("Artefacto de otra tarea")
        return dict(label=job["label"], status="reused", path=str(folder))
    request = folder / "request.json"
    write_json(request, job)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).parents[2]) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUNBUFFERED"] = "1"
    env["MPLBACKEND"] = "Agg"
    for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
        env[key] = str(job["params"].get("threads", 4))
    process = None
    try:
        with (folder / "log.txt").open("a") as log:
            process = subprocess.Popen([sys.executable, "-u", "-m", "profecia.training.worker", str(request)],
                                       env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            sel = selectors.DefaultSelector()
            sel.register(process.stdout, selectors.EVENT_READ)
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            try:
                next_sync = time.monotonic() + 300
                while True:
                    if periodic is not None and time.monotonic() >= next_sync:
                        try: periodic()
                        except OSError as e: print(f"Checkpoint backup unavailable; local work retained: {e}",flush=True)
                        next_sync = time.monotonic() + 300
                    for event, _ in sel.select(.5):
                        chunk = os.read(event.fileobj.fileno(), 65536)
                        if chunk:
                            text = decoder.decode(chunk)
                            log.write(text)
                            log.flush()
                            if view is not None:
                                view.feed(text)
                        else:
                            sel.unregister(event.fileobj)
                    if process.poll() is not None and not sel.get_map():
                        break
            finally:
                sel.close()
            if process.returncode:
                tail = "\n".join((folder / "log.txt").read_text(errors="replace").splitlines()[-25:])
                raise RuntimeError(f"Fit failed. Log: {folder / 'log.txt'}\n{tail}")
        if not result.exists():
            raise RuntimeError("Fit did not publish its result")
        return dict(label=job["label"], status="finished", path=str(folder))
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def run_jobs(jobs, n_jobs=1, verbose=True):
    if any(j["config"]["model"]["name"] in NEURAL for j in jobs) and n_jobs > 1:
        import torch
        if torch.cuda.is_available() and any(j["params"].get("device", "auto") != "cpu" for j in jobs):
            raise ValueError("Use cv.n_jobs=1 for a single GPU")
    rows = []
    if n_jobs == 1:
        view = EpochProgress("PROFECIA", len(jobs)) if verbose else None
        try:
            for i, job in enumerate(jobs, 1):
                if view:
                    view.task(i, job["label"])
                rows.append(_run(job, view))
        except BaseException as e:
            if view:
                view.fail(str(e))
            raise
        else:
            if view:
                view.finish()
    else:
        # Threads coordinate fitting subprocesses.
        with ThreadPoolExecutor(max_workers=n_jobs) as executor:
            for future in as_completed([executor.submit(_run, job) for job in jobs]):
                row = future.result()
                rows.append(row)
                if verbose:
                    print(f"{len(rows)}/{len(jobs)} · {row['label']}", flush=True)
    return pd.DataFrame(rows)


def _run(job, view=None):
    from profecia.storage.workspace import workspace_lock, stage_training_inputs, publish
    from profecia.data.layout import project_directory
    primary=project_directory(job['config']['master_dir'])
    started=time.perf_counter()
    destination=Path(job['directory'])
    # Completed publications do not need data staging or process startup.
    result=destination/'result.json'
    if result.is_file():
        old=json.loads(result.read_text())
        if old['job_id']!=job['job_id']:
            raise ValueError('Artefacto de otra tarea')
        return dict(label=job['label'],status='reused',path=str(destination))
    with workspace_lock(job['config']) as local:
        if local is None:return _run_direct(job,view)
        stage_training_inputs(job['config'],local,job['split_root'],job.get('validation'))
        task=copy.deepcopy(job)
        task['requested_storage']=copy.deepcopy(job['config'].get('storage',{}))
        task['config']['master_dir']=str(local)
        task['config']['storage']['use_tmp_storage']=False
        task['split_root']=str(local/Path(job['split_root']).resolve().relative_to(primary))
        if job['validation']:task['validation']=str(local/Path(job['validation']).resolve().relative_to(primary))
        destination=Path(job['directory']);work=local/destination.resolve().relative_to(primary)
        if destination.exists():
            from profecia.storage.workspace import copy_inputs
            for source in destination.rglob('*'):
                if source.is_file() and not (work/source.relative_to(destination)).exists():
                    from profecia.storage.workspace import copy_file
                    copy_file(source,work/source.relative_to(destination))
        task['directory']=str(work)
        staged_at=time.perf_counter()
        backup=lambda:publish(work,destination,local,primary,checkpoints_only=True)
        try:
            row=_run_direct(task,view,backup)
        except BaseException:
            try:publish(work,destination,local,primary)
            except OSError:pass
            print(f'Local work retained for recovery: {work}',flush=True)
            raise
        fitted_at=time.perf_counter()
        write_json(work/'job_timing.json',dict(staging_seconds=staged_at-started,
            worker_seconds=fitted_at-staged_at,publication_seconds=None))
        publish(work,destination,local,primary)
        timing=dict(staging_seconds=staged_at-started,worker_seconds=fitted_at-staged_at,
                    publication_seconds=time.perf_counter()-fitted_at)
        write_json(work/'job_timing.json',timing)
        try:
            from profecia.storage.workspace import copy_file
            copy_file(work/'job_timing.json',destination/'job_timing.json')
        except OSError:
            # Scientific products were published; optional timing stays local.
            pass
        return {**row,'path':str(destination)}
