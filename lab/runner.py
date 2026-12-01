"""Single-host cron runner. Only execute requests matching a manifest on origin/main."""
import datetime
import fcntl
import hashlib
import json
import os
import re
import signal
import socket
import subprocess as sp
import sys
import time
import traceback
from pathlib import Path

ROOT=Path(os.environ["DISID_RUNNER_ROOT"]).resolve()
REPO=ROOT/"bootstrap"
JOBS=ROOT/"jobs"
GITHUB="haowu1937/disid_git"
NAME=re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}")
MAX_BYTES=65536


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path,obj):
    temp=path.with_suffix(".new")
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n")
    temp.replace(path)


def clean(text):
    text=re.sub(r"https?://[^\s/@]+:[^\s/@]+@", "https://[redacted]@",text)
    return re.sub(r"(?:github_pat_|gh[pousr]_)[A-Za-z0-9_]+","[redacted]",text)[-6000:]


def run(*args,cwd=REPO,timeout=60):
    cp=sp.run(args,cwd=cwd,stdout=sp.PIPE,stderr=sp.PIPE,text=True,timeout=timeout)
    if cp.returncode:
        raise RuntimeError(f"{args[0]} {args[1]} exited {cp.returncode}: {clean(cp.stderr)}")
    return cp.stdout.strip()


def git(*args,cwd=REPO):
    return run("git",*args,cwd=cwd)


def record(job,**fields):
    path=job/"status.json"
    prior=json.loads(path.read_text()) if path.exists() else {}
    write(path,{**prior,**fields,"updated":now()})


def inspect_manifest(task,work):
    path=task["manifest"]
    if not re.fullmatch(r"lab/[a-z0-9_-]+\.json",path):
        raise ValueError("invalid job manifest path")
    spec=json.loads((work/path).read_text())
    if any(task.get(k)!=v for k,v in spec.items()):
        raise ValueError("request differs from pinned code manifest")
    gpu_count = spec["resources"]["gpu"]
    if gpu_count not in (0, 1):
        raise ValueError("This runner supports at most one GPU")
    if gpu_count == 1 and not re.fullmatch(r"[0-9]+|GPU-[a-fA-F0-9-]+", str(spec["resources"].get("device", ""))):
        raise ValueError("Single-GPU jobs must declare a device in their pinned manifest")
    return spec


def execute(job):
    t=json.loads((job/"request.json").read_bytes())
    work=job/"code"
    out=job/"output"
    out.mkdir(exist_ok=True)
    stage="prepare"
    started=time.monotonic()
    rc=None
    launched=False
    actual=None
    published={}
    try:
        if not re.fullmatch("[0-9a-f]{40}",t["code_sha"]):
            raise ValueError("invalid code SHA")
        git("merge-base","--is-ancestor",t["code_sha"],"origin/main")
        git("worktree","add","--detach",str(work),t["code_sha"])
        actual=git("rev-parse","HEAD",cwd=work)
        if actual!=t["code_sha"]:
            raise ValueError("worktree identity mismatch")
        spec=inspect_manifest(t,work)
        argv=spec["argv"].copy()
        if argv[0]=="python":
            argv[0]=sys.executable
        stage="compute"
        log=job/"compute.log"
        device = str(spec["resources"]["device"]) if spec["resources"]["gpu"] else ""
        env={**os.environ,"LAB_OUTPUT":str(out),"PYTHONUNBUFFERED":"1","CUDA_VISIBLE_DEVICES":device}
        with log.open("ab") as stream:
            child=sp.Popen(argv,cwd=work,env=env,stdout=stream,stderr=sp.STDOUT,start_new_session=True)
            launched=True
            record(job,stage=stage,pid=child.pid,pid_start=pid_start(child.pid),actual_sha=actual,started=now())
            deadline=time.monotonic()+spec["timeout_seconds"]
            while child.poll() is None:
                if time.monotonic()>deadline:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:
                        child.wait(timeout=10)
                    except sp.TimeoutExpired:
                        os.killpg(child.pid,signal.SIGKILL)
                        child.wait()
                    raise TimeoutError("compute exceeded timeout")
                record(job,stage=stage,heartbeat=now(),log_bytes=log.stat().st_size,
                       last_progress_unix=log.stat().st_mtime)
                time.sleep(2)
            rc=child.returncode
        if rc:
            with log.open("rb") as tail:
                tail.seek(max(0,log.stat().st_size-6000))
                raise RuntimeError(clean(tail.read().decode(errors="replace")))
        stage="export"
        for name in spec["artifacts"]:
            if Path(name).name!=name or not name.endswith(".json"):
                raise ValueError("invalid summary name")
            path=out/name
            if path.stat().st_size>MAX_BYTES:
                raise ValueError("summary exceeds 64 KiB: "+name)
            data=path.read_bytes()
            json.loads(data)
            published[name]=sha(data)
        state="completed"
        error=None
    except Exception:
        state="failed"
        error=clean(traceback.format_exc())
    result=dict(job_id=job.name,worker=t["worker"],host=socket.gethostname(),request_sha256=sha((job/"request.json").read_bytes()),
                requested_sha=t["code_sha"],actual_sha=actual,status=state,stage=stage,main_started=launched,
                compute_exit_code=rc,elapsed_seconds=round(time.monotonic()-started,2),artifacts=published,
                error=error,log_path=str(job/"compute.log"),output_dir=str(out),finished=now())
    write(job/"result.json",result)
    record(job,stage="awaiting_delivery",compute_status=state)


def deliver(job):
    t=json.loads((job/"request.json").read_text())
    branch="result/"+job.name
    prhead=job/"result.sha"
    if not prhead.exists():
        dest=job/"delivery"
        if not dest.exists():
            git("worktree","add","--detach",str(dest),"origin/lab-results")
        folder=dest/"results"/job.name
        folder.mkdir(parents=True,exist_ok=True)
        report=json.loads((job/"result.json").read_text())
        (folder/"result.json").write_bytes((job/"result.json").read_bytes())
        for name,digest in report["artifacts"].items():
            data=(job/"output"/name).read_bytes()
            if sha(data)!=digest:
                raise ValueError("output changed: "+name)
            (folder/name).write_bytes(data)
        git("add","--",str(folder.relative_to(dest)),cwd=dest)
        if git("diff","--cached","--name-only",cwd=dest):
            git("-c","user.name=DisID Runner","-c","user.email=runner@localhost","commit","-m","Inventory result "+job.name,cwd=dest)
        tmp=job/"result.tmp"
        tmp.write_text(git("rev-parse","HEAD",cwd=dest))
        tmp.replace(prhead)
    commit=prhead.read_text().strip()
    if os.environ.get("DISID_DELIVERY") == "branch":
        ref = "refs/heads/" + branch
        remote = git("ls-remote", "--refs", "origin", ref)
        expected = commit + "\t" + ref
        if not remote:
            # Create only if the ref is still absent when the server accepts the push.
            git("push", "--force-with-lease=" + ref + ":", "origin", commit + ":" + ref)
            remote = git("ls-remote", "--refs", "origin", ref)
        if remote != expected:
            raise RuntimeError("Unexpected remote result branch: " + remote)
        record(job, stage="delivered", result_branch=branch, result_sha=commit)
        print("Published", branch, commit, flush=True)
        return
    args=["gh","pr","list","--repo",GITHUB,"--base","lab-results","--head",branch,"--state","all",
          "--json","state,url,headRefOid"]
    matches=json.loads(run(*args))
    if not matches:
        git("push","origin",commit+":refs/heads/"+branch)
        run("gh","pr","create","--repo",GITHUB,"--base","lab-results","--head",branch,
            "--title","Lab result "+job.name,"--body",f"Request {job.name}; code {t['code_sha']}. See results/{job.name}/result.json.")
        matches=json.loads(run(*args))
    if len(matches)!=1 or matches[0]["headRefOid"]!=commit or matches[0]["state"]=="CLOSED":
        raise RuntimeError("unexpected result PR identity/state: "+str(matches))
    record(job,stage="delivered",pr=matches[0]["url"],result_sha=commit)
    print("Delivered",job.name,matches[0]["url"],flush=True)


def pid_start(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def scan():
    JOBS.mkdir(exist_ok=True)
    # Delivery can retry even when the queue fetch is temporarily unavailable.
    active=False
    for job in sorted(JOBS.iterdir()):
        if not job.is_dir() or job.name.startswith("."):
            continue
        status=json.loads((job/"status.json").read_text()) if (job/"status.json").exists() else {}
        if status.get("stage")=="delivered":
            continue
        if (job/"result.json").exists():
            try:
                deliver(job)
            except Exception as exc:
                print("Delivery pending",job.name,clean(str(exc)),flush=True)
        elif (job/"started").exists():
            # Never repeat a computation whose outcome is ambiguous after a restart.
            with (job/"alive.lock").open("a") as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    active=True
                    continue
            pid=status.get("pid")
            if pid and status.get("pid_start") and pid_start(pid)==status["pid_start"]:
                active=True
                print("Supervisor stopped, original child still exists:",job.name,flush=True)
                continue
            request=(job/"request.json").read_bytes()
            write(job/"result.json",dict(job_id=job.name,worker=json.loads(request)["worker"],
                request_sha256=sha(request),requested_sha=json.loads(request)["code_sha"],
                actual_sha=status.get("actual_sha"),status="interrupted",stage=status.get("stage"),
                main_started=bool(pid) or None,artifacts={},error="Supervisor stopped. Inspect local outputs before issuing a recovery job.",
                log_path=str(job/"compute.log"),finished=now()))
        else:
            if not (ROOT/"PAUSE").exists():
                launch(job)
            active=True
    retry=ROOT/"fetch.json"
    state=json.loads(retry.read_text()) if retry.exists() else {}
    if time.time()<state.get("retry_at",0):
        return
    try:
        git("fetch","--quiet","origin",*["refs/heads/"+b+":refs/remotes/origin/"+b for b in ("lab-requests","lab-results","main")])
        write(retry,{"scanned":now(),"failures":0})
    except Exception as exc:
        n=state.get("failures",0)+1
        write(retry,{"scanned":now(),"failures":n,"error":clean(str(exc)),"retry_at":time.time()+60*[1,2,5,15][min(n-1,3)]})
        raise
    if active or (ROOT/"PAUSE").exists():
        return
    target=os.environ["DISID_WORKER"]
    for name in git("ls-tree","-r","--name-only","origin/lab-requests","--","jobs").splitlines():
        jobid=Path(name).stem
        if not NAME.fullmatch(jobid) or name!="jobs/"+jobid+".json":
            continue
        job=JOBS/jobid
        if job.exists():
            continue
        raw=sp.check_output(["git","show","origin/lab-requests:"+name],cwd=REPO,timeout=30)
        t=json.loads(raw)
        if t["worker"]!=target or t["job_id"]!=jobid:
            continue
        tmp=JOBS/("."+jobid)
        tmp.mkdir(exist_ok=True)
        (tmp/"request.json").write_bytes(raw)
        record(tmp,stage="claimed",claimed=now(),request_sha256=sha(raw))
        tmp.rename(job)
        launch(job)
        break


def launch(job):
    with (job/"alive.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        with (job/"worker.log").open("ab") as stream:
            sp.Popen([sys.executable,__file__,"work",job.name,str(lock.fileno())],
                     pass_fds=(lock.fileno(),),stdout=stream,stderr=stream,start_new_session=True)


if __name__=="__main__":
    if sys.argv[1]=="work":
        job=JOBS/sys.argv[2]
        (job/"started").touch(exist_ok=False)
        execute(job)
    else:
        with (ROOT/"scan.lock").open("a") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                sys.exit(0)
            scan()
