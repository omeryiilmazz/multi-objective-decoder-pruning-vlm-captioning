"""Fixed search protocol. No resource provisioning, final evaluation or test inference."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from hv_progress import progress

BASE = Path(__file__).resolve().parent
ROOT = Path("/workspace/caption_data")
OUT = Path("/workspace/study-v1")
PILOTS = Path("/workspace/pilot-results")
DEPTH = {"blip2":32, "florence2":12, "instructblip":24, "paligemma":18}
GROUPS = ("proxy", "proxy_alt")
SEEDS = (42,43,44)


def jobs():
    for name,n in DEPTH.items():
        for group in GROUPS:
            yield name, group, "sensitivity", 0, n+n//2-1
    for seed in SEEDS:
        for name in DEPTH:
            for group in GROUPS:
                for method in ("nsga2","random"):
                    yield name, group, method, seed, 300


def subpath(job):
    name,group,method,seed,_ = job
    return Path(name)/group/method/str(seed)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False))
    temp.replace(path)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def status():
    total = done = 0
    for j in jobs():
        folder = OUT/subpath(j)
        if (folder/"done.json").exists():
            done += 1
            total += j[-1]
        elif (folder/"evaluations.json").exists():
            n = len(read(folder/"evaluations.json")["rows"])
            total += n
            print("Partial", subpath(j), n, "/", j[-1])
    print("Completed jobs",done,"/ 56 | saved evaluations",total,"/ 14650")


def pilot_issues(model, passed, manifest_sha):
    info = passed["settings"]
    expected_beams = 3 if model=="florence2" else 1
    issues = []
    for key,want,got in [
        ("images",32,passed.get("images")),("settings.images",32,info.get("images")),
        ("batch",16,info.get("batch")),("beams",expected_beams,info["generation"].get("num_beams")),
        ("depth",DEPTH[model],info["checkpoint"].get("depth")),
        ("manifest",manifest_sha,passed.get("pilot_manifest"))]:
        if want!=got:
            issues.append(f"{key}: expected {want}, got {got}")
    # Model-level dtype can describe a retained FP32 component. The worker
    # rechecks exact pilot settings and counts real decoder weight dtypes.
    allowed = {"torch.float16"}
    if model in ("blip2","instructblip"):
        allowed.add("torch.float32")
    if info.get("dtype") not in allowed or not str(info.get("device")).startswith("cuda"):
        issues.append("incompatible dtype or device")
    for f in ("adapters.py","pilot.py","prepare.py"):
        if sha(BASE/f)!=info["source_hashes"].get(f):
            issues.append("source hash mismatch: "+f)
    return issues


def preflight():
    full = read(ROOT/"full.json")
    require(full["mode"]=="full" and full["unique_images"]==11432,"Repeat full data verification")
    manifests = {}
    for group in ("pilot",*GROUPS):
        manifests[group] = sha(ROOT/"manifests"/(group+".json"))
        require(manifests[group]==full["groups"][group]["manifest_sha256"],"Changed manifest: "+group)
    pilots = {}
    errors = []
    for model in DEPTH:
        valid = []
        files = sorted(PILOTS.glob(model+"-batch-*/16/passed.json"))
        for f in files:
            passed = read(f)
            info = passed["settings"]
            issues = pilot_issues(model, passed, manifests["pilot"])
            state = ", ".join(issues) if issues else "metadata OK"
            print(f"PILOT {model} {f.parent.parent.name} dtype={info.get('dtype')} | {state}",flush=True)
            if not issues:
                valid.append(f)
        if len(valid)!=1:
            errors.append(f"{model}: {len(valid)} matches in {len(files)} files under {PILOTS}")
        else:
            pilots[model] = str(valid[0].parent)
    require(not errors,"Pilot selection failed: "+" / ".join(errors))
    code = {f:sha(BASE/f) for f in ("adapters.py","pilot.py","prepare.py","run_search.py",
                                     "search.py","depth_sampling.py","hv_progress.py")}
    return dict(pilots=pilots,manifests=manifests,code=code,jobs=[list(j) for j in jobs()])


def verify_saved(folder, job, manifest, complete=False):
    name,group,method,seed,budget = job
    data = read(folder/"evaluations.json")
    cfg = data["config"]
    require((cfg["blocks"],cfg["method"],cfg["seed"],cfg["budget"])==
            (DEPTH[name],method,seed,budget),"Run configuration mismatch")
    require(cfg["context"]["proxy_sha256"]==sha(manifest),"Proxy mismatch")
    report = progress(data)
    require(not complete or report["complete"], "Incomplete archive")
    ids = [r["id"] for r in read(manifest)["images"]]
    require(len(set(ids))==len(ids)==200,"Invalid proxy")
    blank = replacement = 0
    for row in data["rows"]:
        mask = row["mask"]
        obj = read(folder/"candidates"/(mask+".json"))
        require("0" in mask and obj["mask"]==mask and obj["cider"]==row["cider"]
                and obj["sizes"]["parameter_drop"]==row["drop"]
                and [r["image_id"] for r in obj["records"]]==ids, "Invalid saved candidate "+mask)
        blank += sum(not r["caption"].strip() for r in obj["records"])
        replacement += sum("\ufffd" in r["caption"] for r in obj["records"])
    if complete:
        require(read(folder/"front.json")["identity"]==data["identity"],"Wrong front")
        if method=="random":
            peer = read(folder.parents[1]/"nsga2"/str(seed)/"evaluations.json")
            require([r["mask"] for r in peer["rows"][:30]]==[r["mask"] for r in data["rows"][:30]],
                    "Unmatched initial samples")
        if method=="sensitivity":
            singles = sorted((r["cider"],r["mask"].index("0")) for r in data["rows"]
                             if r["mask"].count("0")==1)
            require(len(singles)==DEPTH[name],"Missing single-block result")
            print("Lowest single-removal CIDEr (score, zero-based block):",singles[:3])
            print("Highest single-removal CIDEr (score, zero-based block):",singles[-3:])
        save(folder/"hv_progress.json",report)
        done = dict(identity=data["identity"],unique=budget,empty=blank,replacement=replacement,
                    seconds=report["curve"][-1]["evaluation_seconds"],hv=report["curve"][-1]["hv"],
                    archive_sha256=sha(folder/"evaluations.json"))
        save(folder/"done.json",done)
        print("DONE",subpath(job),done,flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=["status","check","first","run"])
    args = ap.parse_args()
    if args.action=="status":
        return status()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(args)


def execute(args):
    plan = preflight()
    path = OUT/"protocol.json"
    if path.exists():
        require(read(path)==plan,"Protocol changed. Do not mix runs.")
    print("CHECK PASSED | 56 jobs | 14650 evaluations | 2930000 captions",flush=True)
    # Preserve the original protocol and replay identity. Version the extension
    # separately since the original decoder had no result for these sequences.
    policy = dict(model="instructblip", on_unassigned_piece="empty_keep_raw_ids",
                  worker_sha256=sha(BASE/"instruct_worker.py"))
    extension = OUT/"decode_policy.json"
    if extension.exists():
        require(read(extension)==policy, "Decode policy changed")
    if args.action=="check":
        return
    if not path.exists():
        save(path,plan)
    if not extension.exists():
        save(extension,policy)
    for i,j in enumerate(jobs(),1):
        name,group,method,seed,budget = j
        if args.action=="first" and i>1:
            break
        folder = OUT/subpath(j)
        if (folder/"done.json").exists():
            require(read(folder/"done.json")["archive_sha256"]==sha(folder/"evaluations.json"),
                    "Completed archive changed")
            continue
        manifest = ROOT/"manifests"/(group+".json")
        if (folder/"evaluations.json").exists():
            verify_saved(folder,j,manifest)
        worker = BASE/"run_search.py"
        if name=="instructblip":
            worker = BASE/"instruct_worker.py"
            require(sha(worker)==policy["worker_sha256"], "Worker changed")
            folder.mkdir(parents=True,exist_ok=True)
            marker = folder/"decode_policy.json"
            if marker.exists():
                require(read(marker)["policy"]==policy, "Job decode policy changed")
            else:
                archive = folder/"evaluations.json"
                prior = read(archive)["rows"] if archive.exists() else []
                save(marker,dict(policy=policy, prior_count=len(prior),
                                 prior_sha256=sha(archive) if archive.exists() else None))
            print("DECODE POLICY",read(marker),flush=True)
        cmd = [sys.executable,"-u",str(worker),"--model",name,"--group",group,
               "--pilot",plan["pilots"][name],"--out",str(folder),"--root",str(ROOT),
               "--batch","16","--method",method,"--seed",str(seed),"--budget",str(budget)]
        if method!="sensitivity":
            cmd.append("--balanced")
        print(f"START {i}/56",subpath(j),flush=True)
        start = time.time()
        try:
            subprocess.run(cmd,check=True)
            verify_saved(folder,j,manifest,True)
        finally:
            with (OUT/"sessions.jsonl").open("a") as log:
                log.write(json.dumps(dict(job=list(j),start=start,end=time.time(),
                                          complete=(folder/"done.json").exists()))+"\n")
    status()
    print("FIRST JOB COMPLETE" if args.action=="first" else "SEARCH QUEUE COMPLETE")


if __name__=="__main__":
    main()
