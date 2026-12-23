#!/usr/bin/env python3
"""Complete frozen-object bidirectional recovery; no encoder/probe retraining.

The primary head is the existing time-aligned standardized ridge (alpha=.01).
GPU sufficient statistics are algebraically equivalent to expanded calibration
rows, including repeated static targets/sources and per-output target masks.
"""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"
import ctypes
ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import argparse
import csv
import gc
import fcntl
import hashlib
import itertools
import json
import time
import subprocess
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "DomainBed"))
S1 = ROOT / "experiments/full_sequence_har/stage1_axis_formal_per_timestep_128_v1"
S2 = ROOT / "experiments/full_sequence_har/stage2_decoupling_formal_per_timestep_128_v1"
CACHE = ROOT / "experiments/full_sequence_har/stage1_axis_formal/adapted_cache"
VERSION = "per_timestep_128_v1"
METHOD = "time_aligned_ridge_full_v1"
MLP_METHOD = "time_aligned_mlp32_150_full_v1"
SIDES = ("train", "val", "test")


def analysis_dir(head):
    parent=ROOT/"results_display/阶段一二_结果整理/per_timestep_128_v1"
    return parent/("全量双向恢复_MLP" if head=='mlp' else "全量双向恢复")


def read(path):
    return json.loads(Path(path).read_text())


def sha_ids(ids):
    return hashlib.sha256(json.dumps(ids, ensure_ascii=False).encode()).hexdigest()


def prepare_runtime():
    global torch, F, C, R
    import torch
    from domainbed import tactile_stage1_stage2_formal as F
    from domainbed.scripts import run_tactile_per_timestep_128_v1_calibration as C
    import review_per_timestep128_results as R
    R.torch, R.F, R.C = torch, F, C
    torch.set_num_threads(1)


class Design:
    """Source preprocessing fits train rows only, with an unpenalized intercept."""
    def __init__(self, z, temporal, device):
        self.temporal = temporal
        self.device = device
        self.x = {}
        train = np.asarray(z["train"], dtype=np.float64)
        flat = train.reshape(-1, train.shape[-1])
        mean, std = flat.mean(0), flat.std(0)
        std = np.where(std > 1e-12, std, 1.)
        for side, value in z.items():
            a = (np.asarray(value, dtype=np.float64) - mean) / std
            a = np.concatenate((a, np.ones(a.shape[:-1] + (1,))), axis=-1)
            self.x[side] = torch.as_tensor(a, device=device, dtype=torch.float64)
        self.d = self.x["train"].shape[-1]
        self.reg = torch.eye(self.d, device=device, dtype=torch.float64) * .01
        self.reg[-1, -1] = 0.
        self.g_cache = {}

    def fit(self, target):
        x = self.x["train"]
        temporal = target["temporal"]
        y = target["arrays"]["train"]
        mask = target["masks"]["train"]
        n = y.shape[0]
        t = y.shape[1] if temporal else 1
        p = y.shape[-1]
        values = (target["gpu"]["arrays"]["train"] if "gpu" in target else
                  torch.as_tensor(y, dtype=torch.float64, device=self.device))
        w = torch.zeros((self.d, p), dtype=torch.float64, device=self.device)
        mflat = mask.reshape(-1, p)
        if "groups" in target:
            groups = target["groups"]
        elif bool(mflat.all()):
            groups = [(None, np.arange(p))]
        else:
            packed = np.packbits(mflat, axis=0).T.copy()
            _, first, inverse = np.unique(packed, axis=0, return_index=True, return_inverse=True)
            groups = [(mflat[:, first[k]], np.flatnonzero(inverse == k)) for k in range(len(first))]
        for valid, cols in groups:
            if valid is not None and not valid.any():
                continue
            full = valid is None or bool(valid.all())
            key = (temporal, t, None if full else np.packbits(valid).tobytes())
            selected = torch.as_tensor(cols, device=self.device)
            ycols = values.index_select(-1, selected)
            if self.temporal and temporal:
                xr = x.reshape(-1, self.d)
                yr = ycols.reshape(n*t, len(cols))
                if not full:
                    indices = torch.as_tensor(np.flatnonzero(valid), device=self.device)
                    xr, yr = xr.index_select(0, indices), yr.index_select(0, indices)
                g = self.g_cache.get(key)
                if g is None:
                    g = xr.T @ xr + self.reg
                rhs = xr.T @ yr
            elif self.temporal:
                if full:
                    xr, yr = x, ycols
                else:
                    indices = torch.as_tensor(np.flatnonzero(valid), device=self.device)
                    xr, yr = x.index_select(0, indices), ycols.index_select(0, indices)
                g = self.g_cache.get(key)
                if g is None:
                    xf = xr.reshape(-1, self.d)
                    g = xf.T @ xf + self.reg
                rhs = xr.sum(1).T @ yr
            elif temporal:
                if full:
                    counts = torch.full((n,), t, device=self.device, dtype=torch.float64)
                    ysum = ycols.sum(1)
                else:
                    vm = torch.as_tensor(valid.reshape(n,t), device=self.device)
                    counts = vm.sum(1).to(torch.float64)
                    ysum = (ycols * vm[:,:,None]).sum(1)
                g = self.g_cache.get(key)
                if g is None:
                    g = x.T @ (x * counts[:,None]) + self.reg
                rhs = x.T @ ysum
            else:
                if full:
                    xr, yr = x, ycols
                else:
                    indices = torch.as_tensor(np.flatnonzero(valid), device=self.device)
                    xr, yr = x.index_select(0, indices), ycols.index_select(0, indices)
                g = self.g_cache.get(key)
                if g is None:
                    g = xr.T @ xr + self.reg
                rhs = xr.T @ yr
            # Cache only full-support statistics; partial masks may be huge in number.
            if full:
                self.g_cache[key] = g
            w[:, selected] = torch.linalg.solve(g, rhs)
        return w

    def predict(self, w, target, side):
        x = self.x[side]
        if self.temporal and not target["temporal"]:
            x = x.mean(1)
        prediction = x @ w
        if not self.temporal and target["temporal"]:
            prediction = prediction[:,None,:].expand(-1, target["arrays"][side].shape[1], -1)
        return prediction


class MLPDesign:
    """Same time-row wiring as ridge; nonlinear head before output averaging.

    Reuses the documented calibration MLP: D->32->P, ReLU, AdamW,
    150 updates of 2048 sampled training rows, validation selection every25.
    The time axis is never averaged before the nonlinear transformation.
    """
    def __init__(self,z,temporal,device):
        self.temporal=temporal;self.device=device;self.x={}
        train=np.asarray(z['train'],dtype=np.float64)
        flat=train.reshape(-1,train.shape[-1]);mu=flat.mean(0);std=flat.std(0)
        std=np.where(std>1e-12,std,1.)
        for side,value in z.items():
            a=((np.asarray(value,dtype=np.float64)-mu)/std).astype(np.float32)
            self.x[side]=torch.as_tensor(a,device=device)
        self.d=self.x['train'].shape[-1]+1

    def fit(self,target):
        from torch import nn
        torch.manual_seed(0)
        width=target['arrays']['train'].shape[-1]
        model=nn.Sequential(nn.Linear(self.d-1,32),nn.ReLU(inplace=True),nn.Linear(32,width)).to(self.device)
        opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
        if 'mlp_target_scale' not in target:
            train=target['arrays']['train'];valid=target['masks']['train']
            vals=train[valid].astype(np.float64)
            ymean=float(vals.mean()) if len(vals) else 0.
            ystd=float(vals.std()) if len(vals) else 1.
            if not np.isfinite(ystd) or ystd<=1e-8:ystd=1.
            target['mlp_target_scale']=(ymean,ystd)
        ymean,ystd=target['mlp_target_scale']
        # GPU targets are shared across source heads; normalized targets are
        # small views/cached tensors, never written as persistent features.
        if 'mlp_normalized' not in target:
            target['mlp_normalized']={s:((target['gpu']['arrays'][s]-ymean)/ystd).float() for s in SIDES}
        def nrows(side):
            x=self.x[side];y=target['arrays'][side]
            t=x.shape[1] if self.temporal else y.shape[1] if target['temporal'] else 1
            return len(y)*t,t
        def batch(side,indices,t):
            sample=indices//t
            x=(self.x[side].reshape(-1,self.d-1)[indices] if self.temporal else self.x[side][sample])
            y=(target['mlp_normalized'][side].reshape(-1,width)[indices] if target['temporal'] else target['mlp_normalized'][side][sample])
            mask=(target['gpu']['train_masks'][side].reshape(-1,width)[indices] if target['temporal'] else target['gpu']['train_masks'][side][sample])
            return x,y,mask
        def evaluate():
            model.eval();n,t=nrows('val');total=torch.zeros((),device=self.device);den=torch.zeros((),device=self.device)
            with torch.no_grad():
                for start in range(0,n,8192):
                    idx=torch.arange(start,min(start+8192,n),device=self.device)
                    x,y,m=batch('val',idx,t);err=(model(x)-y).square()
                    total+=(err*m).sum();den+=m.sum()
            model.train();return float((total/den.clamp_min(1.)).item())
        best=evaluate();best_step=0;state={k:v.detach().clone() for k,v in model.state_dict().items()}
        rng=np.random.RandomState(0);n,t=nrows('train')
        for step in range(1,151):
            indices=torch.as_tensor(rng.randint(0,n,size=2048),device=self.device)
            x,y,m=batch('train',indices,t);opt.zero_grad(set_to_none=True)
            err=(model(x)-y).square();loss=(err*m).sum()/m.sum().clamp_min(1.)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
            if step%25==0:
                value=evaluate()
                if np.isfinite(value) and value<best-1e-12:
                    best=value;best_step=step;state={k:v.detach().clone() for k,v in model.state_dict().items()}
        model.load_state_dict(state);model.eval()
        return {'model':model,'ymean':ymean,'ystd':ystd,'best_step':best_step,'best_val_scaled_mse':best}

    def predict(self,head,target,side):
        x=self.x[side];shape=x.shape[:-1];flat=x.reshape(-1,self.d-1);chunks=[]
        with torch.no_grad():
            for start in range(0,len(flat),8192):
                chunks.append(head['model'](flat[start:start+8192]).double()*head['ystd']+head['ymean'])
        y=torch.cat(chunks).reshape(tuple(shape)+(target['arrays'][side].shape[-1],))
        if self.temporal and not target['temporal']:y=y.mean(1)
        if not self.temporal and target['temporal']:y=y[:,None,:].expand(-1,target['arrays'][side].shape[1],-1)
        return y


def make_design(z,temporal,device,head):
    return (MLPDesign if head=='mlp' else Design)(z,temporal,device)


def target_data(cache, key, ids):
    temporal = bool(cache.keys[key]["static_meta"].get("structure") in ("time_field", "time_curve"))
    arrays, masks = {}, {}
    for side in SIDES:
        indices = [cache.id_to_idx[i] for i in ids[side]]
        raw = np.array(cache._arrays[key][indices], dtype=np.float32)
        mm = cache._masks.get(key)
        valid = np.isfinite(raw)
        if mm is not None:
            valid &= np.asarray(mm[indices], bool)
        shape = (len(indices), raw.shape[1], -1) if temporal else (len(indices), -1)
        arrays[side] = np.where(valid, raw, 0.).reshape(shape)
        masks[side] = valid.reshape(shape)
    counts = masks["train"].sum(0)
    sums = np.where(masks["train"], arrays["train"], 0.).sum(0, dtype=np.float64)
    baseline = sums / np.maximum(counts, 1)
    mflat=masks["train"].reshape(-1, arrays["train"].shape[-1])
    if bool(mflat.all()):
        groups=[(None,np.arange(mflat.shape[1]))]
    else:
        packed=np.packbits(mflat,axis=0).T.copy()
        _,first,inverse=np.unique(packed,axis=0,return_index=True,return_inverse=True)
        groups=[(mflat[:,first[k]],np.flatnonzero(inverse==k)) for k in range(len(first))]
    return {"key": key, "temporal": temporal, "arrays": arrays, "masks": masks,"groups":groups,
            "baseline": baseline, "counts": counts,
            "binary": bool(cache.keys[key]["static_meta"].get("binary")),
            "unit": cache.keys[key]["static_meta"].get("unit")}


def score(design, target):
    if "gpu" not in target:
        base=torch.as_tensor(target["baseline"],dtype=torch.float64,device=design.device)
        has=torch.as_tensor(target["counts"]>0,device=design.device)
        gpu={"arrays":{},"masks":{},"train_masks":{},"counts":{},"baseline_mse":{},"full":{}}
        for side in SIDES:
            y=torch.as_tensor(target["arrays"][side],dtype=torch.float64,device=design.device)
            train_mask=torch.as_tensor(target["masks"][side],device=design.device)
            mask=train_mask&has[None]
            count=int(mask.sum().item())
            full=bool(mask.all().item())
            error=(base[None]-y).square()
            baseline=(error.mean().item() if full else torch.where(mask,error,0.).sum().item()/count) if count else None
            gpu["arrays"][side]=y;gpu["masks"][side]=mask;gpu["counts"][side]=count
            gpu['train_masks'][side]=train_mask
            gpu["baseline_mse"][side]=baseline;gpu["full"][side]=full
        target["gpu"]=gpu
    w = design.fit(target)
    out = []
    for side in SIDES:
        y=target["gpu"]["arrays"][side];mask=target["gpu"]["masks"][side]
        count=target["gpu"]["counts"][side]
        if count:
            pred = design.predict(w, target, side)
            diff=(pred-y).square()
            error=(diff.mean().item() if target["gpu"]["full"][side] else torch.where(mask,diff,0.).sum().item()/count)
            base_error=target["gpu"]["baseline_mse"][side]
            value = 1-error/base_error if base_error > 1e-30 else None
        else:
            error = base_error = value = None
        out.append({"split": side, "S": value, "mse": error, "baseline_mse": base_error,
                    "n_valid": count, "n_instances": len(target["arrays"][side]),
                    "status": "ok" if value is not None else "not_estimable",
                    "reason": None if value is not None else "zero_baseline_or_no_train_supported_elements",
                    "target_binary": target["binary"], "target_unit": target["unit"],
                    "source_width": design.d-1,
                    "target_width": target["arrays"][side].shape[-1],
                    "source_temporal": design.temporal, "target_temporal": target["temporal"]})
        if isinstance(design,MLPDesign):
            out[-1].update({'best_step':w['best_step'],'best_val_scaled_mse':w['best_val_scaled_mse'],
                           'hidden':32,'updates':150,'batch_size':2048})
    return out


def aligned(obj, ids):
    out = {}
    for side in SIDES:
        position = {i:j for j,i in enumerate(obj["ids"][side])}
        out[side] = obj["z"][side][[position[i] for i in ids[side]]]
    return out


def concatenate(theta, remainder):
    assert theta["ids"] == remainder["ids"]
    temporal = theta["time"] or remainder["time"]
    z = {}
    for side in SIDES:
        a,b = theta["z"][side], remainder["z"][side]
        if temporal:
            t = a.shape[1] if theta["time"] else b.shape[1]
            if not theta["time"]: a = np.broadcast_to(a[:,None,:], (len(a),t,a.shape[-1]))
            if not remainder["time"]: b = np.broadcast_to(b[:,None,:], (len(b),t,b.shape[-1]))
        z[side] = np.concatenate((a,b),axis=-1)
    return {"ids": theta["ids"], "z":z, "time":temporal,
            "result": {"joint_encoder_trained":False}, "key":None}


def recovery_all(objects, cache, meta, source_names=None):
    """All ordered pairs on identical pairwise instance support.

    Joint targets are a tuple of original theta/R blocks. Independent ridge
    outputs are separable; their normalized error scores are averaged equally,
    never summing physical errors across different units.
    """
    rows = []
    targets = {}
    for source, src in objects.items():
        if source_names is not None and source not in source_names:
            continue
        designs = {}
        scored = {}
        for destination, dst in objects.items():
            if source == destination or destination == "joint": continue
            ids = {side:[i for i in src["ids"][side] if i in set(dst["ids"][side])] for side in SIDES}
            hashkey = tuple(tuple(ids[s]) for s in SIDES)
            binding = {s+"_ids_hash":sha_ids(ids[s]) for s in SIDES}
            if not all(ids.values()):
                for side in SIDES:
                    rows.append({**meta,"source":source,"target":destination,"split":side,
                                 "status":"insufficient_common_instances","S":None,**binding})
                continue
            if hashkey not in designs:
                designs[hashkey] = make_design(aligned(src,ids),src["time"],meta["device"],meta['head'])
            target_key = (dst["key"],hashkey)
            if target_key not in targets:
                targets[target_key] = target_data(cache,dst["key"],ids)
            records=score(designs[hashkey],targets[target_key])
            scored[destination]=records
            for record in records:
                rows.append({**meta,"source":source,"target":destination,**binding,
                             "target_aggregation":"single_native_object",**record})
        if "joint" in objects and source != "joint":
            blocks = []
            for target in ("theta","R"):
                if target in scored:
                    blocks.append(scored[target])
                elif target == source:
                    # A block of the joint target is the source itself; still
                    # recover its raw object with the same ridge, not identity.
                    ids=src["ids"]
                    design=make_design(src["z"],src["time"],meta["device"],meta['head'])
                    target_key=(src["key"],tuple(tuple(ids[s]) for s in SIDES))
                    if target_key not in targets:targets[target_key]=target_data(cache,src["key"],ids)
                    blocks.append(score(design,targets[target_key]))
            for j,side in enumerate(SIDES):
                valid=len(blocks)==2 and all(block[j]["S"] is not None for block in blocks)
                rows.append({**meta,"source":source,"target":"joint","split":side,
                             "S":float(np.mean([block[j]["S"] for block in blocks])) if valid else None,
                             "status":"ok" if valid else "not_estimable",
                             "target_aggregation":"equal_mean_S_of_theta_R_blocks",
                             "theta_block_S":blocks[0][j]["S"] if blocks else None,
                             "R_block_S":blocks[1][j]["S"] if len(blocks)>1 else None,
                             **{s+"_ids_hash":sha_ids(src["ids"][s]) for s in SIDES}})
        del designs
        gc.collect()
        print(json.dumps({**meta,"source_done":source,"n_directions":len(rows)//3},ensure_ascii=False),flush=True)
    return rows


def run(args):
    prepare_runtime()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    ds=args.dataset;cache=F.AdaptedCache(str(CACHE/ds))
    folds=sorted((S1/ds).glob("fold_*"),key=lambda p:int(p.name.split("_")[-1]))
    if args.folds is not None:folds=[p for p in folds if int(p.name.split("_")[-1]) in args.folds]
    fold_lock=None
    for fold_dir in folds:
        if fold_lock is not None:fold_lock.close()
        fold=int(fold_dir.name.split("_")[-1])
        lock_dir=out/ds/f"fold_{fold}";lock_dir.mkdir(parents=True,exist_ok=True)
        fold_lock=(lock_dir/".lock").open("a")
        fcntl.flock(fold_lock,fcntl.LOCK_EX)
        for protocol_file in sorted((fold_dir/"protocols").glob("*.json"),
                                    key=lambda p:(0 if p.stem=="task_loso" else 1 if p.stem=="identity_multiaction_pooled" else 2,p.stem)):
            protocol=protocol_file.stem
            if args.protocols and not any(protocol==p or protocol.startswith(p+"__") for p in args.protocols):continue
            protocol_result=read(protocol_file)
            common_meta={"dataset":ds,"fold":fold,"protocol":protocol,
                         "representation_version":VERSION,"head":args.head,"method":METHOD,
                         "alpha":.01 if args.head=='linear' else None,"device":args.device}
            result_dir=out/ds/f"fold_{fold}"/protocol
            result_dir.mkdir(parents=True,exist_ok=True)
            for stage in (1,2):
                if args.stages and stage not in args.stages:continue
                dest=result_dir/f"stage{stage}.csv";done=result_dir/f"stage{stage}.done.json"
                if done.exists() and read(done).get("method")==METHOD and read(done).get("full_stage"):
                    print(json.dumps({**common_meta,"skip_completed_stage":stage}),flush=True);continue
                started=time.monotonic();rows=[];coverage=[]
                if stage==1:
                    objects={}
                    for oid,r in protocol_result["objects"].items():
                        coverage.append({"node":oid,"status":r.get("status"),"evaluated":r.get("evaluated",False)})
                        if not r.get("evaluated"):continue
                        folder=fold_dir/"checkpoints"/protocol/oid
                        objects[oid]=R.features(folder,cache,oid,args.device);objects[oid]["key"]=oid
                    if objects:
                        rows=recovery_all(objects,cache,{**common_meta,"stage":1,"pairing":""},args.sources)
                    del objects
                else:
                    result=read(S2/ds/f"fold_{fold}"/"protocols"/protocol_file.name)
                    for pid,pair in result["pairings"].items():
                        if args.pairings and pid not in args.pairings:continue
                        objects={}
                        for role,r in pair.get("branches",{}).items():
                            coverage.append({"pairing":pid,"node":role,"status":r.get("status"),"evaluated":r.get("evaluated",False)})
                            if role=="joint" or not r.get("evaluated"):continue
                            key=r.get("input_key")
                            if not key:
                                key=(cache.branch_map[pid]["roles"][role]["input_key"] if role in cache.branch_map[pid]["roles"]
                                     else cache.branch_map[pid]["subterm_roles"][role])
                            folder=S2/ds/f"fold_{fold}"/"checkpoints"/protocol/pid/role
                            objects[role]=R.features(folder,cache,key,args.device);objects[role]["key"]=key
                        if "theta" in objects and "R" in objects:
                            objects["joint"]=concatenate(objects["theta"],objects["R"])
                        if objects:rows+=recovery_all(objects,cache,{**common_meta,"stage":2,"pairing":pid},args.sources)
                        del objects
                frame=pd.DataFrame(rows)
                frame.to_csv(str(dest)+".tmp",index=False);os.replace(str(dest)+".tmp",dest)
                info={**common_meta,"stage":stage,"n_rows":len(rows),"coverage":coverage,
                      "method":METHOD,"elapsed_sec":time.monotonic()-started,
                      "full_stage":args.sources is None and args.pairings is None}
                done.write_text(json.dumps(info,ensure_ascii=False,indent=2))
                print(json.dumps({**common_meta,"stage_done":stage,"rows":len(rows),"seconds":info["elapsed_sec"]}),flush=True)
                gc.collect()
    if fold_lock is not None:fold_lock.close()


def sweep(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    logdir=out/"logs";logdir.mkdir(exist_ok=True)
    datasets=["TactileSelfAction","TactileUnderPressureAction","TactileMovePortAction"]
    jobs=[(ds,int(p.name.split("_")[-1])) for ds in datasets
          for p in sorted((S1/ds).glob("fold_*"),key=lambda q:int(q.name.split("_")[-1]))]
    # Keep the task-wide main protocols first, followed by the independent
    # same-action identity protocols on the same completed models.
    pending=jobs[:];running={};done=[];errors=[]
    (out/"config.json").write_text(json.dumps({"version":VERSION,"method":METHOD,"alpha":.01 if args.head=='linear' else None,
        "head":args.head,"datasets":datasets,"n_folds":len(jobs),"protocols":"all saved protocols",
        "stage1":"all evaluated object pairs, both directions",
        "stage2":"all 12 pairings, X/theta/R/joint and existing subterms, all pairs",
        "joint_target_score":"equal mean of theta/R block S, both estimable required",
        "gpu_precision":"float32 head; float64 physical scores" if args.head=='mlp' else "float64",
        "mlp_config":{'hidden':32,'updates':150,'batch_size':2048,'lr':1e-3,'weight_decay':1e-4,
                      'seed':0,'grad_clip':5.,'selection':'minimum source-val masked MSE at step0/25/.../150'} if args.head=='mlp' else None,
        "time_alignment":"existing calibration row conventions",
        "features_and_weights_retained":False,"created_unix":time.time()},ensure_ascii=False,indent=2))
    while pending or running:
        for slot in [(g,s) for g in args.gpus for s in range(args.slots_per_gpu)]:
            if slot in running or not pending:continue
            gpu,slot_id=slot
            ds,fold=pending.pop(0)
            log=logdir/f"{ds}_fold{fold}.log";handle=log.open("a")
            cmd=[sys.executable,str(Path(__file__).resolve()),"--dataset",ds,"--folds",str(fold),
                 "--output",str(out),"--device",f"cuda:{gpu}","--head",args.head]
            process=subprocess.Popen(cmd,stdout=handle,stderr=subprocess.STDOUT)
            running[slot]=(process,handle,ds,fold)
            print(json.dumps({"launch":ds,"fold":fold,"gpu":gpu,"pid":process.pid}),flush=True)
        for slot,(proc,handle,ds,fold) in list(running.items()):
            result=proc.poll()
            if result is None:continue
            handle.close();del running[slot]
            record={"dataset":ds,"fold":fold,"returncode":result}
            (done if result==0 else errors).append(record)
            print(json.dumps({"finished":record,"completed_folds":len(done),"errors":len(errors)}),flush=True)
        state={"n_jobs":len(jobs),"completed":done,"errors":errors,
               "running":[{"gpu":g[0],"slot":g[1],"dataset":v[2],"fold":v[3],"pid":v[0].pid} for g,v in running.items()],
               "pending":len(pending),"updated_unix":time.time()}
        temp=out/"queue_state.json.tmp";temp.write_text(json.dumps(state,indent=2));os.replace(temp,out/"queue_state.json")
        if running:time.sleep(5)
    if errors:raise SystemExit(1)


def self_test():
    prepare_runtime()
    rng=np.random.RandomState(5)
    for st,tt in itertools.product([False,True],repeat=2):
        z={s:rng.randn(n,5,4) if st else rng.randn(n,4) for s,n in zip(SIDES,[9,4,3])}
        y={s:rng.randn(n,5,3) if tt else rng.randn(n,3) for s,n in zip(SIDES,[9,4,3])}
        m={s:rng.rand(*a.shape)>.2 for s,a in y.items()}
        target={"arrays":y,"masks":m,"temporal":tt}
        design=Design(z,st,"cpu");w=design.fit(target)
        rows={s:C._build_rows(z[s],[v for v in y[s]],[v for v in m[s]],st,tt) for s in SIDES}
        reference=C._std_fit_predict_linear(rows["train"],rows["val"],rows["test"])
        for s in SIDES:
            prediction=design.predict(w,target,s).numpy()
            expected=C._pred_from_rows(reference["predict"](rows[s]),rows[s]).reshape(prediction.shape)
            assert np.allclose(prediction,expected,rtol=1e-7,atol=1e-7),(st,tt,s,np.max(abs(prediction-expected)))
        counts=m["train"].sum(0)
        target.update({"baseline":np.where(m["train"],y["train"],0.).sum(0)/np.maximum(counts,1),
                       "counts":counts,"binary":False,"unit":"synthetic"})
        scores=score(design,target)
        from domainbed import tactile_sequence_component_encoders as E
        baseline=E.fit_train_mean_baseline(y["train"],m["train"],y["train"].shape[1:])
        for record in scores:
            s=record["split"]
            expected=C._pred_from_rows(reference["predict"](rows[s]),rows[s]).reshape(y[s].shape)
            stat=E._self_recovery_stats(expected,y[s],m[s],baseline)
            assert np.isclose(record["S"],stat["self_recovery_S"],rtol=1e-7,atol=1e-7),(st,tt,s,record,stat)
    print("PASS: all four temporal/static combinations, masked ridge, exact calibration equivalence")


def summarize(args):
    """Require complete run coverage, then pair directions on matching folds."""
    out=Path(args.output)
    destination=analysis_dir(args.head)
    destination.mkdir(parents=True,exist_ok=True)
    coverage=[];directions=[];expected_files=0
    datasets=["TactileSelfAction","TactileUnderPressureAction","TactileMovePortAction"]
    for ds in datasets:
        for fold_dir in sorted((S1/ds).glob("fold_*")):
            fold=int(fold_dir.name.split("_")[-1])
            for protocol_file in sorted((fold_dir/"protocols").glob("*.json")):
                for stage in (1,2):
                    expected_files+=1
                    result=out/ds/fold_dir.name/protocol_file.stem/f"stage{stage}.csv"
                    done=result.with_name(f"stage{stage}.done.json")
                    if not done.exists():
                        raise ValueError(f"unfinished full analysis: {done}")
                    info=read(done)
                    assert info["full_stage"] and info["method"]==METHOD,done
                    if stage==1:
                        count=sum(bool(r.get('evaluated')) for r in info['coverage'])
                        expected=count*(count-1)*3
                    else:
                        expected=0
                        groups={}
                        for record in info['coverage']:
                            groups.setdefault(record['pairing'],[]).append(record)
                        for entries in groups.values():
                            count=sum(bool(r.get('evaluated')) for r in entries)
                            expected+=count*(count-1)*3
                    assert info['n_rows']==expected,(done,info['n_rows'],expected)
                    registered=info['coverage']
                    if stage==2 and not registered:
                        original=read(S2/ds/fold_dir.name/'protocols'/protocol_file.name)
                        registered=[]
                        for pid,record in original['pairings'].items():
                            declared=['X','theta','R','joint']+(['theta_mean','theta_std'] if pid in ('T3','T4') else [])
                            registered.extend({'pairing':pid,'node':role,'status':record['status'],
                                               'evaluated':False,'reason':record.get('reason')}
                                              for role in declared)
                    for node in registered:
                        coverage.append({"dataset":ds,"fold":fold,"protocol":protocol_file.stem,
                                         "stage":stage,**node})
                    if info["n_rows"]:
                        frame=pd.read_csv(result,low_memory=False)
                        assert len(frame)==info["n_rows"],result
                        directions.append(frame)
    raw=pd.concat(directions,ignore_index=True)
    raw.to_csv(destination/"定向恢复_全部折.csv.gz",index=False,compression="gzip")
    pd.DataFrame(coverage).to_csv(destination/"对象与配对覆盖.csv",index=False)
    from present_stage12_results import ORDER,NAMES
    roles=["X","theta","R","joint","theta_mean","theta_std"]
    test=raw[raw.split=="test"].copy()
    test["pairing"]=test.pairing.fillna("")
    keys=["dataset","fold","protocol","stage","pairing"]
    assert not test.duplicated(keys+["source","target"]).any()
    paired=[]
    for group_key,group in test.groupby(keys,dropna=False,sort=False):
        order=ORDER if group_key[3]==1 else roles
        values={(r.source,r.target):r for r in group.itertuples()}
        nodes=[i for i in order if i in set(group.source)|set(group.target)]
        for a,b in itertools.combinations(nodes,2):
            forward=values.get((a,b));reverse=values.get((b,a))
            if forward is None or reverse is None:
                raise ValueError(f"missing reverse: {group_key,a,b}")
            for side in SIDES:
                assert getattr(forward,side+"_ids_hash")==getattr(reverse,side+"_ids_hash"),(group_key,a,b,side)
            valid=pd.notna(forward.S) and pd.notna(reverse.S) and forward.status==reverse.status=="ok"
            paired.append(dict(zip(keys,group_key))|{"A":a,"B":b,
                "S_A_to_B":forward.S,"S_B_to_A":reverse.S,"jointly_estimable":valid,
                "forward_status":forward.status,"reverse_status":reverse.status,
                "name_A":NAMES.get(a,a),"name_B":NAMES.get(b,b),
                **{side+"_ids_hash":getattr(forward,side+"_ids_hash") for side in SIDES}})
    pairs=pd.DataFrame(paired)
    # Missing models/layouts/independent-recording support stay in the grid as
    # explicit unavailable entries, never as a point at S=0.
    represented=set(tuple(r[c] for c in keys+["A","B"]) for r in paired)
    coverage_frame=pd.DataFrame(coverage)
    for key,group in coverage_frame.groupby(["dataset","fold","protocol","stage"],sort=False):
        for pairing,sub in ([('',group)] if key[3]==1 else list(group.groupby("pairing",sort=False))):
            order=ORDER if key[3]==1 else roles
            states={r.node:r.status for r in sub.itertuples()}
            nodes=[n for n in order if n in states]
            for a,b in itertools.combinations(nodes,2):
                identity=tuple(key)+(pairing,a,b)
                if identity in represented:continue
                paired.append(dict(zip(["dataset","fold","protocol","stage"],key))|{
                    "pairing":pairing,"A":a,"B":b,"S_A_to_B":None,"S_B_to_A":None,
                    "jointly_estimable":False,"forward_status":f"unavailable:{states[a]};{states[b]}",
                    "reverse_status":f"unavailable:{states[b]};{states[a]}",
                    "name_A":NAMES.get(a,a),"name_B":NAMES.get(b,b)})
    pairs=pd.DataFrame(paired)
    pairs.to_csv(destination/"双向恢复_全部折.csv.gz",index=False,compression="gzip")
    summary=[]
    for key,group in pairs.groupby(["dataset","protocol","stage","pairing","A","B"],sort=False):
        valid=group[group.jointly_estimable]
        summary.append(dict(zip(["dataset","protocol","stage","pairing","A","B"],key))|{
            "n_folds":len(group),"n_estimable_folds":len(valid),
            "S_A_to_B":valid.S_A_to_B.mean(),"S_B_to_A":valid.S_B_to_A.mean(),
            "forward_greater_fraction":(valid.S_A_to_B>valid.S_B_to_A).mean(),
            "S_A_to_B_min":valid.S_A_to_B.min(),"S_B_to_A_min":valid.S_B_to_A.min(),
            "name_A":group.name_A.iloc[0],"name_B":group.name_B.iloc[0],
            "representation_version":VERSION,"head":args.head,"method":METHOD})
    table=pd.DataFrame(summary)
    table.to_csv(destination/"双向恢复_全对象汇总.csv",index=False)
    info={"representation_version":VERSION,"method":METHOD,"head":args.head,"alpha":.01 if args.head=='linear' else None,
          "n_stage_protocol_files":expected_files,"n_direction_split_rows":len(raw),
          "n_paired_fold_rows":len(pairs),"n_summary_pairs":len(table),
          "datasets":datasets,"protocols":sorted(raw.protocol.unique()),
          "all_objects":True,"all_pairings":True,"all_folds":True,"all_saved_protocols":True,
          "raw_scores_clipped":False,"sources":str(out),"generated_unix":time.time()}
    (destination/"manifest.json").write_text(json.dumps(info,ensure_ascii=False,indent=2))
    description=("**MLP**：D→32→P，ReLU，AdamW，lr=1e−3、weight_decay=1e−4，150次更新，每次2048个训练行；"
                 "每25步以源验证MSE选模，seed=0。" if args.head=='mlp' else "**Linear** 时间对齐ridge，alpha=0.01。")
    (destination/"README.md").write_text(
        "# 全量双向连续恢复\n\n"
        f"版本：`{VERSION}`；本结果恢复头为 {description}"
        f"全部43折、所有已保存协议，共检查 {expected_files} 个阶段／协议结果块。"
        f"保留 {len(raw):,} 条方向×split记录，{len(table):,} 条汇总配对。\n\n"
        "## 覆盖\n\n"
        "- 阶段一：43个登记对象的全部两两方向；布局不适用等情况单独登记。\n"
        "- 阶段二：全部12组配对内X、theta、R、joint两两方向；T3/T4保留均值、标准差子项。\n"
        "- 动作LOSO、同动作身份、混合动作身份分别计算和绘图。MovePort同动作独立录制不足时标不可用，不产生零分点。\n"
        "- 不混用旧8维结果；图与表明确登记Linear／MLP。\n\n"
        "## 数学与拟合\n\n"
        "恢复目标是相应适配对象的实际数组，源是其冻结编码。连续时间源使用每时刻特征，"
        "不压成整段128维；时间到静态沿用现有校准头：逐时间行拟合，预测后时间平均；"
        "静态到时间显式广播。源标准化仅拟合共同训练实例；时间行不算新增独立实例。"
        "MLP在每时刻先做非线性变换，再对静态目标取预测的时间平均；不是先平均Z后接MLP。"
        "该头不添加全序列交互或时间输入，因此单靠增加非线性仍不保证能表达全程极值／事件。"
        "各方向使用同一对对象共同的train/val/test实例；两向配对均值只使用两向都可估计的相同折。\n\n"
        "S=1−MSE(pred,target)/MSE(train_valid_mean,target)，训练有效均值逐目标位置拟合。"
        "负S不截断；无训练支持、无有效评价或基线为零不估计。二值目标以实际0/1数组作为"
        "MSE回归目标；预测不强制sigmoid或截成[0,1]，它不是二值编码器自身的BCE解码。\n\n"
        "joint源由冻结theta/R特征拼接，必要时沿时间广播静态因子，不另训joint编码器。"
        "joint目标按原始theta/R两个块分别拟合和评分，只有两块均可估计才等权平均两个S；"
        "块分数一并保留，避免混加不同量纲的MSE。S不是真实互信息，恢复方向差异也不证明物理不可逆。\n\n"
        "## 图与数据\n\n"+
        ("主图按用户指定的矩阵样式，把Linear与MLP放在同一张图的两个面板，行是来源A、列是目标B；"
         "反向在转置位置读取。对象顺序、数值定义和色标相同；颜色范围[-1,1]，低于−1颜色饱和，"
         "但格内原始负值和CSV均不截断。恢复S与动作／身份探针U分开。\n\n" if args.head=='mlp' else
         "主图分别提供全部对象对、完整场对全部派生量、阶段二全部配对；同动作身份有单独补充页。"
         "坐标的正半轴保持S原尺度；负半轴仅显示时按S/(1−S)压缩，未删除任何有限负值。"
         "原始分数与不可用状态保留在CSV，白框是[0,1]²，不使用F的0.1/0.9阈值。\n\n")+
        "- [全对象配对汇总](双向恢复_全对象汇总.csv)\n"
        "- [双向逐折记录](双向恢复_全部折.csv.gz)\n"
        "- [全部定向记录（含train/val/test）](定向恢复_全部折.csv.gz)\n"
        "- [对象与配对覆盖](对象与配对覆盖.csv)\n"
        "- [对象编号](表_对象编号.csv)\n\n"
        "计算入口：`results_display/scripts/full_bidirectional_recovery.py --sweep`。"
        "汇总后`--summarize`、绘图`--plot`，再用`publish_per_timestep128_results.py`更新原阶段目录。"
        "中间特征和恢复头不长期保存，正式编码器与缓存始终只读。\n")
    print(json.dumps(info,ensure_ascii=False),flush=True)
    return destination


def plots(args):
    """All points retained; compress only the display of unbounded negative S."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from present_stage12_results import setup_style,ORDER,NAMES
    from publish_per_timestep128_results import publication_name, publication_section
    setup_style()
    base=analysis_dir(args.head)
    table=pd.read_csv(base/"双向恢复_全对象汇总.csv").fillna({"pairing":""})
    public_root=base.parent.parent
    datasets={"TactileSelfAction":"自采","TactileUnderPressureAction":"UnderPressure","TactileMovePortAction":"MovePort"}
    protocol_titles={"task_loso":"动作协议","identity_multiaction_pooled":"身份协议 · 多动作"}
    old_index=read(base/"图表索引.json") if (base/"图表索引.json").exists() else []
    figure_index=[r for r in old_index if any(s in r.get('file','') for s in ('母量子量','母子恢复')) or r.get('head')=='mlp']
    def transform(values):
        values=np.asarray(values,dtype=float)
        out=values.copy();neg=out<0;out[neg]=out[neg]/(1-out[neg]);return out
    def square(ax,group,title,highlight=False):
        ax.set_facecolor("#f4f6f8")
        ax.add_patch(Rectangle((0,0),1,1,facecolor="white",edgecolor="#94a3b8",lw=.7,zorder=0))
        ax.axhline(0,color="#b5bfcb",lw=.6);ax.axvline(0,color="#b5bfcb",lw=.6)
        ax.plot([-1,1],[-1,1],ls=":",lw=.7,color="#b5bfcb")
        valid=group[(group.n_estimable_folds>0)&group.S_A_to_B.notna()&group.S_B_to_A.notna()]
        if highlight:
            important=valid.A=="field.load"
            ax.scatter(transform(valid.loc[~important,"S_A_to_B"]),transform(valid.loc[~important,"S_B_to_A"]),
                       s=12,alpha=.25,color="#718695",edgecolors="none",zorder=2)
            ax.scatter(transform(valid.loc[important,"S_A_to_B"]),transform(valid.loc[important,"S_B_to_A"]),
                       s=25,alpha=.85,color="#326d9d",edgecolors="white",linewidth=.25,zorder=3)
        else:
            for pid,g in valid.groupby("pairing",sort=False):
                ax.scatter(transform(g.S_A_to_B),transform(g.S_B_to_A),s=20,alpha=.6,label=pid or None,edgecolors="none")
        ax.set(xlim=(-1.04,1.04),ylim=(-1.04,1.04),xlabel="S(A→B)",ylabel="S(B→A)")
        ticks=[-100,-1,0,.5,1];positions=transform(ticks)
        ax.set_xticks(positions);ax.set_xticklabels(["−100","−1","0","0.5","1"])
        ax.set_yticks(positions);ax.set_yticklabels(["−100","−1","0","0.5","1"])
        ax.tick_params(labelsize=8);ax.set_aspect("equal")
        ax.set_title(title,loc="left",fontsize=11,pad=9)
        ax.text(.5,-.23,f"可估计 {len(valid)} / 登记 {len(group)} 对",transform=ax.transAxes,ha="center",fontsize=8,color="#64748b")
    def save(fig,name,stage,scope):
        canonical=publication_name(stage,name,scope,'linear')
        if canonical is None:
            plt.close(fig)
            return
        path=public_root/('01_阶段一' if stage==1 else '02_阶段二')/publication_section(canonical,scope)/canonical
        path.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(path,dpi=170,bbox_inches="tight",pad_inches=.15);plt.close(fig)
        figure_index.append({"file":path.name,"stage":stage,"scope":scope,
                             "png":str(path.relative_to(public_root)),
                             "representation_version":VERSION,"head":"linear"})
    for protocol,title in protocol_titles.items():
        for stage in (1,2):
            fig,axes=plt.subplots(1,3,figsize=(14,6.2))
            fig.subplots_adjust(left=.06,right=.98,top=.80,bottom=.30,wspace=.28)
            label="阶段一" if stage==1 else "阶段二"
            fig.suptitle(f"{label} · 全量双向连续恢复关系空间",x=.04,ha="left",fontsize=17,fontweight="bold")
            fig.text(.04,.92,f"{VERSION} | {title} | 全部外层折 | Linear | "+
                     ("全部已评价对象两两关系" if stage==1 else "全部12组配对；X / θ / R / 联合及均值、标准差子项"),fontsize=9,color="#64748b")
            for ax,(ds,short) in zip(axes,datasets.items()):
                g=table[(table.dataset==ds)&(table.protocol==protocol)&(table.stage==stage)]
                square(ax,g,short,highlight=stage==1)
            if stage==2:
                handles,labels=axes[0].get_legend_handles_labels()
                fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.12),ncol=6,frameon=False,fontsize=7)
            fig.text(.04,.075,"蓝点：完整场与子量；灰点：其他对象对。A、B按登记顺序固定；点为两向均可估计的共同折均值。" if stage==1 else
                     "每点为一个配对内的两种输入；联合目标按 θ、R 两个原始块的 S 等权平均，不混加不同单位误差。",fontsize=9,color="#64748b")
            fig.text(.04,.025,"正 S 保持线性；负 S 仅显示位置按 S/(1−S) 压缩，原始负值全部保留于CSV。白框为 [0,1]²；不套用F阈值。",fontsize=8,color="#64748b")
            suffix="" if protocol=="task_loso" else "_身份多动作"
            save(fig,f"图_{label}_双向恢复关系空间{suffix}",stage,protocol)
        # Full-field edges deserve their own readable page, not two examples.
        fig,axes=plt.subplots(1,3,figsize=(14,6.2))
        fig.subplots_adjust(left=.06,right=.98,top=.80,bottom=.26,wspace=.28)
        fig.suptitle("阶段一 · 完整场与全部派生量的双向恢复",x=.04,ha="left",fontsize=17,fontweight="bold")
        fig.text(.04,.92,f"{VERSION} | {title} | 全部外层折 | A=完整场F；B=每个已登记子量",fontsize=9,color="#64748b")
        for ax,(ds,short) in zip(axes,datasets.items()):
            g=table[(table.dataset==ds)&(table.protocol==protocol)&(table.stage==1)&(table.A=="field.load")]
            square(ax,g,short,highlight=True)
            for r in g[g.n_estimable_folds>0].itertuples():
                ax.annotate(f"{ORDER.index(r.B)+1:02d}",(transform([r.S_A_to_B])[0],transform([r.S_B_to_A])[0]),
                            xytext=(2,2),textcoords="offset points",fontsize=5.5,color="#326d9d")
        fig.text(.04,.075,"编号按对象登记顺序，对应 表_对象编号.csv；不把布局不适用或常量目标画成零分。",fontsize=9,color="#64748b")
        fig.text(.04,.025,"正 S 保持线性；负 S 仅显示位置按 S/(1−S) 压缩。每点原始数值、折覆盖和名称见全对象汇总表。",fontsize=8,color="#64748b")
        save(fig,"图_阶段一_完整场与全部派生量_恢复关系空间"+("" if protocol=="task_loso" else "_身份多动作"),1,protocol)
    # Preserve separate same-action identity contexts instead of pooling them.
    for ds,short in datasets.items():
        protocols=sorted(p for p in table[table.dataset==ds].protocol.unique()
                         if p.startswith("identity_action__") and
                         table[(table.dataset==ds)&(table.protocol==p)].n_estimable_folds.sum()>0)
        if not protocols:continue
        for stage in (1,2):
            columns=3;rows=int(np.ceil(len(protocols)/columns))
            fig,axes=plt.subplots(rows,columns,figsize=(14,rows*4.4+1.6),squeeze=False)
            fig.subplots_adjust(left=.06,right=.97,top=.90,bottom=.09,hspace=.65,wspace=.3)
            fig.suptitle(f"{short} · 阶段{'一' if stage==1 else '二'} · 同动作身份双向恢复",x=.04,ha="left",fontsize=17,fontweight="bold")
            fig.text(.04,.94,f"{VERSION}；各动作单独显示；全部外层折；Linear",fontsize=9,color="#64748b")
            for ax,protocol in zip(axes.flat,protocols):
                g=table[(table.dataset==ds)&(table.protocol==protocol)&(table.stage==stage)]
                square(ax,g,protocol.split("__",1)[1],highlight=stage==1)
            for ax in list(axes.flat)[len(protocols):]:ax.axis("off")
            fig.text(.04,.025,"正 S 线性，负 S 显示位置按 S/(1−S) 压缩。空白/不可估计有独立覆盖记录；同动作不与多动作汇总混算。",fontsize=8,color="#64748b")
            save(fig,f"{short}_阶段{stage}_同动作身份_双向恢复",stage,"identity_action")
    pd.DataFrame([{"number":f"{i+1:02d}","object":oid,"name":NAMES[oid]} for i,oid in enumerate(ORDER)]).to_csv(base/"表_对象编号.csv",index=False)
    (base/"图表索引.json").write_text(json.dumps(figure_index,ensure_ascii=False,indent=2))
    print(json.dumps({"full_recovery_figures":len(figure_index),"directory":str(public_root)},ensure_ascii=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dataset")
    p.add_argument("--output",default=str(ROOT/"experiments/full_sequence_har/full_bidirectional_recovery_per_timestep_128_v1"))
    p.add_argument("--device",default="cuda:4")
    p.add_argument("--folds",nargs="+",type=int)
    p.add_argument("--protocols",nargs="+")
    p.add_argument("--stages",nargs="+",type=int)
    p.add_argument("--sources",nargs="+")
    p.add_argument("--pairings",nargs="+")
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--sweep",action="store_true")
    p.add_argument("--gpus",nargs="+",type=int,default=[4,5,6,7])
    p.add_argument("--slots-per-gpu",type=int,default=2)
    p.add_argument("--summarize",action="store_true")
    p.add_argument("--plot",action="store_true")
    p.add_argument("--head",choices=['linear','mlp'],default='linear')
    a=p.parse_args()
    if a.head=='mlp':
        METHOD=MLP_METHOD
        if a.output==str(ROOT/"experiments/full_sequence_har/full_bidirectional_recovery_per_timestep_128_v1"):
            a.output=str(ROOT/"experiments/full_sequence_har/full_bidirectional_recovery_mlp_per_timestep_128_v1")
    if a.self_test:self_test()
    elif a.sweep:sweep(a)
    elif a.summarize:summarize(a)
    elif a.plot and a.head=='mlp':
        subprocess.run(['/usr/local/anaconda3/bin/python',str(ROOT/'results_display/scripts/plot_recovery_matrices.py')],check=True)
    elif a.plot:plots(a)
    elif a.dataset:run(a)
    else:p.error("--dataset or --self-test required")
