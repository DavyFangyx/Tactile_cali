"""Explicit maintenance CLI. All evidence and rollback files live outside Dataset."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from .metadata import prepare_recording
from .selection import plan_recording, read_boundary_sources


def dump(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as f:
        json.dump(obj,f,ensure_ascii=False,separators=(',',':')); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def prepare(root, build, workspace):
    baseline=json.loads((build/'inventory/attempt01/FINAL.json').read_text())
    if baseline['status']!='success': raise ValueError('baseline not accepted')
    boundary=read_boundary_sources(workspace/'3_Result/processed/dataset_builds/20261120_dataset_compatibility_audit_v1/rgb/legacy_boundary_observations.csv')
    if len(boundary)!=409: raise ValueError('boundary baseline changed')
    db=sqlite3.connect(build/'inventory.sqlite')
    recordings=[str(Path(r[0]).parent) for r in db.execute("SELECT path FROM files WHERE path LIKE 'rgb/%/meta.json' ORDER BY path")]
    if len(recordings)!=445: raise ValueError('recording baseline changed')
    def one(rel):
        out=build/'candidate'/rel
        shard=build/'plans'/('/'.join(Path(rel).parts[1:])+'.json')
        if shard.exists():
            existing=json.loads(shard.read_text())
            for name,digest in existing['candidate_hashes'].items():
                if sha(out/name)!=digest: raise ValueError('candidate checkpoint changed '+str(out/name))
            return existing['counts']
        meta,bbox,clocks=prepare_recording(root,rel)
        conn=sqlite3.connect(build/'inventory.sqlite')
        inventory={r[0]:dict(zip(('size','mtime_ns','dev','ino'),r[1:])) for r in conn.execute('SELECT path,size,mtime_ns,dev,ino FROM files WHERE path>=? AND path<?', (rel+'/',rel+'0'))}; conn.close()
        manifest=workspace/'3_Result/processed/marker_removal/method_1_offset/deepfillv2'/meta['session']/'manifest.json'
        plan=plan_recording(root,rel,clocks,manifest,inventory=inventory,boundary_sources=boundary)
        dump(out/'meta.json',meta); dump(out/'bbox.json',bbox)
        plan['candidate_hashes']={name:sha(out/name) for name in ('meta.json','bbox.json')}
        dump(shard,plan)
        return plan['counts']
    counts={}; done=0
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(one,r):r for r in recordings}
        for f in as_completed(futures):
            c=f.result(); done+=1
            for k,v in c.items(): counts[k]=counts.get(k,0)+v
            dump(build/'prepare_status.json',dict(status='running',recordings=done,total=445,counts=counts,heartbeat=time.time()))
    expected=dict(legacy=699952,new=75819,selected=729059,removed=46712,boundary=409)
    for k,v in expected.items():
        if counts[k]!=v: raise ValueError((k,counts[k],v))
    # Small metadata files are fully hashed; unchanged bulk media rely on inode/size/mtime.
    protected=[]
    for r in db.execute('SELECT path,size,mtime_ns,dev,ino FROM files WHERE path NOT LIKE \'rgb/%\''):
        p=root/r[0]
        protected.append(dict(path=r[0],size=r[1],mtime_ns=r[2],dev=r[3],ino=r[4]))
    dump(build/'protected_identity.json',protected)
    (build/'candidate').mkdir(exist_ok=True)
    (build/'candidate/README.md').write_bytes(Path(__file__).with_name('README.candidate.md').read_bytes())
    # Final statistics are derived from the selected plan and unchanged asset inventory.
    stats={'schema':'tactile_dataset_statistics/v1','rgb':counts['selected'],'human_masks':db.execute("SELECT count(*) FROM files WHERE path LIKE 'rgb/%/human_masks/%.png'").fetchone()[0], 'bbox':0,'bvh23_labels':0,'recordings':445,'by_recording':{}}
    for rel in recordings:
        p=json.loads((build/'plans'/('/'.join(Path(rel).parts[1:])+'.json')).read_text())
        bbox=json.loads((build/'candidate'/rel/'bbox.json').read_text())
        n=len(bbox['bbox_xyxy_normalized']);stats['bbox']+=n
        stats['by_recording'][rel]={'rgb':p['counts']['selected'],'bbox':n,'by_camera':{str(c):sum(r['camera']==c and r['action']!='archive' for r in p['observations']) for c in range(1,5)}}
        old=json.loads((root/rel/'meta.json').read_text());stats['bvh23_labels']+=len(old['frames'])
    for name,pattern in [('original_bvh','bvh/%.bvh'),('smpl_npz','smpl/%.npz'),('smpl_bvh','smpl/%.bvh'),('pressure_npz','pressure/%.npz'),('calibrations','config/calibration/%.json'),('dated_sync','config/time_alignment/%/%.csv'),('foot_layout_files','config/foot_sensor_layout/%')]:
        stats[name]=db.execute('SELECT count(*) FROM files WHERE path LIKE ?', (pattern,)).fetchone()[0]
    if (stats['bbox'],stats['human_masks'],stats['bvh23_labels'])!=(75819,75819,75819): raise ValueError(stats)
    dump(build/'candidate/RGB_dataset_statistics.json',stats)
    dump(build/'PREPARED.json',dict(status='success',recordings=recordings,counts=counts,statistics=stats,finished_at=time.time()))
    dump(build/'prepare_status.json',dict(status='success',recordings=445,total=445,counts=counts,heartbeat=time.time()))


def moves(root,build):
    from .transaction import Move, FileIdentity
    prepared=json.loads((build/'PREPARED.json').read_text())
    db=sqlite3.connect(build/'inventory.sqlite')
    def original(rel,dest):
        r=db.execute('SELECT dev,ino,size,mtime_ns FROM files WHERE path=?',(rel,)).fetchone()
        if r is None: raise ValueError('not frozen: '+rel)
        return Move(root/rel,dest,FileIdentity(*r))
    def candidate(rel):
        p=build/'candidate'/rel
        return Move(p,root/rel,FileIdentity.capture(p),sha(p))
    for rel in prepared['recordings']:
        p=json.loads((build/'plans'/('/'.join(Path(rel).parts[1:])+'.json')).read_text())
        for row in p['observations']:
            if row['action']=='keep': continue
            dest=root/row['new_path'] if row['action']=='rename' else build/'archive'/row['old_path']
            yield original(row['old_path'],dest)
        yield original(rel+'/meta.json',build/'archive'/rel/'meta.json')
        yield candidate(rel+'/meta.json');yield candidate(rel+'/bbox.json')
        meta=json.loads((root/rel/'meta.json').read_text())
        flat='config/time_alignment/'+meta['session']+'.csv'
        date=Path(rel).parts[1]; dated=root/'config/time_alignment'/date/(meta['session']+'.csv')
        if (root/flat).read_bytes()!=dated.read_bytes(): raise ValueError('sync mismatch '+flat)
        yield original(flat,build/'archive'/flat)
    for rel in ('README.md','RGB_dataset_statistics.json','RGB_dataset_statistics.csv','anysole_manifest.jsonl','anysole_manifest.meta.json'):
        yield original(rel,build/'archive'/rel)
    yield candidate('README.md');yield candidate('RGB_dataset_statistics.json')


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','freeze','apply','resume','rollback','status','verify']);p.add_argument('--root',type=Path,required=True);p.add_argument('--build',type=Path,required=True);p.add_argument('--workspace',type=Path,default=Path(__file__).resolve().parents[2]);a=p.parse_args()
    root=a.root.resolve();build=a.build.resolve()
    if a.action=='prepare': prepare(root,build,a.workspace.resolve());return
    from .transaction import Transaction
    tx=Transaction(root,build)
    if a.action=='freeze':
        from .verification import build_expected
        if not (build/'expected.sqlite').exists(): build_expected(root,build)
        result=tx.freeze(moves(root,build))
    elif a.action in ('apply','resume'):
        from .verification import verify_dataset
        result=getattr(tx,a.action)(verify=lambda:verify_dataset(root,build))
    elif a.action=='verify':
        from .verification import verify_dataset
        result=verify_dataset(root,build)
    else: result=getattr(tx,a.action)()
    print(json.dumps(result,ensure_ascii=False,default=str))

if __name__=='__main__':main()
