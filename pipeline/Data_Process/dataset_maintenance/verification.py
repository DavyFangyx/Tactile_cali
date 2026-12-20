"""One final tree/identity and annotation verification against the frozen plan."""
import json
import os
import sqlite3
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from .cleanup import dump, sha


def build_expected(root,build):
    final=build/'expected.sqlite'
    target=build/'expected.sqlite.preparing'
    if target.exists() or final.exists(): raise ValueError('expected plan or incomplete preparation already exists')
    source=sqlite3.connect(build/'inventory.sqlite'); db=sqlite3.connect(target)
    source.backup(db); source.close()
    from .cleanup import moves
    hashes={}
    for op in moves(root,build):
        src=Path(op.source);dst=Path(op.destination)
        if src.is_relative_to(root):
            db.execute('DELETE FROM files WHERE path=?',(str(src.relative_to(root)),))
        if dst.is_relative_to(root):
            ident=op.identity
            db.execute('INSERT INTO files VALUES(?,?,?,?,?)',(str(dst.relative_to(root)),ident.size,ident.mtime_ns,ident.dev,ident.ino))
            if op.sha256: hashes[str(dst.relative_to(root))]=op.sha256
    db.commit();db.close();dump(build/'candidate_hashes.json',hashes)
    os.replace(target,final)


def verify_dataset(root,build):
    # Each directory once; final identity equality proves same-inode rename preservation,
    # not a full media rehash or protection against uncooperative in-place writers.
    expected=sqlite3.connect(build/'expected.sqlite')
    found=set();errors=[]
    def scan(rel):
        rows=[];dirs=[]
        with os.scandir(root/rel) as it:
            for e in it:
                name=str(Path(rel)/e.name)
                if name=='.dataset-maintenance.json':continue
                if e.is_symlink():raise ValueError('symlink '+name)
                if e.is_dir(follow_symlinks=False):dirs.append(name)
                else:
                    s=e.stat(follow_symlinks=False);rows.append((name,s.st_size,s.st_mtime_ns,s.st_dev,s.st_ino))
        return rows,dirs
    pending=[''];count=0
    with ThreadPoolExecutor(max_workers=8) as pool:
        while pending:
            batch,pending=pending[:64],pending[64:]
            for rows,dirs in pool.map(scan,batch):
                pending.extend(dirs)
                for row in rows:
                    found.add(row[0]);count+=1
                    exp=expected.execute('SELECT size,mtime_ns,dev,ino FROM files WHERE path=?',(row[0],)).fetchone()
                    if exp!=row[1:]:errors.append({'path':row[0],'expected':exp,'actual':row[1:]})
            dump(build/'verification_progress.json',{'files':count,'errors':len(errors)})
    missing=[r[0] for r in expected.execute('SELECT path FROM files') if r[0] not in found]
    if missing or errors:
        dump(build/'verification_errors.json',{'missing':missing,'errors':errors});raise ValueError('final tree identity mismatch')
    for rel,digest in json.loads((build/'candidate_hashes.json').read_text()).items():
        if sha(root/rel)!=digest:raise ValueError('candidate hash mismatch '+rel)
    from .reader import RecordingReader
    prepared=json.loads((build/'PREPARED.json').read_text())
    bbox_count=0;rgb_count=0;source_count=0
    for rel in prepared['recordings']:
        old=json.loads((build/'archive'/rel/'meta.json').read_text())
        new=json.loads((root/rel/'meta.json').read_text())
        if 'frames' in new or new['schema']!='tactile_recording_assets/v1':raise ValueError('schema '+rel)
        bbox=json.loads((root/rel/'bbox.json').read_text())['bbox_xyxy_normalized']
        bbox_count+=len(bbox)
        original_boxes={str(f['camera'])+'/'+Path(f['image_path']).name:f['bbox_xyxy_normalized'] for f in old['frames'] if f.get('bbox_xyxy_normalized') is not None}
        if bbox!=original_boxes: raise ValueError('bbox value/source mismatch '+rel)
        plan=json.loads((build/'plans'/('/'.join(Path(rel).parts[1:])+'.json')).read_text())
        sources={r['source_key'] for r in plan['observations']}
        kept={r['source_key'] for r in plan['observations'] if r['action']!='archive'}
        if sources!=kept:raise ValueError('source loss '+rel)
        source_count+=len(sources);rgb_count+=sum(r['action']!='archive' for r in plan['observations'])
        # Reader validates self-contained resources and annotations without raw access.
        reader=RecordingReader(root,rel,allow_maintenance=True)
        if set(reader.labels)!=set(bbox):raise ValueError('baseline annotation join mismatch '+rel)
        for key,box in bbox.items():
            cam,name=key.split('/')
            row=reader.frame(int(cam),name)
            if row.human_mask_path is None or row.bvh23 is None or row.bbox_xyxy_normalized!=box:raise ValueError('missing/mismatched annotation '+key)
    if (source_count,rgb_count,bbox_count)!=(729059,729059,75819):raise ValueError('final counts')
    result={'status':'success','files':count,'rgb_sources':source_count,'rgb_files':rgb_count,'bbox':bbox_count,'human_masks':75819,'bvh23_labels':75819,'boundary_sources_preserved':prepared['counts']['boundary'],'extra_rgb_archived':prepared['counts']['removed'],'recording_metadata':len(prepared['recordings']),'statistics':{k:v for k,v in prepared['statistics'].items() if k!='by_recording'},'baseline_identity_preservation':'dev/ino/size/mtime_ns; same-filesystem moves; candidate metadata SHA256','limitations':'No full media rehash; no new geometry/quality review; F14 unchanged'}
    dump(build/'FINAL_VERIFICATION.json',result)
    return result
