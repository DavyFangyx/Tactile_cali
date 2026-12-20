import os,glob,re,csv,json,datetime
import numpy as np
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

def sess_set(pat):
    return set(os.path.basename(os.path.dirname(p)) for p in glob.glob(pat))
can_aligned=sess_set('data/selfcollected/tactile_4dataset/2026*/*/*/pressure_48.npz')
can_native=sess_set('data/selfcollected/tactile_4dataset/native/*/*/*/left.npz')
smpl_c=sess_set('data/selfcollected/smpl_canonical/*/*/mocap_ori_c3d/*/motion_neutral_smpl.npz')
smpl_4=sess_set('data/selfcollected/smpl_4dataset/*/*/motion_neutral_smpl.npz')

# canonical sessions
rows=[]
for f in sorted(glob.glob('data/selfcollected/tactile_canonical_v31/*/*/*/left.npz')):
    p=f.split('/'); date,subj,code=p[1],p[2],p[3]
    m=re.match(r'S(\d+?)(\d{2})(\d)$',code); s,a,r=m.group(1),int(m.group(2)),int(m.group(3))
    z=np.load(f,allow_pickle=True); L=z['processed48']; wt=z['wall_time_day_s']
    zr=np.load(f.replace('left.npz','right.npz')); R=zr['processed48']; wtr=zr['wall_time_day_s']
    rows.append(dict(session=code,date=date,subject='S'+s,subject_num=int(s),action=a,rep=r,
        left_rows=int(L.shape[0]),right_rows=int(R.shape[0]),
        left_empty=int(L.size==0),right_empty=int(R.size==0),
        wall_time_all_nan=int(np.all(~np.isfinite(wt))),
        wall_time_span_s=('' if np.all(~np.isfinite(wt)) else round(float(np.nanmax(wt)-np.nanmin(wt)),3)),
        in_4dataset_aligned=int(code in can_aligned),in_4dataset_native=int(code in can_native),
        in_smpl_canonical=int(code in smpl_c),in_smpl_4dataset=int(code in smpl_4)))
with open('inventory/canonical_sessions.csv','w',newline='',encoding='utf-8-sig') as fh:
    w=csv.DictWriter(fh,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# moveport
mp=[]
for d in sorted(glob.glob('data/moveport/extracted/*'),key=lambda p:int(os.path.basename(p))):
    s=os.path.basename(d)
    for c in sorted(os.listdir(d)):
        cp=os.path.join(d,c)
        if not os.path.isdir(cp): continue
        mp.append(dict(subject=int(s),condition=c,trials=len(glob.glob(cp+'/*.avi')),
                       csv_files=len(glob.glob(cp+'/*.csv')),avi_files=len(glob.glob(cp+'/*.avi')),
                       bytes=sum(os.path.getsize(x) for x in glob.glob(cp+'/*'))))
with open('inventory/moveport_conditions.csv','w',newline='',encoding='utf-8-sig') as fh:
    w=csv.DictWriter(fh,fieldnames=list(mp[0]));w.writeheader();w.writerows(mp)

# underpressure
up=[]
for i in range(1,11):
    s=f'S{i}'
    ino=sorted(os.path.basename(p)[:-4] for p in glob.glob(f'data/underpressure/extracted/{s}-insoles/{s}/moticon.txt/*.txt'))
    moc=sorted(os.path.basename(p)[:-5] for p in glob.glob(f'data/underpressure/extracted/{s}-mocap-mvnx/{s}/xsens.mvnx/*.mvnx'))
    syn=sorted(os.path.basename(p)[:-4] for p in glob.glob(f'data/underpressure/extracted/{s}-insoles/{s}/sync.csv/*.csv'))
    up.append(dict(subject=s,insoles_sequences=len(ino),mocap_sequences=len(moc),sync_sequences=len(syn),
        paired_sequences=len(set(ino)&set(moc)),insoles_only=len(set(ino)-set(moc)),mocap_only=len(set(moc)-set(ino)),
        bytes=sum(os.path.getsize(x) for x in glob.glob(f'data/underpressure/extracted/{s}-*/*/*/*') if os.path.isfile(x))))
with open('inventory/underpressure_sequences.csv','w',newline='',encoding='utf-8-sig') as fh:
    w=csv.DictWriter(fh,fieldnames=list(up[0]));w.writeheader();w.writerows(up)

# sample validation
samples=[]
def add(path,kind,detail):
    st=os.stat(path)
    samples.append(dict(path=path,kind=kind,bytes=st.st_size,mtime=datetime.datetime.fromtimestamp(st.st_mtime).isoformat(timespec='seconds'),readable='yes',detail=detail))
add('data/selfcollected/tactile_canonical_v31/20260804/S5/S5011/left.npz','npz','keys=22; processed48=(411,48); ADC max 871')
add('data/selfcollected/tactile_canonical_v31/20260808/S12/S12093/left.npz','npz','processed48=(394,48); ADC max 2182')
add('data/selfcollected/tactile_canonical_v31/20260808/S9/S9011/left.npz','npz','processed48=(0,48) EMPTY left; right=(319,48)')
add('data/selfcollected/tactile_4dataset/20260804/S5/S5011/pressure_48.npz','npz','keys=10; left48=(512,48); 40Hz; unit=source_sensor_units')
add('data/selfcollected/tactile_4dataset/native/20260804/S5/S5021/left.npz','npz','keys=26; processed48=(537,48); equals canonical')
add('data/selfcollected/tactile_raw/20260804/S5/rec20260804_192218_方晟宇_S501_1/pressure_left.csv','csv','header frame_idx,t_us,1..48; rows=411; t_us median dt 0.031s')
add('data/selfcollected/tactile_raw/20260804/S5/rec20260804_192218_方晟宇_S501_1/meta.json','json','pressure frame_count matches CSV rows')
add('data/selfcollected/smpl_canonical/0804/0804smpl/mocap_ori_c3d/S5011/motion_neutral_smpl.npz','npz','keys=57; poses=(1620,72); joints/markers present')
add('data/selfcollected/smpl_4dataset/20260804/S5011/motion_neutral_smpl.npz','npz','keys=27; poses=(1620,72); bvh companion exists')
add('data/selfcollected/smpl_4dataset/20260804/S5011/motion_smpl24_blender_world_m.bvh','bvh','224 bvh total; not parsed')
add('data/moveport/extracted/2/still/mocap_1.csv','csv','78 channels x 6391 frames')
add('data/moveport/extracted/2/still/cop_1.csv','csv','10 channels x 3834 frames')
add('data/moveport/extracted/2/still/emg_1.csv','csv','16 channels x 127820 frames')
add('data/moveport/extracted/2/still/imu_1.csv','csv','54 channels x 6391 frames')
add('data/moveport/extracted/2/still/ips_1.csv','csv','682 channels x 3834 frames')
add('data/moveport/raw/25.zip','zip','unzip -t OK')
add('data/underpressure/extracted/S1-mocap-mvnx/S1/xsens.mvnx/HoppingLeftFootRightFoot.mvnx','mvnx','XML parse OK; root {xsens}mvnx; ~45MB sample')
add('data/underpressure/extracted/S1-insoles/S1/moticon.txt/JogRandom.txt','txt','Moticon export; 100Hz; 16+16 pressure + IMU per foot')
add('data/underpressure/extracted/S1-insoles/S1/sync.csv/JogRandom.csv','csv','obj,start,stop for mocap/left_insole/right_insole')
with open('inventory/sample_validation.csv','w',newline='',encoding='utf-8-sig') as fh:
    w=csv.DictWriter(fh,fieldnames=list(samples[0]));w.writeheader();w.writerows(samples)

# roots summary
roots=[
 ('README.md','doc','file','stale: 445/890 figures'),
 ('1.md','doc','file','research discussion'),
 ('config/','config','dir','6 dates calibration + layout + offset'),
 ('pipeline/','code','dir','tactile v3.1 + fixpipe + Data_Process'),
 ('experiments/subject_specificity_pilot/','experiment','dir','pilot outputs + 264 quarantined npz'),
 ('experiments/repro_underpressure/','experiment','dir','venv/scripts/results/logs; in progress'),
 ('experiments/repro_moveport/','experiment','dir','run.py/results/logs; in progress'),
 ('data/moveport/','dataset','dir','25 subjects/392 trials'),
 ('data/underpressure/','dataset','dir','10 subjects/218 paired seq'),
 ('data/step2motion/','dataset','dir','empty/blocked'),
 ('data/selfcollected/tactile_raw/','data','dir','313 sessions with CSV; April empty'),
 ('data/selfcollected/tactile_canonical_v31/','data','dir','313 sessions/626 npz'),
 ('data/selfcollected/tactile_4dataset/','data','dir','224 sessions/329 npz'),
 ('data/selfcollected/tactile_config/','config','dir','time basis/layout/calibration'),
 ('data/selfcollected/smpl_canonical/','data','dir','305 sessions/376646 frames'),
 ('data/selfcollected/smpl_4dataset/','data','dir','224 sessions/273733 frames'),
 ('z_notes/','notes','dir','empty'),
 ('third_party/MovePort/','third_party_code','dir','MATLAB toolbox'),
 ('third_party/UnderPressure/','third_party_code','dir','Python code+pretrained'),
]
out=[]
for p,cat,typ,note in roots:
    if os.path.isdir(p):
        b=sum(os.path.getsize(os.path.join(dp,f)) for dp,_,fs in os.walk(p) for f in fs)
        n=sum(len(fs) for _,_,fs in os.walk(p))
    elif os.path.exists(p):
        b=os.path.getsize(p); n=1
    else:
        b=0;n=0
    out.append(dict(path=p,category=cat,type=typ,bytes=b,files=n,note=note))
with open('inventory/dataset_roots.csv','w',newline='',encoding='utf-8-sig') as fh:
    w=csv.DictWriter(fh,fieldnames=list(out[0]));w.writeheader();w.writerows(out)

print('written',len(rows),len(mp),len(up),len(samples),len(out))
