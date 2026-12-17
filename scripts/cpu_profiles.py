"""Linux CPU replicas of profiles A/B/C. Run with python3 scripts/cpu_profiles.py."""
import csv
import hashlib
import json
import os
import platform
import random
import statistics as st
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / 'build/rag_ingest'
OUT = ROOT / 'results/cpu'
PROFILES = {'A': (1,1,1), 'B': (4,1,1), 'C2': (4,2,2), 'C': (4,4,4), 'C8': (4,8,8)}
REPEATS = 5

def measure(folder, label, trial):
    p, k, r = PROFILES[label]
    idx = folder/'abc.bin'
    args = [EXE,'--mode','pipeline','--backend','cpu','--total-files',1000,
            '--clusters',8,'--bootstrap-rows',5000,'--seed',42,'--kmeans-iters',10,
            '--cpu-threads',p,'--router-threads',r,'--kmeans-threads',k,'--output',idx]
    with (folder/'stdout').open('w') as out:
        pid = os.fork()
        if pid == 0:
            os.dup2(out.fileno(),1)
            os.execv(EXE,[str(a) for a in args])
        _,status,usage = os.wait4(pid,0)
        if status:
            raise RuntimeError((label,status))
    row = json.loads((folder/'stdout').read_text())
    assert row['vectors']==row['bootstrap_rows']==5000 and row['batches']==40
    with idx.open('rb') as f:
        assert f.read(8)==b'RAGIDX2\0'
        f.seek(48)
        digest = hashlib.sha256(f.read(5000*1024*4)).hexdigest()
    row.update(profile=label,trial=trial,kmeans_workers=k,peak_mib=usage.ru_maxrss/1024,
               vector_sha256=digest)
    if label=='C' and trial==1:
        with (OUT/'retrieval.csv').open('w') as out:
            subprocess.run([EXE,'--mode','retrieval-benchmark','--index',idx,'--threads','4',
                            '--queries','200','--top-k','10'],stdout=out,check=True)
    idx.unlink()
    return row

def save(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[]
    rng=random.Random(42)
    with tempfile.TemporaryDirectory() as tmp:
        for trial in range(REPEATS+1):
            labels=list(PROFILES)
            if trial:
                rng.shuffle(labels)
            for label in labels:
                rows.append(measure(Path(tmp),label,trial))
                assert rows[-1]['vector_sha256']==rows[0]['vector_sha256']
                print(trial,label,round(rows[-1]['wall_seconds'],3),flush=True)
    save('runs.csv',rows)
    summary=[]
    for name,(p,k,r) in PROFILES.items():
        data=[x for x in rows if x['profile']==name and x['trial']]
        times=[x['wall_seconds'] for x in data]
        rec=dict(profile=name,P=p,KMeans=k,routers=r,first_s=rows[list(PROFILES).index(name)]['wall_seconds'],
                 min_s=min(times),median_s=st.median(times),max_s=max(times),
                 max_rss_mib=max(x['peak_mib'] for x in data))
        for key in ['ingestion_seconds','kmeans_seconds','routing_seconds','save_seconds','chunks_per_sec']:
            rec[key]=st.median(x[key] for x in data)
        summary.append(rec)
    save('summary.csv',summary)
    env={'system':platform.platform(),'cpu':next((l.split(':')[-1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'unknown'),
         'available_cpus':len(os.sched_getaffinity(0)),'compiler':subprocess.getoutput('g++ --version').splitlines()[0]}
    (OUT/'environment.json').write_text(json.dumps(env,indent=2)+'\n')

if __name__=='__main__':
    main()
