"""Adaptive scheduler: reads a job file (one 'NAME XC BASIS SOLV [geom] [stab]' per line), runs sp.py jobs
single-threaded, at most NPROC at once, and only launches when enough RAM is free. Appends to logs/sched.log.
Usage: sched.py JOBFILE [nproc=8] [threads=1]"""
import sys, os, subprocess, time, json, psutil
from common import *
jobs = [l.split() for l in open(sys.argv[1]) if l.strip() and not l.startswith('#')]
nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 8; thr = sys.argv[3] if len(sys.argv) > 3 else '1'
def natm(j): return json.load(open(ROOT/'structures'/j[0]/'meta.json'))['natoms']
def done(j):
    geom = j[4] if len(j) > 4 else 'xtb'; tag = f"{j[1]}_{j[2]}_{j[3]}" + ('_stab' if len(j) > 5 else '')
    return (ROOT/'calc/sp'/geom/j[0]/f'{tag}.json').exists()
jobs = [j for j in jobs if not done(j)]
if '--keep-order' not in sys.argv: jobs.sort(key=natm)
log = open(ROOT/'logs/sched.log', 'a'); running = []; t0 = time.time()
def need_gb(j): n = natm(j); return 1.0 + 3.5*min(1.0, (n/25)**2)   # rough: max_memory=3 GB cap + overhead
while jobs or running:
    for p, j, ts in running[:]:
        if p.poll() is not None:
            running.remove((p, j, ts)); log.write(f"{time.strftime('%H:%M:%S')} done rc={p.returncode} {' '.join(j)} wall={time.time()-ts:.0f}s\n"); log.flush()
    while jobs and len(running) < nproc and psutil.virtual_memory().available/1e9 > need_gb(jobs[0]) + 2.0:
        j = jobs.pop(0); env = dict(os.environ, OMP_NUM_THREADS=thr, MKL_NUM_THREADS=thr)
        p = subprocess.Popen([sys.executable, str(ROOT/'scripts/sp.py')] + j, env=env, stdout=open(ROOT/'logs/sp_stdout.log','a'), stderr=subprocess.STDOUT, cwd=ROOT/'scripts')
        running.append((p, j, time.time())); log.write(f"{time.strftime('%H:%M:%S')} start {' '.join(j)} avail={psutil.virtual_memory().available/1e9:.1f}GB load={os.getloadavg()[0]:.1f}\n"); log.flush(); time.sleep(2)
    time.sleep(3)
log.write(f"ALL DONE {time.time()-t0:.0f}s\n")
