"""v7.1: wall-clock time and memory of every policy on
every real trace, measured on an otherwise idle machine. One configuration (seed 0) per policy and trace, one job
per fresh process (so the peak working set belongs to that job alone), run strictly one after another after all
other v7.1 runs have finished. Output: results/raw_r1_timing/timing/<tag>__s0.json (with 'peak_mem_bytes')."""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, '..', 'results', 'raw_r1_timing')
NOWIN = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
PY = sys.executable.replace('pythonw.exe', 'python.exe')

CHILD = r'''
import json, os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['DDA_RAW'] = sys.argv[2]
import ctypes
from ctypes import wintypes
from runner import run_group, out_path


class PMC(ctypes.Structure):           # PROCESS_MEMORY_COUNTERS (no psutil: the scheduled task cannot see user site-packages)
    _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD), ('PeakWorkingSetSize', ctypes.c_size_t),
                ('WorkingSetSize', ctypes.c_size_t), ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                ('QuotaPagedPoolUsage', ctypes.c_size_t), ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                ('QuotaNonPagedPoolUsage', ctypes.c_size_t), ('PagefileUsage', ctypes.c_size_t),
                ('PeakPagefileUsage', ctypes.c_size_t)]


def peak_working_set():
    k32 = ctypes.WinDLL('kernel32', use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    pmc = PMC(); pmc.cb = ctypes.sizeof(PMC)
    assert k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return int(pmc.PeakWorkingSetSize)


job = json.loads(open(sys.argv[1]).read())
assert run_group([job]) == 1, 'run_group failed (see results/errors.log)'
p = out_path(job); r = json.load(open(p))
r['peak_mem_bytes'] = peak_working_set()
json.dump(r, open(p, 'w'))
'''


def jobs():
    from experiments import R, job, real_data, POL_MAIN
    J = []
    for name in ['unsw', 'cic17', 'ton', 'cic18']:
        for p in POL_MAIN:
            J.append(job('timing', '%s_%s' % (name, p), real_data(name), 0, p, R()))
        for p in ['iforestasd', 'hst']:
            J.append(job('timing', '%s_%s' % (name, p), real_data(name), 0, p, R(), dict(with_reputation=True)))
        J.append(job('timing', '%s_ae-gated' % name, real_data(name), 0, 'gated', R(detector='ae', ae_epochs=30)))
    return J


if __name__ == '__main__':
    os.makedirs(os.path.join(RAW, 'timing'), exist_ok=True)
    tmp = os.path.join(RAW, 'job.json')
    failed = 0
    for j in jobs():
        out = os.path.join(RAW, 'timing', '%s__s0.json' % j['tag'])
        if os.path.exists(out):
            continue
        open(tmp, 'w').write(json.dumps(j))
        t0 = time.time()
        rc = subprocess.call([PY, '-c', CHILD, tmp, RAW], cwd=HERE, creationflags=NOWIN, stdout=sys.stdout,
                             stderr=sys.stdout)
        print('%-24s rc=%d %.0fs' % (j['tag'], rc, time.time() - t0), flush=True)
        failed += rc != 0
    sys.exit(1 if failed else 0)
