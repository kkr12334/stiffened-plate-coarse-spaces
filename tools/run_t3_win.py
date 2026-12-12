"""Windows launcher for code/t3_lod.py (release 1.4), added 26 Nov 2026.

t3_lod.py imports the Unix-only `resource` module and reads /proc/self/status for
peak memory.  This launcher leaves the seven hashed source files untouched (their
SHA-256 in each JSON stays that of release 1.4) and only:
  - sets OMP/OPENBLAS/MKL threads to 1 (as run2.sh),
  - provides an empty `resource` module,
  - replaces peak_mb() by the Windows PeakWorkingSetSize of the process (MB) and
    reset_peak() by a no-op (Windows cannot reset the peak counter).
Hence the peak_rss_* fields of runs made with this launcher are whole-process peaks
of the working set, not per-stage VmHWM values; they are not comparable to the
Linux records.  Usage: python run_t3_win.py <t3_lod.py arguments>
"""
import os, sys, types, ctypes
from ctypes import wintypes
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
CODE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
sys.path.insert(0, CODE)
os.chdir(CODE)
sys.modules['resource'] = types.ModuleType('resource')


class PMC(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]


_k32 = ctypes.WinDLL('kernel32', use_last_error=True)
_k32.GetCurrentProcess.restype = wintypes.HANDLE
_k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
_k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL


def peak_mb():
    c = PMC(); c.cb = ctypes.sizeof(PMC)
    if not _k32.K32GetProcessMemoryInfo(_k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        return None
    return round(c.PeakWorkingSetSize / 2**20, 1)


import t3_lod  # noqa: E402
t3_lod.peak_mb = peak_mb
t3_lod.reset_peak = lambda: None
# 30 Nov 2026 (plan runs3/PLAN_C3_C4_2026-11-30.txt): the width-H/2 strips of 'w32' moved up by H/4 = 2/128 at
# H = 1/16, so that each fills the upper half of its own coarse row: off-centre, not split across rows.
t3_lod.GEOM.setdefault('w32top', [(36/128, 40/128), (68/128, 72/128), (100/128, 104/128)])
if __name__ == '__main__':
    t3_lod.main()
