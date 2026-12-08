"""workers > 1 from a script with no if __name__ == "__main__": guard.

Under spawn (macOS and Windows; forced here so every platform runs it) a new process re-imports the calling script.
integrated-ec 1.0.0 let the workers re-run such a script's body, and under Python 3.9 the parent then waited for
ever. The workers now start without the script: it runs once, returns, and gives the result of workers=1."""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = """import multiprocessing
multiprocessing.set_start_method('spawn', force=True)
import numpy as np
import iec
print('TOP-LEVEL')
R = np.random.default_rng(0).standard_normal((200, 6))
a = iec.fask_frequencies(R, n_sub=4, workers=2, backend='python')
b = iec.fask_frequencies(R, n_sub=4, workers=1, backend='python')
print('identical', bool(np.array_equal(a['orient'], b['orient']) and np.array_equal(a['adj'], b['adj'])))
"""


def test_workers_run_from_a_script_without_a_guard():
    env = dict(os.environ)
    if env.get('IEC_TEST_INSTALLED') != '1':
        src = os.path.join(os.path.dirname(HERE), 'src')
        env['PYTHONPATH'] = src + os.pathsep + env.get('PYTHONPATH', '')
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'no_guard.py')
        with open(path, 'w') as f:
            f.write(SCRIPT)
        try:
            p = subprocess.run([sys.executable, path], cwd=tmp, env=env, capture_output=True, text=True, timeout=180)
        except subprocess.TimeoutExpired:
            raise AssertionError('workers=2 from a script without a guard did not return within 180 s')
    assert p.returncode == 0, p.stderr[-2000:]
    assert p.stdout.count('TOP-LEVEL') == 1, p.stdout
    assert 'identical True' in p.stdout, p.stdout
