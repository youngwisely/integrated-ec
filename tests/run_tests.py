"""Run every test_* function in tests/ without pytest."""
import glob
import importlib.util
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if os.environ.get('IEC_TEST_INSTALLED') != '1':                 # testing an installed copy: leave it first on the path
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'src'))  # works without installing, too


def main():
    t0, fails, n = time.time(), 0, 0
    for path in sorted(glob.glob(os.path.join(HERE, 'test_*.py'))):
        name = os.path.basename(path)[:-3]
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for f in sorted(k for k in dir(mod) if k.startswith('test_')):
            n += 1
            try:
                getattr(mod, f)()
                print('ok   ', name, f)
            except Exception:
                fails += 1
                print('FAIL ', name, f)
                traceback.print_exc()
    print('%d tests, %d failed, %.1f s' % (n, fails, time.time() - t0))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
