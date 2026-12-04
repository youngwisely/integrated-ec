"""The README's code runs as written."""
import os
import re

README = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'README.md')


def test_readme_code_runs():
    """Every Python block of the README runs, in order and in one namespace, except the block that draws on the
    cortex (it needs surfplot and neuromaps, which the tests do not install). Where the README is not beside the
    tests (an installed copy tested from another folder), there is nothing to run."""
    if not os.path.exists(README):
        return
    with open(README, encoding='utf-8') as f:
        blocks = re.findall(r'```python\n(.*?)```', f.read(), flags=re.S)
    blocks = [b for b in blocks if 'surfplot' not in b]
    assert len(blocks) >= 2, 'the README lost its code blocks'
    ns = {}
    for b in blocks:
        exec(compile(b, 'README.md', 'exec'), ns)
    assert len(ns['levels']) == 360 and ns['g']['iec'].shape == (360, 360)
