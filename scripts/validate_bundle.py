#!/usr/bin/env python3
"""Fast offline checks that do not require NumPy, ONNX, or the Rockchip board."""
import ast
from pathlib import Path

root = Path(__file__).resolve().parent.parent
scripts = sorted((root / 'scripts').glob('*.py')) + sorted((root / 'tests').glob('*.py'))
assert scripts, 'no Python scripts found'
for p in scripts:
    ast.parse(p.read_text(), filename=str(p))
print(f'PASS: {len(scripts)} Python scripts parse cleanly')
for f in ['Dockerfile', 'Dockerfile.rknn', 'Dockerfile.kws', 'requirements.txt', 'requirements-kws.txt', 'README.md',
          'Makefile', 'CLAUDE.md', '.gitmodules', 'capture/ea_capture.c', 'capture/CMakeLists.txt',
          'capture/es8388_loopback.conf', 'configs/baseline-rock4d.json', 'configs/board.env', 'scripts/board.sh']:
    assert (root / f).exists(), f'missing {f}'
print('PASS: required support files exist')
