#!/usr/bin/env python3
"""Fast offline checks that do not require NumPy, ONNX, or the Rockchip board."""
import ast
from pathlib import Path
scripts=sorted(Path(__file__).parent.glob('*.py'))
for p in scripts:
    ast.parse(p.read_text(),filename=str(p))
print(f'PASS: {len(scripts)} Python scripts parse cleanly')
for f in ['Dockerfile','Dockerfile.rknn','requirements.txt','README.md']:
    assert Path(f).exists(), f
print('PASS: required support files exist')
