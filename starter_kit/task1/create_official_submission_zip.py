#!/usr/bin/env python3
"""Create submission zip for official test predictions"""
import zipfile
from pathlib import Path

submission_dir = Path('submission_official')
zip_path = Path('submission_official.zip')

if zip_path.exists():
    zip_path.unlink()

with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for f in (submission_dir / 'subtask_1').glob('pred_*.jsonl'):
        zf.write(f, f'subtask_1/{f.name}')
        print(f'  Added: subtask_1/{f.name}')

print(f'\n✅ Created {zip_path}')
print(f'Files: {[f.name for f in (submission_dir / "subtask_1").glob("pred_*.jsonl")]}')
