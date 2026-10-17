#!/usr/bin/env python3
"""Create a portable, checksummed raw-evidence bundle (stdlib only).

Collects results directories (raw JSONL + summaries), the model manifest,
tolerance justification, and conversion logs when present. Each results
directory is first verified with recompute_summary; a bundle is only produced
from internally consistent evidence. Output:

    evidence/evidence_<gitsha8>_<utc>.tar.gz    the bundle
    evidence/evidence_<gitsha8>_<utc>.tar.gz.sha256

Inside the bundle: every collected file, a SHA256SUMS manifest over them, and
bundle_manifest.json (creation time, git state, file list).
"""
import hashlib
import json
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def git_state():
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                capture_output=True, text=True, timeout=10)
        status = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT,
                                capture_output=True, text=True, timeout=10)
        if commit.returncode != 0:
            return None, None
        return commit.stdout.strip(), bool(status.stdout.strip())
    except Exception:
        return None, None


def main():
    results_dirs = [Path(d) for d in (sys.argv[1:] or ['results', 'results_repeat'])]
    results_dirs = [d for d in results_dirs if (ROOT / d).is_dir()]
    if not results_dirs:
        raise SystemExit('FAIL: no results directories found to package')

    # Gate: evidence must be internally consistent before it is packaged.
    check = subprocess.run(
        [sys.executable, str(ROOT / 'scripts' / 'recompute_summary.py'),
         *[str(ROOT / d) for d in results_dirs]], cwd=ROOT)
    if check.returncode != 0:
        raise SystemExit('FAIL: recompute_summary rejected the evidence; not packaging')

    files = []
    for d in results_dirs:
        files += sorted((ROOT / d).glob('*'))
    for extra in ['artifacts/model_manifest.json',
                  'artifacts/tolerance_justification.json']:
        if (ROOT / extra).exists():
            files.append(ROOT / extra)
    files += sorted((ROOT / 'conversion_logs').glob('*.log')) if (ROOT / 'conversion_logs').is_dir() else []

    sums = {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in files}
    commit, dirty = git_state()
    utc = datetime.now(timezone.utc)
    manifest = {'created_utc': utc.isoformat(), 'git_commit': commit,
                'git_dirty': dirty, 'files': sums}

    out_dir = ROOT / 'evidence'
    out_dir.mkdir(exist_ok=True)
    stamp = utc.strftime('%Y%m%dT%H%M%SZ')
    name = f"evidence_{(commit or 'nogit')[:8]}_{stamp}"
    bundle = out_dir / f'{name}.tar.gz'

    with tarfile.open(bundle, 'w:gz') as tar:
        for f in files:
            tar.add(f, arcname=f'{name}/{f.relative_to(ROOT)}')
        for arcname, text in [
                (f'{name}/SHA256SUMS',
                 ''.join(f'{v}  {k}\n' for k, v in sorted(sums.items()))),
                (f'{name}/bundle_manifest.json', json.dumps(manifest, indent=2) + '\n')]:
            import io
            data = text.encode()
            info = tarfile.TarInfo(arcname)
            info.size = len(data)
            info.mtime = int(utc.timestamp())
            tar.addfile(info, io.BytesIO(data))

    digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
    (out_dir / f'{name}.tar.gz.sha256').write_text(f'{digest}  {bundle.name}\n')
    print(json.dumps({'bundle': str(bundle.relative_to(ROOT)), 'sha256': digest,
                      'file_count': len(sums), 'git_commit': commit,
                      'git_dirty': dirty}, indent=2))


if __name__ == '__main__':
    main()
