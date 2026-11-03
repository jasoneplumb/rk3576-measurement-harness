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
import argparse
import hashlib
import io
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


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('dirs', nargs='*', help='results directories verified with '
                    'recompute_summary (default: results results_repeat only when no '
                    '--unverified/--extra is given; with them, name every directory explicitly)')
    ap.add_argument('--unverified', action='append', default=[], metavar='DIR',
                    help='directory packaged recursively WITHOUT recompute_summary '
                         '(layout it cannot check); recorded as such in the manifest')
    ap.add_argument('--extra', action='append', default=[], metavar='FILE',
                    help='additional file to package (repeatable)')
    ap.add_argument('--source-root', type=Path, default=ROOT,
                    help='directory the inputs are read from (default: repo root)')
    ap.add_argument('--out-dir', type=Path, default=None,
                    help='bundle output directory (default: <repo root>/evidence)')
    ap.add_argument('--no-default-extras', action='store_true',
                    help='skip the model manifest, tolerance file and conversion logs')
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    src = args.source_root.resolve()
    explicit = bool(args.unverified or args.extra)
    results_dirs = [Path(d) for d in (args.dirs or ([] if explicit
                                                    else ['results', 'results_repeat']))]
    if explicit:
        for d in results_dirs:
            if not (src / d).is_dir():
                raise SystemExit(f'FAIL: results directory not found: {d}')
    results_dirs = [d for d in results_dirs if (src / d).is_dir()]
    unverified = [Path(d) for d in args.unverified]
    extras = [Path(e) for e in args.extra]
    for p in [Path(d) for d in args.dirs] + unverified + extras:
        if p.is_absolute() or '..' in p.parts:
            raise SystemExit(f'FAIL: path must be relative to --source-root: {p}')
    for d in unverified:
        if not (src / d).is_dir():
            raise SystemExit(f'FAIL: --unverified directory not found: {d}')
    for e in extras:
        if not (src / e).is_file():
            raise SystemExit(f'FAIL: --extra file not found: {e}')
    if not results_dirs and not unverified:
        raise SystemExit('FAIL: no results directories found to package')

    # Gate: evidence must be internally consistent before it is packaged.
    if results_dirs:
        check = subprocess.run(
            [sys.executable, str(ROOT / 'scripts' / 'recompute_summary.py'),
             *[str(src / d) for d in results_dirs]], cwd=ROOT)
        if check.returncode != 0:
            raise SystemExit('FAIL: recompute_summary rejected the evidence; not packaging')

    files = []
    for d in results_dirs:
        files += sorted((src / d).glob('*'))
    for d in unverified:
        found = sorted((src / d).rglob('*'))
        links = [f for f in found if f.is_symlink()]
        if links:
            raise SystemExit(f'FAIL: symlink in --unverified tree: {links[0]}')
        files += [f for f in found if f.is_file()]
    for e in extras:
        if (src / e).is_symlink():
            raise SystemExit(f'FAIL: --extra is a symlink: {e}')
    files += [src / e for e in extras]
    if not args.no_default_extras:
        for extra in ['artifacts/model_manifest.json',
                      'artifacts/tolerance_justification.json']:
            if (src / extra).exists():
                files.append(src / extra)
        files += (sorted((src / 'conversion_logs').glob('*.log'))
                  if (src / 'conversion_logs').is_dir() else [])

    sums = {str(f.relative_to(src)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in files}
    commit, dirty = git_state()
    utc = datetime.now(timezone.utc)
    manifest = {'created_utc': utc.isoformat(), 'git_commit': commit,
                'git_dirty': dirty, 'files': sums}
    if unverified:
        manifest['not_recompute_verified'] = [str(d) for d in unverified]

    out_dir = args.out_dir or ROOT / 'evidence'
    out_dir.mkdir(exist_ok=True)
    stamp = utc.strftime('%Y%m%dT%H%M%SZ')
    name = f"evidence_{(commit or 'nogit')[:8]}_{stamp}"
    bundle = out_dir / f'{name}.tar.gz'

    with tarfile.open(bundle, 'w:gz') as tar:
        for f in files:
            tar.add(f, arcname=f'{name}/{f.relative_to(src)}')
        for arcname, text in [
                (f'{name}/SHA256SUMS',
                 ''.join(f'{v}  {k}\n' for k, v in sorted(sums.items()))),
                (f'{name}/bundle_manifest.json', json.dumps(manifest, indent=2) + '\n')]:
            data = text.encode()
            info = tarfile.TarInfo(arcname)
            info.size = len(data)
            info.mtime = int(utc.timestamp())
            tar.addfile(info, io.BytesIO(data))

    digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
    (out_dir / f'{name}.tar.gz.sha256').write_text(f'{digest}  {bundle.name}\n')
    print(json.dumps({'bundle': str(bundle.relative_to(ROOT) if bundle.is_relative_to(ROOT)
                                  else bundle), 'sha256': digest,
                      'file_count': len(sums), 'git_commit': commit,
                      'git_dirty': dirty}, indent=2))


if __name__ == '__main__':
    main()
