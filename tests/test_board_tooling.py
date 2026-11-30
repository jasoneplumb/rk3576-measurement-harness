"""Issue #118 bench-host board access (scripts/board.sh) run for real under `sh`.

No board is contacted. Stub `ssh`, `scp`, `ping` and `pgrep` sit first on PATH:
the stub ssh runs the remote command locally in a temp directory standing in
for the board's login directory, which holds a real git checkout, so `sync` is
exercised end to end (bundle, copy, fetch, detached checkout, verification).
"""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOARD_SH = ROOT / 'scripts' / 'board.sh'

FAKE_SSH = """#!/bin/sh
# ssh [-o opt]... host cmd...: log the call, then run cmd in the fake board home
while [ "$1" = -o ]; do shift 2; done
host=$1; shift
printf '%s\\t%s\\n' "$host" "$*" >> "$FAKE_LOG/ssh"
n=$(( $(cat "$FAKE_LOG/ssh_count" 2>/dev/null || echo 0) + 1 )); echo $n > "$FAKE_LOG/ssh_count"
[ "$n" -le "${FAKE_SSH_FAIL_FIRST:-0}" ] && exit 255
cd "$FAKE_HOME" && exec sh -c "$*"
"""
FAKE_SCP = """#!/bin/sh
# scp -q [-o opt]... src host:dst: copy src to the literal dst path
[ "$1" = -q ] && shift
while [ "$1" = -o ]; do shift 2; done
printf '%s %s\\n' "$1" "$2" >> "$FAKE_LOG/scp"
cp "$1" "${2#*:}"
"""
FAKE_PING = """#!/bin/sh
echo "$*" >> "$FAKE_LOG/ping"
exit "${FAKE_PING_RC:-0}"
"""
FAKE_PGREP = """#!/bin/sh
# pgrep -af -- <pattern>: a kernel thread the cg_ pattern always matches, plus FAKE_FOREIGN
printf '%s\\n' "$3" > "$FAKE_LOG/pgrep_pattern"
echo "63 [blkcg_punt_bio]"
[ -n "${FAKE_FOREIGN:-}" ] && echo "4242 $FAKE_FOREIGN"
exit 0
"""


def git(cwd, *args):
    return subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@example.invalid', *args],
                          cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@unittest.skipUnless(shutil.which('git'), 'git not installed')
class BoardToolingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.bin, self.log, self.home = self.tmp / 'bin', self.tmp / 'log', self.tmp / 'home'
        for d in (self.bin, self.log, self.home):
            d.mkdir()
        for name, body in (('ssh', FAKE_SSH), ('scp', FAKE_SCP), ('ping', FAKE_PING), ('pgrep', FAKE_PGREP)):
            p = self.bin / name
            p.write_text(body)
            p.chmod(0o755)
        # the host-side source repository, one commit
        self.src = self.tmp / 'src'
        self.src.mkdir()
        git(self.src, 'init', '-q')
        (self.src / 'f.txt').write_text('one\n')
        git(self.src, 'add', 'f.txt')
        git(self.src, 'commit', '-q', '-m', 'one')
        self.sha1 = git(self.src, 'rev-parse', 'HEAD')
        # the board's checkout, cloned before the second commit exists
        self.board = self.home / 'rk3576-harness'
        git(self.tmp, 'clone', '-q', str(self.src), str(self.board))
        (self.src / 'f.txt').write_text('two\n')
        git(self.src, 'commit', '-q', '-am', 'two')
        self.sha2 = git(self.src, 'rev-parse', 'HEAD')

    def run_board(self, *args, **env):
        e = {k: v for k, v in os.environ.items() if not k.startswith(('BOARD', 'FAKE_'))}
        e.update(PATH=f'{self.bin}{os.pathsep}{os.environ["PATH"]}', FAKE_LOG=str(self.log),
                 FAKE_HOME=str(self.home), BOARD_WAIT_INTERVAL='0', **env)
        return subprocess.run(['sh', str(BOARD_SH), *args], cwd=self.src, env=e,
                              capture_output=True, text=True, timeout=60)

    def ssh_calls(self):
        p = self.log / 'ssh'
        return p.read_text().splitlines() if p.exists() else []

    def test_address_comes_from_the_config_and_the_environment_overrides_it(self):
        r = self.run_board('run', 'true')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(self.ssh_calls()[-1].startswith('radxa@192.168.1.210\t'))
        conf = self.tmp / 'board.env'
        conf.write_text('BOARD=me@10.0.0.9\nBOARD_DIR=rk3576-harness\nBOARD_BUSY_PATTERN=x\n')
        self.assertEqual(self.run_board('run', 'true', BOARD_CONFIG=str(conf)).returncode, 0)
        self.assertTrue(self.ssh_calls()[-1].startswith('me@10.0.0.9\t'))
        self.assertEqual(self.run_board('run', 'true', BOARD='env@10.0.0.7').returncode, 0)
        self.assertTrue(self.ssh_calls()[-1].startswith('env@10.0.0.7\t'))

    def test_up_needs_both_ping_and_ssh(self):
        self.assertEqual(self.run_board('up').returncode, 0)
        self.assertIn('192.168.1.210', (self.log / 'ping').read_text())
        r = self.run_board('up', FAKE_PING_RC='1')
        self.assertEqual(r.returncode, 1)
        self.assertEqual(len(self.ssh_calls()), 1, 'no ssh once ping fails')
        (self.log / 'ssh_count').unlink()
        self.assertEqual(self.run_board('up', FAKE_SSH_FAIL_FIRST='1').returncode, 1)

    def test_wait_returns_once_the_board_answers_and_times_out_otherwise(self):
        r = self.run_board('wait', '30', FAKE_SSH_FAIL_FIRST='2')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('up after', r.stdout)
        self.assertEqual(len(self.ssh_calls()), 3)
        r = self.run_board('wait', '0', FAKE_PING_RC='1')
        self.assertEqual(r.returncode, 1)
        self.assertIn('not up after 0 s', r.stderr)
        self.assertEqual(self.run_board('wait', '5m').returncode, 2)

    def test_busy_reports_foreign_jobs_and_ignores_kernel_threads(self):
        r = self.run_board('busy')
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertEqual(r.stdout, '')
        r = self.run_board('busy', FAKE_FOREIGN='/usr/bin/cg-ground --serve')
        self.assertEqual(r.returncode, 0)
        self.assertIn('4242 /usr/bin/cg-ground --serve', r.stdout)
        self.assertNotIn('blkcg_punt_bio', r.stdout)

    def test_busy_pattern_travels_on_stdin_never_on_the_command_line(self):
        self.run_board('busy')
        self.assertIn('cg-ground', (self.log / 'pgrep_pattern').read_text())
        self.assertNotIn('cg-ground', '\n'.join(self.ssh_calls()))

    def test_busy_distinguishes_an_unreachable_board(self):
        r = self.run_board('busy', FAKE_SSH_FAIL_FIRST='1')
        self.assertEqual(r.returncode, 2)
        self.assertIn('failed', r.stderr)

    def test_sync_checks_out_and_verifies_the_commit_on_the_board(self):
        self.assertEqual(git(self.board, 'rev-parse', 'HEAD'), self.sha1)
        r = self.run_board('sync', 'HEAD')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(git(self.board, 'rev-parse', 'HEAD'), self.sha2)
        self.assertIn(self.sha2, r.stdout)
        self.assertFalse(Path(f'/tmp/rk3576-board-sync-{self.sha2}.bundle').exists(), 'board bundle removed')
        self.assertEqual(git(self.src, 'for-each-ref', 'refs/board-sync'), '', 'temporary host ref removed')
        self.assertEqual(self.run_board('sync', self.sha1).returncode, 0)
        self.assertEqual(git(self.board, 'rev-parse', 'HEAD'), self.sha1)

    def test_sync_refuses_a_dirty_board_tree(self):
        (self.board / 'f.txt').write_text('edited on the board\n')
        r = self.run_board('sync', 'HEAD')
        self.assertEqual(r.returncode, 1)
        self.assertIn('dirty', r.stderr)
        self.assertEqual(git(self.board, 'rev-parse', 'HEAD'), self.sha1)
        self.assertEqual((self.board / 'f.txt').read_text(), 'edited on the board\n')

    def test_sync_refuses_a_busy_board_unless_forced(self):
        r = self.run_board('sync', 'HEAD', FAKE_FOREIGN='python3 scripts/baseline_load.py')
        self.assertEqual(r.returncode, 1)
        self.assertIn('busy', r.stderr)
        self.assertFalse((self.log / 'scp').exists(), 'nothing copied to a busy board')
        r = self.run_board('sync', 'HEAD', FAKE_FOREIGN='python3 scripts/baseline_load.py', BOARD_FORCE='1')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(git(self.board, 'rev-parse', 'HEAD'), self.sha2)

    def test_sync_rejects_an_unknown_ref_without_contacting_the_board(self):
        r = self.run_board('sync', 'no-such-ref')
        self.assertEqual(r.returncode, 2)
        self.assertEqual(self.ssh_calls(), [])

    def test_run_executes_in_the_board_checkout_and_keeps_the_exit_status(self):
        r = self.run_board('run', 'pwd')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(Path(r.stdout.strip()).resolve(), self.board.resolve())
        self.assertEqual(self.run_board('run', 'exit', '7').returncode, 7)

    def test_usage_errors_exit_2(self):
        for args in (('nope',), ('sync',), ('run',), ('up', 'x'), ('wait', '1', '2')):
            r = self.run_board(*args)
            self.assertEqual(r.returncode, 2, args)
            self.assertFalse(r.stderr.rstrip().endswith(" 2"), r.stderr)


if __name__ == '__main__':
    unittest.main()
