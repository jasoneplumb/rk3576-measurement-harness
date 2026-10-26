"""KWS Stage 6 residency counters (issue #3): the sysfs/procfs parsers on text
captured from the board, a snapshot of a fake tree, and the interval delta."""
import copy
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))

from residency import (delta, parse_interrupts, parse_proc_stat, parse_task_stat, parse_time_in_state,
                       parse_trans_stat, snapshot)

# Captured from the ROCK 4D (kernel 6.1.84-13-rk2410-nocsf), 2026-10-25.
NPU_TRANS_STAT = """\
     From  :   To
           : 300000000 400000000 500000000 600000000 700000000 800000000 900000000 950000000   time(ms)
  300000000:         0         0         0         0         0         0         0         0         0
  900000000:         0         0         0         0         0         0         0         0         0
* 950000000:         0         0         0         0         0         0         0         0    632468
Total transition : 0
"""
# Frequencies of 10 digits run the header columns together, and the current
# row's '*' touches the number.
DMC_TRANS_STAT = """\
     From  :   To
           : 534000000132000000019680000002736000000   time(ms)
  534000000:         0         0         0         5       628
*1320000000:         5         0         0        11    623028
 1968000000:         0         0         0         0         0
 2736000000:         0        11         0         0      1200
Total transition : 32
"""
INTERRUPTS = """\
           CPU0       CPU1       CPU2       CPU3       CPU4       CPU5       CPU6       CPU7
 11:       3997       3160       3339       3646       4498       3728       4650       3866     GICv2  30 Level     arch_timer
 43:          0          0          0          0          0          0          0          0     GICv2 279 Level     27702000.iommu, 27700000.npu
IPI0:        10         20         30         40         50         60         70         80       Rescheduling interrupts
Err:          0
"""
PROC_STAT = """\
cpu  100 0 50 1000 5 1 2 0 0 0
cpu0 10 0 5 100 1 0 0 0 0 0
cpu4 20 0 10 200 1 1 1 0 0 0
intr 123456 0 0 5
ctxt 98765
btime 1761400000
processes 4321
procs_running 1
"""


def write(root, rel, text):
    p = Path(root, rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def fake_tree(root, usage=100, time_us=5_000_000, npu_active=6, tis_408=59341, irq_timer=3997, ctxt=98765,
              vol=10):
    for cpu in ('cpu0', 'cpu4'):
        base = f'sys/devices/system/cpu/{cpu}/cpuidle'
        for i, (name, lat, res) in enumerate((('WFI', 1, 1), ('cpu-sleep', 370, 900))):
            s = f'{base}/state{i}'
            write(root, f'{s}/name', name + '\n')
            write(root, f'{s}/latency', f'{lat}\n')
            write(root, f'{s}/residency', f'{res}\n')
            write(root, f'{s}/usage', f'{usage * (i + 1)}\n')
            write(root, f'{s}/time', f'{time_us * (i + 1)}\n')
            for f in ('above', 'below', 'rejected', 'disable'):
                write(root, f'{s}/{f}', '0\n')
    pol = 'sys/devices/system/cpu/cpufreq/policy4'
    write(root, f'{pol}/related_cpus', '4 5 6 7\n')
    write(root, f'{pol}/scaling_governor', 'ondemand\n')
    write(root, f'{pol}/scaling_cur_freq', '408000\n')
    write(root, f'{pol}/stats/time_in_state', f'408000 {tis_408}\n2208000 3191\n')
    write(root, f'{pol}/stats/total_trans', '7\n')
    dev = 'sys/class/devfreq/27700000.npu'
    write(root, f'{dev}/governor', 'rknpu_ondemand\n')
    write(root, f'{dev}/cur_freq', '950000000\n')
    write(root, f'{dev}/trans_stat', NPU_TRANS_STAT)
    npu = 'sys/devices/platform/27700000.npu/power'
    write(root, f'{npu}/runtime_status', 'suspended\n')
    write(root, f'{npu}/runtime_active_time', f'{npu_active}\n')
    write(root, f'{npu}/runtime_suspended_time', '164827\n')
    write(root, 'proc/interrupts', INTERRUPTS.replace(' 3997 ', f' {irq_timer} '))
    write(root, 'proc/stat', PROC_STAT.replace('ctxt 98765', f'ctxt {ctxt}'))
    task = 'proc/77/task/77'
    write(root, f'{task}/status', f'Name:\tpython3\nvoluntary_ctxt_switches:\t{vol}\nnonvoluntary_ctxt_switches:\t2\n')
    write(root, f'{task}/stat', '77 (py thon) S ' + ' '.join(['0'] * 10) + ' 150 30 0 0\n')


class Parsers(unittest.TestCase):
    def test_trans_stat(self):
        r = parse_trans_stat(NPU_TRANS_STAT)
        self.assertEqual(r['time_ms'], {'300000000': 0, '900000000': 0, '950000000': 632468})
        self.assertEqual(r['total_trans'], 0)

    def test_trans_stat_with_run_together_header(self):
        r = parse_trans_stat(DMC_TRANS_STAT)
        self.assertEqual(r['time_ms'], {'534000000': 628, '1320000000': 623028, '1968000000': 0, '2736000000': 1200})
        self.assertEqual(r['total_trans'], 32)
        self.assertEqual(parse_trans_stat(None), {'time_ms': {}, 'total_trans': None})

    def test_time_in_state(self):
        self.assertEqual(parse_time_in_state('408000 59341\n600000 0\n2208000 3191\n'),
                         {'408000': 59341, '600000': 0, '2208000': 3191})

    def test_interrupts(self):
        r = parse_interrupts(INTERRUPTS)
        self.assertEqual(r['11']['per_cpu'], [3997, 3160, 3339, 3646, 4498, 3728, 4650, 3866])
        self.assertEqual(r['11']['desc'], 'GICv2 30 Level arch_timer')
        self.assertEqual(r['43']['desc'], 'GICv2 279 Level 27702000.iommu, 27700000.npu')
        self.assertEqual(r['IPI0']['desc'], 'Rescheduling interrupts')
        self.assertEqual(r['Err']['per_cpu'], [0])

    def test_proc_stat_and_task_stat(self):
        r = parse_proc_stat(PROC_STAT)
        self.assertEqual((r['ctxt'], r['intr'], r['processes']), (98765, 123456, 4321))
        self.assertEqual(r['cpu']['cpu4'], [20, 0, 10, 200, 1, 1, 1, 0])
        # the comm field may hold spaces and parentheses
        self.assertEqual(parse_task_stat('9 (a (b) c) S ' + ' '.join(['0'] * 10) + ' 7 3 0'),
                         {'utime': 7, 'stime': 3})
        self.assertIsNone(parse_task_stat(None))


class Snapshot(unittest.TestCase):
    def test_reads_every_family_from_a_tree(self):
        with tempfile.TemporaryDirectory() as root:
            fake_tree(root)
            s = snapshot(root, pids=[77])
        self.assertEqual([x['name'] for x in s['cpuidle']['cpu4']], ['WFI', 'cpu-sleep'])
        self.assertEqual(s['cpuidle']['cpu4'][1]['time_us'], 10_000_000)
        self.assertEqual(s['cpufreq']['policy4']['time_in_state'], {'408000': 59341, '2208000': 3191})
        self.assertEqual(s['devfreq']['27700000.npu']['time_ms']['950000000'], 632468)
        self.assertEqual(s['runtime_pm']['27700000.npu'],
                         {'status': 'suspended', 'active_ms': 6, 'suspended_ms': 164827})
        self.assertEqual(s['process']['77']['threads']['77']['utime'], 150)
        self.assertEqual(s['stat']['ctxt'], 98765)

    def test_unreadable_attributes_are_none_not_errors(self):
        with tempfile.TemporaryDirectory() as root:
            fake_tree(root)
            Path(root, 'sys/devices/system/cpu/cpu4/cpuidle/state1/above').unlink()
            s = snapshot(root, pids=[999])
        self.assertIsNone(s['cpuidle']['cpu4'][1]['above'])
        self.assertIsNone(s['process']['999'])


class Delta(unittest.TestCase):
    def pair(self):
        with tempfile.TemporaryDirectory() as root:
            fake_tree(root)
            a = snapshot(root, pids=[77])
            fake_tree(root, usage=150, time_us=6_000_000, npu_active=1006, tis_408=59441, irq_timer=4997,
                      ctxt=99765, vol=60)
            b = snapshot(root, pids=[77])
        a['monotonic_ns'], b['monotonic_ns'] = 0, 10_000_000_000          # a 10 s interval
        return a, b

    def test_rates_and_shares(self):
        d = delta(*self.pair())
        self.assertEqual(d['elapsed_s'], 10.0)
        wfi, sleep = d['cpuidle']['cpu4']['states']
        self.assertEqual((wfi['entries'], wfi['entries_per_s'], wfi['time_s']), (50, 5.0, 1.0))
        self.assertEqual((sleep['entries'], sleep['time_s'], sleep['share']), (100, 2.0, 0.2))
        self.assertAlmostEqual(d['cpuidle']['cpu4']['idle_share'], 0.3)
        self.assertAlmostEqual(d['cpuidle']['cpu4']['busy_share'], 0.7)
        self.assertEqual(d['cpufreq']['policy4']['khz']['408000'], {'delta': 100, 'share': 1.0})
        self.assertEqual(d['runtime_pm']['27700000.npu']['active_ms'], 1000)
        self.assertEqual(d['runtime_pm']['27700000.npu']['active_share'], 1.0)
        self.assertEqual(d['interrupts']['11']['count'], 1000)
        self.assertEqual(d['interrupts']['11']['per_cpu'][0], 1000)
        self.assertNotIn('43', d['interrupts'])            # lines that did not fire are left out
        self.assertEqual(d['stat']['ctxt'], {'delta': 1000, 'per_s': 100.0})
        self.assertEqual(d['process']['77']['main_thread']['voluntary_ctxt_switches'], {'delta': 50, 'per_s': 5.0})

    def test_threads_that_exit_are_left_out(self):
        a, b = self.pair()
        a['process']['77']['threads']['78'] = copy.deepcopy(a['process']['77']['threads']['77'])
        b['process']['77']['threads']['79'] = copy.deepcopy(b['process']['77']['threads']['77'])
        p = delta(a, b)['process']['77']
        self.assertEqual((p['threads_common'], p['threads_a'], p['threads_b']), (1, 2, 2))
        self.assertEqual(p['common_threads']['voluntary_ctxt_switches']['delta'], 50)

    def test_refuses_a_reversed_interval(self):
        a, b = self.pair()
        with self.assertRaises(ValueError):
            delta(b, a)


if __name__ == '__main__':
    unittest.main()
