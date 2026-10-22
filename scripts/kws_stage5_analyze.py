#!/usr/bin/env python3
"""Stage 5 analysis: boundary-3 whole-device charge and derived energy.

Implements docs/preregistration-kws-stage5.md including Addendum 1, from the
operator reads + board marks in docs/kws_stage5/reads.json. Stdlib only.

Fixed rules (from the pre-registration):
- Directly measured per run: deltaAh from the meter's C register between the
  board-logged start/end marks; accumulator quantization 1 mAh.
- Derived energy: E[Wh] = deltaAh x Vmean, Vmean = mean of the run's spot-V
  reads; voltage uncertainty = half the run's spot-V range + 0.01 V.
- Read slop: +/-10 s per boundary read (2 reads per window), expressed as the
  relative term 20 s / window.
- Worst-case linear combination: rel_u = 1 mAh/deltamAh + 20 s/window +
  u_V/Vmean, applied to derived energy and average power.
- An increment smaller than the sum of its terms' absolute uncertainties is
  reported "not resolved", never as a measured difference.
"""
import argparse
import json

QUANT_MAH = 1.0
SLOP_S = 10.0
READS_PER_WINDOW = 2
V_DISPLAY_UNIT = 0.01
WINDOW_S = 0.040  # one Stage 4 inference window


def run_quantities(name, run):
    start, end = run['start'], run['end']
    delta_mah = round((end['display_ah'] - start['display_ah']) * 1000)
    if delta_mah <= 0:
        raise SystemExit(f'{name}: non-positive deltaAh; check leading-digit reconstruction')
    window_s = end['board_mark']['monotonic_s'] - start['board_mark']['monotonic_s']
    spots_v = [p['spot_v'] for p in (start, run.get('mid'), end) if p and 'spot_v' in p]
    spots_a = [p['spot_a'] for p in (start, run.get('mid'), end) if p and 'spot_a' in p]
    v_mean = sum(spots_v) / len(spots_v)
    u_v = (max(spots_v) - min(spots_v)) / 2 + V_DISPLAY_UNIT
    rel_q = QUANT_MAH / delta_mah
    rel_slop = READS_PER_WINDOW * SLOP_S / window_s
    rel_v = u_v / v_mean
    rel_u = rel_q + rel_slop + rel_v
    energy_wh = delta_mah / 1000 * v_mean
    p_avg_w = energy_wh * 3600 / window_s
    return {
        'run': name, 'condition': run['condition'],
        'delta_mah': delta_mah, 'window_s': round(window_s, 3),
        'avg_current_a': round(delta_mah / 1000 / (window_s / 3600), 4),
        'spots_v': spots_v, 'spots_a': spots_a,
        'v_mean': round(v_mean, 4), 'u_v': round(u_v, 4),
        'rel_u': {'quantization': round(rel_q, 5), 'read_slop': round(rel_slop, 5),
                  'voltage': round(rel_v, 5), 'total': round(rel_u, 5)},
        'derived_energy_wh': round(energy_wh, 4),
        'derived_energy_u_wh': round(energy_wh * rel_u, 4),
        'derived_avg_power_w': round(p_avg_w, 4),
        'derived_avg_power_u_w': round(p_avg_w * rel_u, 4),
        # full precision, for increments (never subtract rounded values)
        '_p_w': p_avg_w, '_u_w': p_avg_w * rel_u,
    }


def increment(a, b):
    diff = a['_p_w'] - b['_p_w']
    u = a['_u_w'] + b['_u_w']
    return {'diff_w': round(diff, 4), 'u_w': round(u, 4),
            'resolved': abs(diff) > u}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reads', default='docs/kws_stage5/reads.json')
    ap.add_argument('--out', help='write the full report JSON here')
    a = ap.parse_args()
    reads = json.load(open(a.reads))
    runs = {k: run_quantities(k, v) for k, v in reads['runs'].items()
            if 'start' in v and 'end' in v}
    report = {'instrument': reads['instrument'], 'runs': runs, 'derived': {}, 'predictions': {}}
    for r in runs.values():
        print(f"{r['run']}: deltaAh {r['delta_mah']} mAh over {r['window_s']} s "
              f"-> {r['derived_energy_wh']} +/- {r['derived_energy_u_wh']} Wh (derived), "
              f"avg {r['derived_avg_power_w']} +/- {r['derived_avg_power_u_w']} W (derived), "
              f"rel_u {r['rel_u']['total']:.4f}")
    if 'e2' in runs:
        e2 = runs['e2']
        report['derived']['listening_wh_per_h'] = {
            'value': e2['derived_avg_power_w'], 'u': e2['derived_avg_power_u_w'],
            'note': 'E2 average power scaled to one hour; DERIVED'}
        mj = e2['derived_avg_power_w'] * WINDOW_S * 1000
        report['derived']['energy_per_40ms_window_mj'] = {
            'value': round(mj, 3), 'u': round(mj * e2['rel_u']['total'], 3),
            'note': 'E2 average power x 0.040 s; DERIVED from average power, '
                    'NOT a per-inference measurement'}
        print(f"energy per hour of listening: {e2['derived_avg_power_w']} Wh/h; "
              f"per 40 ms window: {mj:.2f} mJ (both DERIVED)")
    for label, pair in (('pipeline_increment_e2_minus_e3', ('e2', 'e3')),
                        ('daemon_increment_e3_minus_e1', ('e3', 'e1')),
                        ('e2_minus_e1', ('e2', 'e1'))):
        if pair[0] in runs and pair[1] in runs:
            inc = increment(runs[pair[0]], runs[pair[1]])
            report['derived'][label] = inc
            state = 'resolved' if inc['resolved'] else 'NOT RESOLVED'
            print(f"{label}: {inc['diff_w']} +/- {inc['u_w']} W ({state})")
    if 'e1' in runs:
        e1 = runs['e1']
        spot_w = [v * i for v, i in zip(e1['spots_v'], e1['spots_a'])]
        report['predictions']['P1'] = {
            'rule': 'E1 average power in 2.5-3.5 W',
            'spot_powers_w': [round(w, 3) for w in spot_w],
            'derived_avg_w': e1['derived_avg_power_w'],
            'pass': all(2.5 <= w <= 3.5 for w in spot_w)
                    and 2.5 <= e1['derived_avg_power_w'] <= 3.5}
    if 'pipeline_increment_e2_minus_e3' in report['derived']:
        inc = report['derived']['pipeline_increment_e2_minus_e3']
        report['predictions']['P2'] = {
            'rule': 'E2 exceeds E3 by at least 0.1 W; below the error budget -> not resolvable',
            'pass': inc['resolved'] and inc['diff_w'] >= 0.1,
            'resolved': inc['resolved']}
    if 'e2' in runs:
        report['predictions']['P3'] = {
            'rule': 'rail >= 4.75 V at every E2 spot read',
            'spots_v': runs['e2']['spots_v'],
            'pass': all(v >= 4.75 for v in runs['e2']['spots_v'])}
    for k, v in report['predictions'].items():
        print(f"{k}: {'PASS' if v['pass'] else 'FAIL'} ({v['rule']})")
    if a.out:
        json.dump(report, open(a.out, 'w'), indent=1)
        print(f'report -> {a.out}')


if __name__ == '__main__':
    main()
