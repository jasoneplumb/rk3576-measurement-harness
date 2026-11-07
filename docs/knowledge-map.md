# RK3576 engineering knowledge map — 2026-11-06 (issue #96)

A consolidation of what the committed reports establish, what they do not, and
which experiment would reduce the most uncertainty next. **Documentation and
planning only.** No measurement was run for this document and no number below is
new: every figure is copied from the linked committed report and carries that
report's measurement boundary. Nothing here supports a claim about SMARC
portability, other boards, or commercial demand.

## How to read the tags

| Tag | Meaning |
|---|---|
| **measured** | Observed directly in a registered run, as reported in the linked document |
| **derived** | Arithmetic on measured values (stated), no new observation |
| **hypothesized** | A proposed explanation no committed run has tested |
| **unresolved** | A question the evidence does not answer |
| **failed prediction** | A pre-registered prediction that FAILed; kept as a finding |

**Verification status.** "Report-verified" means this document checked the figure
against the committed report text. "Recomputed" means a committed analyzer
reproduced it from raw data, as the report itself states. This document
**independently recomputed nothing**; raw captures are gitignored (see
"Raw-data inventory").

## 30-second overview

**Known (measured, boundaries as noted):**

1. Host execution model dominates NPU scaling. Python path adds a near-constant
   ~5.5 ms per MobileNetV2 call and hides most of int8's speedup. Use the vendor
   binary as a control.
2. CPU and NPU interfere through shared memory in both directions (STREAM Triad
   −17.5 %, RKNNLite call +~9 %). The route is not localized.
3. A live wake-word pipeline's decisions are bit-identical across host, board,
   live capture and every duty-cycling arm. Quality (21 % misses, 92 false
   activations/h) is set by detection rules, not by compute.
4. Whole-device energy at 100 Hz is measurable to ~0.015 % per window, but a
   cross-window power **difference** is limited to **27.3 mW** by session
   repeatability, and A0's wander (up to 216 mW) has no identified source.

**Why it matters:** the inference call time, the scaling ratio and the energy
saving are each properties of the *measurement path*, not just the silicon.
Boundaries and controls decide what a number means.

**Next discriminating experiment:** none at boundary 3 for the power question
(stop, see P0). The best remaining spend is **P1 step 1**, an offline accounting
of existing KWS Stage 4b/6 data (no board time), then at most one registered
board run if a named gap survives.

## Evidence table

Boundaries: **call wall** = synchronous `RKNNLite.inference` or `rknn_run` wall
time on the host clock (never accelerator time); **B3** = whole-device DC input
power, FNB58 100 Hz, host-integrated; **S-clock** = capture sample clock;
**M-clock** = host monotonic clock. Boundaries B1/B2 (inference-only,
per-subsystem power) are **not measured** anywhere.

| Question | Workload / boundary | Measured | Tag and limit | Source |
|---|---|---|---|---|
| What constrains NPU concurrency? | ResNet50, call wall + vendor `rknn_run`; threads vs processes | 2 vendor processes on separate requested cores 1.73× / 1.74× the same-core control; 2 Python processes 1.42×; threads in one interpreter 1.14–1.16× (#17) | **measured.** Core masks are requested values, not proof of device occupancy. Tiny CNN cannot show a core effect (host work dominates). | [process parallelism](results-process-parallelism.md), [multicontext ResNet50](results-multicontext-resnet50.md) |
| Why is ResNet50 single-call time bimodal? | ResNet50, call wall, pinned | A72 25.9 / 26.3 ms vs A53 33.7 / 33.7 ms; DDR pin at 1320 MHz adds 7.03 / 7.31 ms on the A72 | **measured**, causal (manipulated). Placement predicts the slow thread-mode arm 12/12; residual interpreter effect is **unresolved** (no clean unpinned baseline) | [bimodality](results-resnet50-bimodality.md), [DDR](results-resnet50-ddr.md), [placement](results-multicontext-placement.md) |
| Do CPU and NPU interfere? | ResNet50 + STREAM, STREAM-reported rate + call wall | Triad ×0.826 / ×0.825; RKNNLite call ×1.094 / ×1.092; vendor `rknn_run` ×1.059 / ×1.061 | **measured**, both directions, 0.2 % between passes. Route (DRAM / interconnect / cache) **unresolved**; NPU bytes **not measured** | [STREAM co-run](results-stream-corun.md) |
| Does quantization improve usable inference? | MobileNetV2 fp16/int8, 1000 ImageNetV2 images | Vendor 4.62→2.77 ms (1.67×); Python call 10.26→8.21 ms (1.25×); top-1 53.1 %→52.5 %, McNemar p = 0.48; 14.6 % of predictions change | **measured.** Accuracy cost **unresolved** (not shown absent). **Failed prediction:** P1 int8 and P4 (tolerance was mis-derived from the fp16 simulator) | [MobileNetV2](results-mobilenetv2.md) |
| Does fast inference yield good detection? | KWS Stage 4, S-clock | 42/200 misses, 17 false activations in 0.1844 h (92.2/h); median onset→decision 0.769 s; host fp32 == board fp16 on every decision | **measured.** Latency includes the word's unannotated position inside its clip. | [Stage 4](results-kws-stage4.md) |
| Does live capture change decisions? | KWS Stage 4b, M-clock + S-clock | L_ad median 3.86 ms, p95 13.05 ms, max 414.2 ms; zero loss; same 175 decisions as Stage 4 (wired digital loopback) | **measured.** **Failed prediction:** L_ad max (<80 ms predicted). Acoustic validation: 4 attempts, none accepted, so **unresolved**. L_ad modes follow A72 clock (3.84 / 5.92 / 13.09 ms at 2208 / 1008 / 408 MHz). | [Stage 4b](results-kws-stage4b.md) |
| Does batching change compute or only wakeups? | KWS Stage 6, S→decision latency, CPU/NPU residency | Median L_sd 4.0 ms (A0) → 578.5 / 578.9 ms (C1000); A72 busy share ~0.044–0.047 in all pipeline arms; decisions bit-identical | **measured.** W1 **failed prediction** (NPU suspend is not a pure function of idle gap) | [Stage 6](results-kws-stage6.md) |
| Does batching save energy? | KWS Stage 6 energy, B3 | A0 3.3079 W, C1000 3.2696 W (−38.3 mW, resolved); A0 − I0 = +0.2878 W | **measured.** Only C1000 exceeds the 27.3 mW floor; bound is ≤ 38.3 mW (≈13 % of pipeline cost). **Failed prediction:** Stage 6 P8 missed by 0.003 in one pass. No subsystem attribution. | [Stage 6 energy](results-kws-stage6-energy.md) |
| Is the energy instrument adequate? | FNB58 100 Hz, B3 | E2 − E3 = +0.3140 ± 0.0011 W; per-window budget 0.015–0.018 % | **measured.** Per-window budget is not the limit on a cross-window difference (next row). | [FNB58](results-fnb58-energy.md) |
| Can cross-window B3 differences be resolved? | 24-window drift, A0/C1000 blocks | A0 span 196.2 mW; C1000 span 40.9 mW; registered floor 120.6 mW; 27.3 mW stands | **measured.** `floor_lowered: no`. Failed predictions P3, P4, P5, P6, P9 | [drift](results-drift.md) |
| What explains A0's wander? | A72 governor pin; both-cluster pin + 43 power-path states | A72 pinned: worst pair 154.8 mW, range 180.1 mW. Both pinned: A0 range 216.0 mW (pair 98.4 mW); 0 of 43 covariates varied | **measured**, governor eliminated as **sole** cause only. **Unresolved:** source. #67 closed as irreducible at B3 with this instrument; regulator states are instants at marks, not integrated | [governor pin](results-governor-pin.md), [power path](results-power-path.md) |
| Is the engine interface portable across backends? | ORT + RKNN, clock-namespace metadata | Frozen at `multicontext-0.5`; 0 problems in 12 directories | **measured** for one non-blocking backend (ORT) only. RKNN `async_mode` is a no-op (lag 0, ids always 0) | [promotion](results-nonblocking-promotion.md), [async mode](results-rknn-async-mode.md) |

## Dependency map

```
Q1 host-vs-NPU scaling ──► #17 threads 1.14–1.16× ──► H: shared interpreter? ──► #18 processes 1.42–1.73× (supported)
        │                                                                              │
        └► Q: bimodal call ──► #24 CPU cluster (A72/A53) ──► #41 DDR level (causal) ──► #44 placement 12/12
                                                                                       └► residual interpreter effect: UNRESOLVED

Q2 CPU/NPU interference ──► #20 STREAM co-run, both directions ──► route (DRAM/interconnect/cache): UNRESOLVED

Q3 quantization value ──► #38 MobileNetV2 ──► Python overhead hides int8 speedup ──► always use vendor control
                                          └► int8 accuracy cost: UNRESOLVED (p=0.48, 14.6 % predictions change)

Q4 live KWS quality ──► Stage 4 (21 % miss, 92 FA/h) ──► Stage 4b live L_ad ≈ 4 ms ──► Stage 6 batching: latency up, work same
Q5 does batching save energy? ──► #56 FNB58 (100× tighter) ──► Stage 6 energy: ≤ 38 mW, only C1000 resolves
        └► floor set by repeatability ──► #60 floor 27.3 mW ──► #67 drift ──► governor pin ──► power path
                                                              └► irreducible at B3 (closed 2026-11-04)
                                                              └► next question: B1/B2 (no sensor found — see P0)
```

**Findings that transfer beyond RK3576** (methodological, not performance
claims for other hardware; each is a hypothesis about other platforms until
repeated there):

1. A language-runtime path can mask an accelerator effect: the Python overhead
   changed int8's apparent speedup from 1.67× to 1.25×. Keep a no-runtime control.
2. A requested affinity mask is not evidence of placement; classify by observed
   placement (#44).
3. Per-window instrument uncertainty can be ~100× smaller than session
   repeatability; the difference floor is the larger one. Register a repeat floor.
4. A resolved difference is not an attributed one: C1000's −38.3 mW is a B3
   quantity and no subsystem is credited.

## Raw-data inventory

Raw outputs (`results*/`, `artifacts/`, board evidence, `*.npy`, models) are
gitignored by project rule and are not committed. Committed: the reports,
pre-registrations, and, for KWS Stage 4, `docs/kws_stage4/` (stream definition,
frozen parameters, dev/eval segments). Each report names the archived files it
used (`live_run.json`, `recompute.json`, `capture_meta.json`, `frames.jsonl`,
`windows.jsonl`) and their SHA256.

| Result | Verification state |
|---|---|
| Drift, governor pin, power path, Stage 6 energy | Report-verified here. Reports state the offline recompute reproduced logits bit for bit (215,424 windows for drift and governor pin; 179,760 for Stage 6 energy). Power analyses are analyzer outputs; **not independently recomputed here** |
| FNB58 energy | Report-verified; analyzer `scripts/fnb58_energy_analyze.py` has unit tests |
| Process parallelism, bimodality, DDR, placement, STREAM, MobileNetV2 | Report-verified only |
| KWS Stage 4 / 4b | Report-verified; Stage 8 OTLP traces reconstruct 16,568/16,568 board windows ([Stage 8](results-kws-stage8-otel.md)) |
| Raw capture availability | **Local to the operator machine and board; not in the repo.** This document cannot confirm any capture is still present |

Action implied: before a P1 run, check that the Stage 4b/6 `windows.jsonl` files
are available locally. If not, P1 step 1 cannot be done offline.

## Ranked uncertainty-reduction backlog

Effort is a rough estimate by this author, not a measurement.

| Rank | Item | Hypotheses separated | Observable | Effort | Stop condition |
|---|---|---|---|---|---|
| 1 | **P1 step 1:** offline accounting from existing Stage 4/4b/6 data: per-window MFCC, inference, decision cost vs A72 clock vs B3 power by arm | Whether stage costs (MFCC 1523 µs, inference 1374 µs, total 3584 µs at 2208 MHz, Stage 4b) can account for the resolved A0 − I0 = +0.2878 W increment | A table of stage time shares per arm next to B3 power, with uncertainty | 1–2 days, no board time | Stop if raw `windows.jsonl` is unavailable or the table adds no new gap beyond this document |
| 2 | **P0:** decide whether any untested cause or boundary remains for A0 wander | Whether B1/B2 sensing exists | Presence of a rail-current sensor | Hours (review) | **Met: record the limit and stop** (see P0) |
| 3 | **P1 step 2:** one registered board run, only if step 1 names a gap | Capture vs feature vs inference vs decision cost attribution | Per-stage time on the S/M clocks plus B3 power, with miss/false-activation counts | 1–2 sessions, pre-registration first | Stop after one pass if the effect is below 27.3 mW; do not repeat |
| 4 | **P2:** generalization check of host overhead or contention on a second platform | Whether the Python-masks-accelerator finding is platform-specific | Ratio vendor/Python call time on a portable workload | Out of scope until 1–3 warrant | Not started; no hardware purchase prerequisite |
| 5 | STREAM route localization (no NPU byte counter) | DRAM vs interconnect vs cache | Needs a counter the board may not expose | Unknown | Stop if no counter is exposed |
| 6 | int8 accuracy cost with more images | Whether int8 has a small real top-1 cost | McNemar on a larger set | Low | Stop at a registered n |

## P0 — can boundary-3 power differences support decisions?

**Reviewed:** #67 (closed 2026-11-04 as irreducible at this boundary), the
drift, governor-pin and power-path reports.

**Position:** a cross-window B3 difference below **27.3 mW** cannot support a
decision. Within one block C1000 is stable (pairs 3.5–14.8 mW) but A0 is not
(up to 120.6 mW). Three registered sessions eliminated or nulled every software-
observable candidate: governor (not sole cause), both-cluster frequency, 43
instrumented regulator and USB states. Thermal and A53-frequency looks are
post-hoc on #67, not registered.

**Untested cause or different boundary:** the only remaining route is a
different boundary (B1/B2, a current sensor on a core rail). The operator's
probe note on 2026-11-06 (project memory, **not a committed document**) records
no sensor found in sysfs, I2C or the PCB; the rails are RK806 bucks without a
shunt. This map cannot cite a committed report for that claim, so it stays
**unresolved pending the probe being written up**.

**Recommendation: record the limit and stop.** Do not run another B3 session of
this family. Reopen only if an external shunt/inline measurement at B1/B2 is
proposed with its own pre-registration.

## P1 — end-to-end KWS performance and energy accounting

### Minimal application model (draft, derived from committed figures)

One 40 ms hop (640 samples at 16 kHz, 16000-sample window):

```
capture ─► window/features (MFCC) ─► inference (RKNNLite) ─► softmax/decision
 S-clock      M-clock stage time        call wall time         detector rule
```

| Term | Quantity | Clock / boundary | Value (source) | Tag |
|---|---|---|---|---|
| Sample-to-decision, live | L_ad | M-clock, last-sample capture → decision | median 3.86 ms, p95 13.05, max 414.2 (Stage 4b) | measured |
| Detection latency | onset → decision | S-clock | median 0.769 s, p95 1.196 s (Stage 4) | measured |
| MFCC stage time | per window | M-clock, A72 at 2208 MHz | 1523 µs (Stage 4b) | measured |
| Inference call | per window | **call wall**, not NPU time | 1374 µs (Stage 4b) | measured |
| Per-window total | | M-clock | 3584 µs; ≈ 9.0 % of the 40 ms hop | measured; share is **derived** |
| Quality | misses, false activations | S-clock | 42/200 (21.0 %, 95 % CI 15.9–27.2 %); 17 in 0.1844 h | measured |
| Idle device power | I0 | B3 | 3.0201 ± 0.0016 W (Stage 6) | measured |
| Pipeline power | A0 − I0 | B3 | +0.2878 W, resolved | measured |
| Batched saving | C1000 − A0 | B3 | −38.3 mW; floor 27.3 mW | measured; bound only |

Composition (derived): `P_avg ≈ P_idle + ΔP_pipeline`, with
`ΔP_pipeline = 0.2878 W` at A0 and at most 38.3 mW less when batched at 1 s.
Latency adds the 0.58 s batching delay when batching. Quality is unchanged
because decisions are bit-identical.

**Do not conflate:** L_ad (host clock), onset latency (sample clock) and call
wall time are distinct domains. `inference_us` is not NPU execution time.
B3 power covers the whole board; no row attributes energy to capture, features,
NPU or decision.

### Gaps (what is not measured simultaneously)

1. Energy per stage: B1/B2 not measured, so ΔP_pipeline cannot be split.
2. Stage 4b timing and B3 power came from different sessions, not one window.
3. Acoustic (microphone) accuracy: none accepted.
4. Energy is mean power × time; **131.41 mJ per 40 ms window is not a
   per-inference measurement**.

Step 1 (offline, per backlog rank 1) addresses gap 2 using data already
captured. Gap 1 is blocked by hardware (P0). Do not start a board run until
step 1 shows what it would separate.

## P2 — generalization check

**Candidate:** the "language-runtime path masks accelerator effect" finding
(MobileNetV2 vendor-vs-Python ratio).
**Portable contract (proposed):** same model and input set, a runtime-free
control and a language-binding path on each platform, call wall time at the
same boundary, ratio reported with per-run ranges.
**Pass/fail:** the vendor/binding ratio differs from 1 by more than the
within-platform run range.
**Gate:** do not start until P1 step 1 is done. No hardware purchase is implied.
This is a methodology check, not a portability claim.

## Issue links

- #67 (closed, irreducible at B3): linked, not duplicated.
- #3 remains open for hardware-gated items only.
- #96 (this issue).

## Provenance

Document written 2026-11-06 from committed reports on `main` at `12ce240`. No
board access, no measurement and no recomputation were performed. Figures
were checked by reading the linked report headlines and tables.
