# state_est scripts

Offline data and models for failure-risk and fault estimation on the default locomotion policies (A2, ANYmal D).
Reports: `results/reports/state_est/`.

| Script | What |
| --- | --- |
| `collect.py` | failure / fault sequences (one HDF5 per event type); `--case deploy`: whole rounds with random faults on the lattice map |
| `collect_v5.py` | v5 collection; since 2026-12-16 fall collection (`--survey`) moved to `scripts/forge/surveillance/collect_falls.py` |
| `build_fall_stall.py` | v4 terrain failures split into `fall.h5` / `stall.h5` |
| `snapshots.py`, `gp.py`, `fail_risk_gp.sh` | snapshot sparse-GP fail risk (privileged features) |
| `proprio_estimator.py`, `proprio_estimator.sh` | proprioception-only GRU: fall risk at 0.5 / 1 / 2 s and per-foot fault probability; GRU size ablation; test and deploy evaluation |
| `deploy_gap.py` | fault events of the test set vs the deploy rounds by base shake (terrain proxy), concurrent faults, motor severity, start tile |
| `deploy_check.py` | proprio estimator on the deploy rounds: fault detection over the whole rollout vs restarted at onset − 5 s; inputs of the rounds dropped as non-finite |
| `train_estimator.py`, `summarize.py`, `sweep_fault.py` | v2 estimator (shard format, v2 data deleted) |

## Known data issues (deferred, 2026-12-07)

The v4 sets (`logs/state_est/v4/<robot>/`) are used as they are for now. The user decided to fix these later:

1. **Failure x fault ratio.** Sequence counts per cell (fault none / yes x failure none / fall / stall) are skewed:
   stuck leads fail in 74-83 % (mostly stalls), slip leads almost never, motor rarely on A2 (64 falls in 10,000).
   A model can learn "stuck => failure" or "failure => no fault". The proprio estimator draws every set group
   equally often (`--cap` sequences each) and reports metrics per set so that the confound stays visible.
2. **Twins duplicate their lead before the onset.** `data_nominal` is overwritten with the lead's state until the
   fault starts, so the first 15 s of a twin repeat the lead.
3. **Tile-type mix.** Failure and failure-free sets differ by tile type (A2 rough: 4445 failures vs 257 failure-free
   windows; boxes the reverse). A model can learn the tile instead of the state. Not balanced yet.
4. **Faults only on gentle rough.** motor / slip / stuck were collected on the lowest `rough` band only; no fault on
   hard terrain. The fault head's false alarms on `terrain_ok`, `fall`, `stall` and the `deploy` rounds (faults on
   the lattice map) measure this gap. Measured 12-07 (`deploy_gap.py`): deploy faults after calm walking (base
   shake below the test median) are found at 87–97 %, after shake above the test p90 at 35–59 % (test: ~99 % at
   any shake); weak motor faults suffer most. Addressed 12-07 by training on data v5
   (`proprio_estimator.sh <robot> v5`): deploy motor 86–94 %, after strong shake 73–91 %.
5. **Natural rates.** All window sets are event-centred, so probabilities are calibrated to the sampling mixture,
   not to deployment rates. The `deploy` rounds give natural rates for one fault schedule.
6. **No slow or standing normal states** (found 12-07). Every normal frame walks at the 1–1.5 m/s command; frames
   below 0.1 of the command are 95–98 % positive (only 81–177 from `terrain_ok`). A GP with stall labels reads a
   standing robot as about to fail (A2 0.43 / 0.85 / 0.97). Plan with set ratios (command schedule, falls and faults
   at every speed and terrain, one positive oversampling factor, natural weights):
   `results/reports/state_est/20261205_fail_risk_gp/REPORT.md` "Plan: data v5".
7. **Fixed fault position in the crops** (found 12-07, `deploy_check.py`). Every fault crop starts 5 s before the
   onset and training windows start from a zero hidden state, so the estimator never sees a fault begin long after a
   reset. On the deploy rounds, restarting the estimator 5 s before each onset raises motor / stuck detection from
   53–69 % to 74–79 %; the full-rollout drop grows with onset time (A2 motor 60 % → 45 % for onsets 5–15 s → 30–50 s).
   FIXED 12-07: `proprio_estimator.py --crop long --chunk 400,1000` (`proprio_estimator.sh <robot> long`, output
   `proprio_long/`): whole-rollout detection 65–78 %, no drop with onset time. The rest of the gap to the test set
   (~99 %) is issue 4 and concurrent faults.
