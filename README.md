# Traceable flagging of neurogenic motor unit potentials in needle EMG

Code for *A Traceable Decision-Support Tool for Flagging Neurogenic Motor Unit Potentials in Needle EMG: A Feasibility Study* (Muscle & Nerve manuscript, in preparation).

| File | Purpose |
|---|---|
| `extraction_engine.py` | Signal-processing engine (V2.10.4). Detection, family sorting, the Table I family score, and the two output modes below. |
| `v22_clinical_governance.py` | Display/export helpers imported by the engine. |
| `score_seconds.py` | Second-level evaluation reported in Results (flag rule, F1, Wilson CIs, AUC with recording-level bootstrap). |

## Output modes

- **Mode B (strict):** strict abnormal morphology only. An event must be count-eligible, have current evidence, be analysable, and belong to a supported recurrent family, with no review rule firing.
- **Mode C (review):** everything in Mode B plus review candidates (analysability, ownership, or research-phenotype screens), each with a plain-English reason. Review candidates are for physician review only.

V2.10.4 is the frozen V2.10.3B-R7.5 engine with the legacy modes (A, D gallery, E) and the legacy audit stages removed. Detection, family sorting and scoring are unchanged. The review layer was called Mode F in earlier versions; the ledger column `mode_f_visible` keeps that name.

## Method summary (engine parameters)

- **Filtering:** 4th-order Butterworth band-pass, 20 Hz to 5 kHz.
- **Detection:** Teager-Kaiser energy (TKEO), smoothed over 1.5 ms. Noise floor = MAD noise plus running median of TKEO; threshold = 4 × floor. Peaks closer than 3 ms are merged, keeping the stronger (0.55 × relative amplitude + 0.45 × relative TKEO).
- **Window:** 10 ms before to 15 ms after each peak.
- **Family sorting:** weighted similarity (correlation 0.45, amplitude 0.15, duration 0.15, phases 0.15, lag 0.10), match threshold 0.74, lag search ±2 ms. Vetoes: inter-discharge interval < 5 ms, SNR < 2, lag SD > 1.5 ms.
- **Family confidence:** High = ≥ 8 discharges, median r ≥ 0.92, min r ≥ 0.88, review fraction ≤ 0.30. Moderate = ≥ 5, ≥ 0.88, ≥ 0.82, ≤ 0.55.
- **Eligibility:** a family is scored only if it has ≥ 5 discharges with High or Moderate confidence, or exceptional morphology (any of: peak-to-peak ≥ 1000 µV, ≥ 5 phases, ≥ 6 turns).
- **Table I score (0–8):** +2 peak-to-peak ≥ 1000 µV; +1 each for amplitude ≥ recording 85th percentile, duration ≥ 12 ms or ≥ 85th percentile, ≥ 5 phases, ≥ 6 turns, ≥ 5 discharges, High/Moderate confidence.
- **Second-level flag:** a one-second block scores the highest Table I score of any included recurrent family (engine tier `clean_recurrent` or `candidate_recurrent`) with a discharge in that second, else −1. Flag at score ≥ 4.

## Running

```
python extraction_engine.py --wav <recording.wav> --time-window <start>-<end> --output-base <out_dir> --stage full
python score_seconds.py --recordings recordings.csv --families families.csv --events events/ --annotated annotated.csv
```

`--stage full` runs all six stages (extract, govern, consolidate, validate, doctor, plot); `--stages` picks a subset (default extract, govern, consolidate). `--plots` takes `modeb`, `modec` or `all` (default).

Input formats for `score_seconds.py` are documented in its header. Expected output on the study data:

```
t=4: TP 63 FN 6 FP 11  recall 0.913 [0.823-0.960]  precision 0.851 [0.753-0.915]  F1 0.881
AUC 0.9525  95% CI 0.869-0.987 (recording-level bootstrap)
```

## Data availability

The needle EMG recordings and physician annotations are clinical data and are not distributed. Recording identifiers in any derived files are opaque codes.

## Intended use

Research decision support only. Flags are for physician review and are not a diagnosis.

## Integrity

SHA-256 of `extraction_engine.py`: `987e4b2acc15962d3bd35758cd021bbc0a2096e9cf0cff3f617a7138fef87c00`

## Licence

MIT, see `LICENSE`.
