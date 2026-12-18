#!/usr/bin/env python3
"""Second-level neurogenic flag evaluation (Results section of the paper).

Score of a one-second block = highest family neurogenic score (Table I) of any
included recurrent family with a discharge in that second, else -1.
A second is flagged when its score >= threshold (default 4).

Inputs (none are distributed; see README):
  --recordings  CSV: recording_id, group (neurogenic|normal|myopathic), sampling_rate_hz, duration_s
  --families    CSV: recording_id, family_analysis_key, included (True/False), family_neuro_score
  --events      folder with one <recording_id>.csv per recording: roi_sample_idx, family_analysis_key
  --annotated   CSV: recording_id, second  (physician-annotated seconds)
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd


def block_scores(events, fs, duration_s, fam_scores):
    blk = events.roi_sample_idx.astype("int64") // fs
    n = math.ceil(round(duration_s * fs) / fs)
    out = {}
    for k in range(n):
        vals = [fam_scores[f] for f in set(events.family_analysis_key[blk == k]) if f in fam_scores]
        out[k] = max(vals) if vals else -1.0
    return out


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def wilson(k, n, z=1.959964):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def evaluate(rec, fam, events_dir, ann, thresholds=(3, 4, 5, 6), flag_at=4, n_boot=5000, seed=20261030):
    fam = fam[fam.included.astype(str).str.lower() == "true"].dropna(subset=["family_neuro_score"])
    scores, annotated = {}, {}
    for r in rec.itertuples():
        fs_ = {f: float(v) for f, v in zip(fam.family_analysis_key[fam.recording_id == r.recording_id],
                                            fam.family_neuro_score[fam.recording_id == r.recording_id])}
        ev = pd.read_csv(Path(events_dir) / f"{r.recording_id}.csv", usecols=["roi_sample_idx", "family_analysis_key"], dtype=str)
        scores[r.recording_id] = block_scores(ev, int(r.sampling_rate_hz), float(r.duration_s), fs_)
        marks = set(ann.second[ann.recording_id == r.recording_id].astype(int))
        annotated[r.recording_id] = [v for k, v in scores[r.recording_id].items() if k in marks]
    pos_ids = list(rec.recording_id[rec.group == "neurogenic"])
    neg_ids = list(rec.recording_id[rec.group != "neurogenic"])
    P = [v for s in pos_ids for v in annotated[s]]
    N = [v for s in neg_ids for v in annotated[s]]
    res = {"n_pos": len(P), "n_neg": len(N), "thresholds": {}}
    for t in thresholds:
        tp = sum(v >= t for v in P); fp = sum(v >= t for v in N); fn = len(P) - tp
        res["thresholds"][t] = {"TP": tp, "FN": fn, "FP": fp, "F1": 2 * tp / (2 * tp + fn + fp),
                                "recall": tp / len(P), "precision": tp / (tp + fp) if tp + fp else float("nan"),
                                "recall_wilson95": wilson(tp, len(P)), "precision_wilson95": wilson(tp, tp + fp) if tp + fp else None}
    res["AUC"] = auc(P, N)
    # Recording-level bootstrap: seconds within one recording are not independent.
    rng, boot = np.random.default_rng(seed), []
    for _ in range(n_boot):
        pk = rng.choice(pos_ids, len(pos_ids)); nk = rng.choice(neg_ids, len(neg_ids))
        boot.append(auc([v for s in pk for v in annotated[s]], [v for s in nk for v in annotated[s]]))
    res["AUC_CI95"] = tuple(np.percentile(boot, [2.5, 97.5]))
    for name, ids in (("unannotated_neurogenic", pos_ids), ("unannotated_non_neurogenic", neg_ids)):
        un = [v for s in ids for k, v in scores[s].items() if k not in set(ann.second[ann.recording_id == s].astype(int))]
        res[name] = (sum(v >= flag_at for v in un), len(un))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("recordings", "families", "events", "annotated"):
        ap.add_argument(f"--{a}", required=True)
    a = ap.parse_args()
    r = evaluate(pd.read_csv(a.recordings), pd.read_csv(a.families), a.events, pd.read_csv(a.annotated))
    print(f"annotated seconds: {r['n_pos']} neurogenic, {r['n_neg']} non-neurogenic")
    for t, m in r["thresholds"].items():
        print(f"t={t}: TP {m['TP']} FN {m['FN']} FP {m['FP']}  recall {m['recall']:.3f} "
              f"[{m['recall_wilson95'][0]:.3f}-{m['recall_wilson95'][1]:.3f}]  precision {m['precision']:.3f}"
              + (f" [{m['precision_wilson95'][0]:.3f}-{m['precision_wilson95'][1]:.3f}]" if m['precision_wilson95'] else "")
              + f"  F1 {m['F1']:.3f}")
    print(f"AUC {r['AUC']:.4f}  95% CI {r['AUC_CI95'][0]:.3f}-{r['AUC_CI95'][1]:.3f} (recording-level bootstrap)")
    for k in ("unannotated_neurogenic", "unannotated_non_neurogenic"):
        print(f"{k} seconds flagged at 4: {r[k][0]}/{r[k][1]}")


if __name__ == "__main__":
    main()
