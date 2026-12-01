#!/usr/bin/env python3
"""
Recalcule les metriques de tous les fichiers de predictions de flow deja
sauvegardes (<prefixe>_predictions.npz : pred, gt, mask, restype), sans
inference, apres un changement de l'evaluation (par exemple de nouveaux
atomes symetriques dans flow_common._SYM_SWAPS).

Pour chaque fichier : reecrit <prefixe>_predictions.npz (RMSD par residu...),
_metrics.json (en gardant les champs en plus, comme sample_steps),
_per_restype.csv et les figures. Puis, pour chaque dossier d'evaluation
(summary.csv de evaluate_flow.py) : met a jour summary.csv, comparison.png et
les courbes rmsd_cdf_by_resolution.png de chaque modele.
Les fichiers d'autres formats (classifieur : targets, probs) sont ignores.

Usage :
    python rescore_predictions.py              # tout runs/
    python rescore_predictions.py runs/evaluation_flow_context_e100
"""

import argparse
import csv
import glob
import json
import os

import numpy as np

from flow_common import aggregate, plot_rmsd_cdf, residue_metrics, save_flow_reports
from train_utils import plot_model_comparison

AGG_KEYS = set(aggregate({k: np.zeros(1) for k in ("rmsd", "rmsd_backbone", "rmsd_sidechain",
                                                    "bond_err", "angle13_err")}))
FLOW_KEYS = {"pred", "gt", "mask", "restype"}


def rescore_file(path):
    """Recalcule un fichier ; renvoie (rmsd_mean avant, apres) ou None."""
    d = np.load(path)
    if not FLOW_KEYS <= set(d.files):
        return None
    out_dir = os.path.dirname(path)
    prefix = os.path.basename(path)[: -len("_predictions.npz")]
    old = {}
    mpath = os.path.join(out_dir, f"{prefix}_metrics.json")
    if os.path.exists(mpath):
        with open(mpath) as f:
            old = json.load(f)
    before = float(np.nanmean(d["rmsd"])) if "rmsd" in d.files else float("nan")
    extra = {k: v for k, v in old.items() if k not in AGG_KEYS}
    agg = save_flow_reports(d["pred"], d["gt"], d["mask"], d["restype"], out_dir, prefix,
                            title=f"{os.path.basename(out_dir)} - {prefix}", extra=extra or None,
                            idx=d["idx"] if "idx" in d.files else None)
    return before, agg["rmsd_mean"]


def update_eval_dir(eval_dir):
    """summary.csv, comparison.png et rmsd_cdf_by_resolution.png d'un dossier
    de evaluate_flow.py."""
    spath = os.path.join(eval_dir, "summary.csv")
    with open(spath, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "rmsd_mean" not in rows[0]:
        return
    cols = list(rows[0])
    new_rows = []
    for r in rows:
        mpath = os.path.join(eval_dir, r["model"], f"{r['dataset']}_metrics.json")
        if os.path.exists(mpath):
            with open(mpath) as f:
                m = json.load(f)
            r = {**r, **{k: m[k] for k in cols if k in m}}
        new_rows.append(r)
    with open(spath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(new_rows)
    num = [{k: (v if k in ("model", "dataset") else float(v)) for k, v in r.items() if v != ""}
           for r in new_rows]
    plot_model_comparison(num, os.path.join(eval_dir, "comparison.png"),
                          metric_keys=("rmsd_mean", "rmsd_sidechain_mean", "frac_rmsd_lt_1A"))
    for model in sorted({r["model"] for r in new_rows}):
        curves = []
        for ds in [r["dataset"] for r in new_rows if r["model"] == model]:
            p = os.path.join(eval_dir, model, f"{ds}_predictions.npz")
            if ds != "val" and os.path.exists(p):
                curves.append((ds, np.load(p)["rmsd"]))
        if curves:
            plot_rmsd_cdf(curves[:3], os.path.join(eval_dir, model, "rmsd_cdf_by_resolution.png"),
                          title=f"{model} - RMSD par residu selon la resolution")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="*", default=["runs"])
    args = ap.parse_args()
    np.seterr(invalid="ignore", divide="ignore")

    files = sorted({f for r in args.roots
                    for f in glob.glob(os.path.join(r, "**", "*_predictions.npz"), recursive=True)})
    changed = 0
    print(f"{'fichier':70s}  RMSD moyen avant -> apres")
    for f in files:
        res = rescore_file(f)
        if res is None:
            continue
        b, a = res
        flag = "" if abs(a - b) < 5e-5 else "  *"
        changed += bool(flag)
        print(f"{f:70s}  {b:.4f} -> {a:.4f}{flag}")
    for r in args.roots:
        for s in sorted(glob.glob(os.path.join(r, "**", "summary.csv"), recursive=True)):
            update_eval_dir(os.path.dirname(s))
    print(f"\n{changed} fichier(s) modifie(s) (*). summary.csv et figures mis a jour.")


if __name__ == "__main__":
    main()
