#!/usr/bin/env python3
"""
Proportion d'angles chi faux (|delta chi| > --chi-tol) par acide amine et par
angle : une barre par chi (39 en tout), acides amines groupes par nombre de
chi. Chaque chi est compte sur tous les residus du type, independamment des
autres chi. Pour ASN chi2, GLN chi3 et HIS chi2, la partie claire de la barre
correspond aux retournements de 180 deg (amide O/N, cycle) que la densite ne
distingue pas. Atomes symetriques et echanges de noms pris en compte comme
dans analyze_flow_geometry.py. Labels en anglais.

Ecrit dans --out-dir : chi_errors_<modele>.png (un panneau par ensemble) et
chi_errors_<modele>.csv.

Usage :
    python plot_chi_errors.py
    python plot_chi_errors.py --pred runs/evaluation_flow_context_e100/hybride --sets test_3_4A
"""

import argparse
import csv
import os
from types import SimpleNamespace

import numpy as np

import analyze_flow_geometry as geo
from flow_common import STANDARD
from train_utils import (CATEGORICAL, SURFACE, TEXT_PRIMARY, TEXT_SECONDARY, _new_fig,
                         _style_axes, plt)

SET_TITLE = {"val": "Validation", "test_1_2A": "Test 1–2 Å",
             "test_2_3A": "Test 2–3 Å", "test_3_4A": "Test 3–4 Å"}


def chi_errors(path, chi_tol):
    """{(type, k): (n, part fausse, part retournement)} pour un fichier."""
    pred, gt, mask, rt, rmsd = geo.load(path)
    o = geo.residue_analysis(pred, gt, mask, rt, rmsd,
                             SimpleNamespace(chi_tol=chi_tol, frame_tol=30.0, fail_rmsd=1.0))
    d = o["dchi"]
    d_flip = geo.angle_diff(geo.chis(pred, rt), geo.chis(gt, rt), 180.0)
    out = {}
    for r in range(len(STANDARD)):
        sel = rt == r
        for k in range(4):
            if not geo.CHI_MASK[r, k] or not sel.any():
                continue
            wrong = d[sel, k] > chi_tol
            flip = wrong & (d_flip[sel, k] <= chi_tol) & geo.CHI_FLIP_MASK[r, k]
            out[(STANDARD[r], k)] = (int(sel.sum()), wrong.mean(), flip.mean())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", default="runs/evaluation_flow_context_e100/hybrid_chain_pep",
                    help="dossier contenant <ensemble>_predictions.npz")
    ap.add_argument("--name", default=None, help="nom du modele (defaut : nom du dossier)")
    ap.add_argument("--sets", nargs="*", default=["val", "test_3_4A"])
    ap.add_argument("--chi-tol", type=float, default=40.0)
    ap.add_argument("--out-dir", default="runs/chi_errors")
    args = ap.parse_args()
    np.seterr(invalid="ignore", divide="ignore")
    name = args.name or os.path.basename(os.path.normpath(args.pred))

    data = {}
    for s in args.sets:
        p = os.path.join(args.pred, f"{s}_predictions.npz")
        if os.path.exists(p):
            data[s] = chi_errors(p, args.chi_tol)
    if not data:
        raise SystemExit(f"aucun <ensemble>_predictions.npz dans {args.pred}")

    # acides amines groupes par nombre de chi, puis par ordre alphabetique
    n_chi = {STANDARD[r]: int(geo.CHI_MASK[r].sum()) for r in range(len(STANDARD))}
    types = sorted([t for t in n_chi if n_chi[t] > 0], key=lambda t: (n_chi[t], t))
    slots, pos, x = [], [], 0.0
    prev = None
    for t in types:
        if prev is not None:
            x += 0.6 if n_chi[t] == n_chi[prev] else 1.4       # plus d'espace entre groupes
        for k in range(n_chi[t]):
            slots.append((t, k))
            pos.append(x)
            x += 1.0
        prev = t
    pos = np.array(pos)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"chi_errors_{name}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ensemble", "type", "chi", "n", "faux", "dont_retournement"])
        for s, dd in data.items():
            for t, k in slots:
                n, wr, fl = dd[(t, k)]
                w.writerow([s, t, f"chi{k + 1}", n, f"{wr:.4f}", f"{fl:.4f}"])

    fig, axes = _new_fig(len(data), 1, figsize=(13, 2.9 * len(data) + 1.0), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (s, dd) in zip(axes, data.items()):
        for (t, k), xi in zip(slots, pos):
            n, wr, fl = dd[(t, k)]
            ax.bar(xi, 100 * (wr - fl), 0.8, color=CATEGORICAL[k], edgecolor=SURFACE,
                   linewidth=1.0)
            if fl > 0:
                ax.bar(xi, 100 * fl, 0.8, bottom=100 * (wr - fl), color=CATEGORICAL[k],
                       alpha=0.35, edgecolor=SURFACE, linewidth=1.0)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        _style_axes(ax)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("wrong χ (%)", fontsize=8)
        ax.set_title(SET_TITLE.get(s, s), loc="left", fontsize=10, color=TEXT_PRIMARY)
    ax = axes[-1]
    centers = [pos[[i for i, sl in enumerate(slots) if sl[0] == t]].mean() for t in types]
    ax.set_xticks(centers)
    ax.set_xticklabels(types, fontsize=9, color=TEXT_PRIMARY)
    ax.tick_params(axis="x", length=0)
    for nc in sorted(set(n_chi[t] for t in types)):
        xs = [c for c, t in zip(centers, types) if n_chi[t] == nc]
        ax.annotate(f"{nc} χ angle{'s' if nc > 1 else ''}", xy=(np.mean(xs), 0),
                    xycoords=("data", "axes fraction"), xytext=(0, -30),
                    textcoords="offset points", ha="center", fontsize=8, color=TEXT_SECONDARY)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CATEGORICAL[k]) for k in range(4)]
    handles.append(plt.Rectangle((0, 0), 1, 1, color=TEXT_SECONDARY, alpha=0.35))
    labels = [f"χ{k + 1}" for k in range(4)] + ["of which 180° flip (ASN, GLN, HIS)"]
    axes[0].legend(handles, labels, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=5,
                   frameon=False, fontsize=9, labelcolor=TEXT_PRIMARY, borderaxespad=0.2)
    axes[0].set_title(f"Wrong χ angles per amino acid (|Δχ| > {args.chi_tol:g}°)"
                      f"  ·  {name}  ·  {SET_TITLE.get(list(data)[0], '')}",
                      loc="left", fontsize=12, color=TEXT_PRIMARY, pad=26)
    fig.text(0.01, -0.03, "Each χ counted over all residues of the type, independently of the "
             "other χ. Equivalent atom names (ASP, GLU, PHE, TYR, VAL, LEU) handled.",
             fontsize=8, color=TEXT_SECONDARY, ha="left", va="top")
    fig.tight_layout()
    out = os.path.join(args.out_dir, f"chi_errors_{name}.png")
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"Ecrit : {out}, chi_errors_{name}.csv ({len(slots)} angles chi)")


if __name__ == "__main__":
    main()
