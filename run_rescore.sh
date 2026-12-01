#!/usr/bin/env bash
# Reevaluation complete SANS inference, apres un changement de l'evaluation
# (atomes symetriques VAL / LEU / ARG, colonne « complet* ») :
#   1) metriques de tous les *_predictions.npz (rescore_predictions.py)
#   2) best-of-K a partir des echantillons sauvegardes (sample_rotamers.py --rescore)
#   3) analyses geometriques, d'erreurs et de rotameres de chaque serie
#   4) resumes (seeds, tableau des options) et graphes
# Les etapes qui lisent les donnees (atom14, contexte, cubes) sont sautees si
# $DATA est absent (le reste tourne partout).
#
# Usage :  bash run_rescore.sh
# Variables : DATA (/data/eyerly)

DATA=${DATA:-/data/eyerly}
ATOM14=$DATA/splits_atom14.npz
CTX=$DATA/splits_ca_context.npz
LMDB=$DATA/splits_preprocessed.lmdb
SPLITS=$DATA/pdb_cryoem_splits/splits.json
HAVE_DATA=0
[ -f "$ATOM14" ] && [ -f "$SPLITS" ] && HAVE_DATA=1
SETS="val test_1_2A test_2_3A test_3_4A"

echo "[$(date '+%F %T')] 1. metriques des predictions"
python rescore_predictions.py > runs/rescore_predictions.txt 2>&1 || exit 1
tail -n 1 runs/rescore_predictions.txt

echo "[$(date '+%F %T')] 2. best-of-K"
[ -f runs/rotamer_best_of_k/val_samples.npz ] && \
    python sample_rotamers.py --model hybrid_chain_pep --rescore > runs/rotamer_best_of_k.txt 2>&1

# preds <ensemble> nom=dossier ... : arguments --pred des analyses
preds() {
    local ds=$1; shift
    local out=() spec
    for spec in "$@"; do
        local f=${spec#*=}/${ds}_predictions.npz
        [ -f "$f" ] && out+=(--pred "${spec%%=*}=$f")
    done
    echo "${out[@]}"
}

geometry() {   # geometry <dossier de sortie> nom=dossier ...
    local out=$1; shift
    for ds in $SETS; do
        local p; p=$(preds "$ds" "$@")
        [ -z "$p" ] && continue
        # shellcheck disable=SC2086
        python analyze_flow_geometry.py $p --out-dir "${out}/${ds}" > "${out}_${ds}.txt" 2>&1
    done
}

errors() {     # errors <dossier de sortie> <avec section 4 : 0/1> nom=dossier ...
    local out=$1 pep=$2; shift 2
    if [ "$pep" = 1 ] && [ $HAVE_DATA = 0 ]; then echo "  (saute : $out, donnees absentes)"; return; fi
    for ds in $SETS; do
        local p; p=$(preds "$ds" "$@")
        [ -z "$p" ] && continue
        local extra=()
        [ "$pep" = 1 ] && extra=(--atom14 "$ATOM14" --splits "$SPLITS" --set "$ds")
        # shellcheck disable=SC2086
        python analyze_flow_errors.py $p "${extra[@]}" --out-dir "${out}/${ds}" \
            > "${out}_${ds}.txt" 2>&1
    done
}

E100=runs/evaluation_flow_e100
NCO=runs/evaluation_flow_nco_e100
CTXE=runs/evaluation_flow_context_e100
CHI=runs/evaluation_flow_chi_e100
BASE=("joint=$E100/joint" "atome=$E100/atome" "backbone=$E100/backbone" "hybride=$E100/hybride")

echo "[$(date '+%F %T')] 3. analyses"
geometry runs/geometry_nco_e100 "${BASE[@]}" "hybrid_nco=$NCO/hybrid_nco" "backbone_nco=$NCO/backbone_nco"
geometry runs/geometry_context_e100 "hybride=$CTXE/hybride" "hybrid_pep=$CTXE/hybrid_pep" \
    "hybrid_knn_pep=$CTXE/hybrid_knn_pep" "hybrid_chain_pep=$CTXE/hybrid_chain_pep"
geometry runs/geometry_chi_e100 "hybrid_chain_pep=$CHI/hybrid_chain_pep" \
    "hybrid_chain_pep_chi=$CHI/hybrid_chain_pep_chi" "hybrid_chain_pep_chi3=$CHI/hybrid_chain_pep_chi3"
for ds in test_2_3A test_3_4A; do      # premiere analyse geometrique (4 modeles)
    p=$(preds "$ds" "${BASE[@]}")
    # shellcheck disable=SC2086
    [ -n "$p" ] && python analyze_flow_geometry.py $p --out-dir "runs/geometry_${ds}" \
        > "runs/geometry_${ds}.txt" 2>&1
done
errors runs/analysis_flow_e100 0 "${BASE[@]}"
errors runs/analysis_flow_nco_e100 1 "${BASE[@]}" "hybrid_nco=$NCO/hybrid_nco" "backbone_nco=$NCO/backbone_nco"
errors runs/analysis_flow_context_e100 1 "hybride=$CTXE/hybride" "hybrid_chain_pep=$CTXE/hybrid_chain_pep" \
    "hybrid_knn_pep=$CTXE/hybrid_knn_pep" "hybrid_pep=$CTXE/hybrid_pep"
errors runs/analysis_flow_chi_e100 1 "hybrid_chain_pep=$CHI/hybrid_chain_pep" \
    "hybrid_chain_pep_chi=$CHI/hybrid_chain_pep_chi" "hybrid_chain_pep_chi3=$CHI/hybrid_chain_pep_chi3"
if [ $HAVE_DATA = 1 ] && [ -f "$CTX" ] && [ -d "$LMDB" ]; then
    python analyze_rotamers.py --atom14 "$ATOM14" --splits "$SPLITS" --ca-context "$CTX" \
        --lmdb-path "$LMDB" --out-dir runs/rotamer_diagnostics > runs/rotamer_diagnostics.txt 2>&1
    python analyze_rotamers.py --atom14 "$ATOM14" --splits "$SPLITS" --ca-context "$CTX" \
        --lmdb-path "$LMDB" --pred "hybrid_chain_pep=$CHI/hybrid_chain_pep" \
        --pred "hybrid_chain_pep_chi=$CHI/hybrid_chain_pep_chi" \
        --pred "hybrid_chain_pep_chi3=$CHI/hybrid_chain_pep_chi3" \
        --out-dir runs/rotamer_diagnostics_chi_e100 > runs/rotamer_diagnostics_chi_e100.txt 2>&1
else
    echo "  (saute : analyze_rotamers.py, donnees absentes)"
fi

echo "[$(date '+%F %T')] 4. resumes et graphes"
python summarize_seeds.py "$E100" runs/evaluation_flow_e100_seeds --ref joint \
    --out-dir runs/seeds_flow_e100 > runs/seeds_flow_e100.txt 2>&1
python summarize_flow_options.py > /dev/null
python plot_flow_options.py > /dev/null
if [ -f runs/rotamer_best_of_k/val_samples.npz ]; then
    python plot_rotamers_per_type.py --sets test_3_4A > /dev/null
    python plot_rotamers_per_type.py > /dev/null      # en dernier : le CSV complet
fi
echo "[$(date '+%F %T')] termine"
