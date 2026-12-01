# my-gelato — classification d'acides aminés dans des cartes cryo-EM

Cubes de densité (20³ voxels à 1 Å) centrés sur chaque Cα → classe du résidu (20 AA + OTHER).
Deux modèles : un réseau **équivariant SO(3)** (e3nn, nuage de points) et un **CNN 3D baseline**.

## Fichiers

| Fichier | Rôle |
|---|---|
| `download_datasets.py` | Sélectionne et télécharge (PDB `.cif` + carte EMDB) le train/val et les 3 tests par résolution, écrit `splits.json` |
| `download_cryoem_pdb_subset.py` | Ancien script de téléchargement (sous-ensemble ≤ 3 Å, sans split) |
| `extract_ca_density_lmdb.py` | Extrait un cube de densité autour de chaque Cα, filtre sur la densité locale, stocke en LMDB |
| `preprocess_lmdb.py` | Rééchantillonnage à espacement commun + z-score local par cube |
| `train_equivariant_cnn.py` | Entraîne le classifieur équivariant SO(3) (e3nn, nuage des voxels les plus denses) |
| `train_cnn_baseline.py` | Entraîne le CNN 3D baseline sur les cubes (augmentation `none` / `octahedral` / `continuous`) |
| `train_utils.py` | Commun aux deux : split par `pdb_id`, poids de classes, métriques, courbes, matrice de confusion, ROC |
| `evaluate_models.py` | Évalue un ou plusieurs checkpoints sur les tests, avec un tableau et une figure de comparaison |
| `extract_atom14.py` | Ajoute à chaque échantillon du LMDB les positions des atomes lourds du résidu (format atom14, relatives au Cα) dans un `.npz` |
| `flow_common.py` | Flow matching : tables atom14, liaisons, données, rotations conjointes densité/atomes, métriques (RMSD, liaisons), export PDB |
| `flow_models.py` | Réseaux de champ de vitesse : CNN 3D + transformer, et équivariant e3nn |
| `train_flow.py` | Entraîne le flow matching des positions atomiques (`--model cnn` ou `equivariant`) |
| `evaluate_flow.py` | Évalue les modèles de flow sur les tests (RMSD par résolution et par type d'AA, PDB) |
| `merge_evaluations.py` | Regroupe plusieurs dossiers d'évaluation en une comparaison (tables par métrique, Markdown, figure), sans relancer d'inférence |
| `analyze_flow_errors.py` | Analyse des erreurs de flow : erreur par rang de placement, sens de la chaîne (N/C inversés), exposure bias, à partir des `*_predictions.npz` |
| `extract_ca_context.py` | Contexte des Cα voisins de chaque résidu (i−1/i+1, ou les plus proches sans ordre) et vrais atomes du squelette voisin, lus dans les `.cif` |
| `run_flow_nco.sh` | Entraîne les variantes `_nco` (bloc N, C, O puis CB), les évalue et les compare aux modèles e100 |
| `run_flow_context.sh` | Entraîne les variantes hybrides avec Cα voisins et loss sur la liaison peptidique, puis évalue et analyse |
| `run_flow_chi.sh` | Ajoute la loss sur les angles χ (`--chi-weight`) au meilleur modèle (`hybrid_chain_pep`), l'évalue avec la référence et lance toutes les analyses (géométrie, erreurs, rotamères, tableau récapitulatif) |
| `rescore_predictions.py` | Recalcule les métriques de toutes les prédictions de flow sauvegardées (sans inférence) et met à jour les `summary.csv` et figures |
| `run_rescore.sh` | Réévaluation complète sans inférence : métriques, best-of-K, analyses géométriques, d'erreurs et de rotamères, résumés et graphes |
| `analyze_flow_geometry.py` | Nature des erreurs (sens de chaîne, orientation du squelette, rotamère χ1–χ4, décalage) et chimie (liaisons, angles, chiralité, planéité des cycles, contacts), à partir des `*_predictions.npz` |
| `make_chimerax_view.py` | Session ChimeraX d'une portion de protéine : vraie structure, résidus reconstruits par chaque modèle et carte de densité, à partir des prédictions sauvegardées |
| `make_error_examples.py` | Sessions ChimeraX d'exemples typiques de chaque type d'erreur (sens de chaîne, orientation, rotamère, décalage), avec la densité et la comparaison à un second modèle |
| `summarize_flow_options.py` | Tableau récapitulatif de tous les modèles de flow (RMSD par résolution, squelette, échecs, orientation, GLY inversés, acides aminés D, χ1, clashes, liaison C–N), à partir des sorties des scripts d'évaluation et d'analyse |
| `plot_flow_options.py` | Barres horizontales (en anglais) du tableau de `summarize_flow_options.py`, pour les présentations |
| `analyze_rotamers.py` | Diagnostic des rotamères : référence bibliothèque de rotamères (train, par type et par φ/ψ), χ1 juste selon la densité de la vraie chaîne latérale, erreurs « rabattues » sur la bibliothèque |
| `sample_rotamers.py` | Best-of-K : K échantillons par résidu, borne oracle, sélection par la densité ou par consensus |
| `summarize_seeds.py` | Résumé multi-seeds des évaluations de flow : moyenne ± écart-type, écart à une référence, figures avec barres d'erreur |
| `run_flow_e100.sh` / `run_flow_seeds.sh` | Enchaînent les entraînements des variantes de flow (100 epochs ; seeds supplémentaires), l'évaluation et l'analyse |
| `replot_reports.py` | Régénère confusion / ROC / AUC par classe à partir des `*_predictions.npz`, sans relancer d'inférence |
| `test_model.py` | Évaluation simple d'un checkpoint équivariant sur un JSON `{"test": [...]}` |
| `diagnostics.py` | Diagnostics : surapprentissage d'un petit lot, baselines simples, hétérogénéité entre cartes, métadonnées |
| `fetch_emdb_resolution.py` | Récupère la résolution EMDB des cartes présentes dans un LMDB |
| `best_model.pt`, `emdb_resolution.csv`, `extraction.log` | Artefacts d'une précédente expérience |

## Workflow

```bash
pip install requests gemmi numpy scipy lmdb torch e3nn scikit-learn matplotlib tqdm
```

### 1. Téléchargement des jeux de données

```bash
python download_datasets.py --output-dir /data/eyerly/pdb_cryoem_splits
```

| Ensemble    | Entrées | Résolution (carte EMDB) |
|-------------|---------|-------------------------|
| train + val | 100 (85 + 15) | ≤ 2.0 Å |
| `test_1_2A` | 20 | 1.0 < r ≤ 2.0 Å |
| `test_2_3A` | 20 | 2.0 < r ≤ 3.0 Å |
| `test_3_4A` | 20 | 3.0 < r ≤ 4.0 Å |

Filtres : EM + carte EMDB liée, ≥ 1 protéine, ≤ 3000 résidus (`--max-residues`),
carte ≤ 1 Go compressée (`--max-map-mb`), pas de modèle CA-only. Tirage aléatoire (`--seed`),
PDB IDs disjoints entre ensembles (pas de filtre de redondance de séquence).
`--dry-run` fait la sélection sans télécharger. Sorties : `splits.json`, `manifest.csv`,
`test_*.json`, `emdb_resolution.csv`, `rejected.json`.

### 2. Extraction et prétraitement (un seul LMDB pour tous les ensembles)

```bash
python extract_ca_density_lmdb.py --input-dir /data/eyerly/pdb_cryoem_splits \
    --lmdb-path /data/eyerly/splits_raw.lmdb
```

```bash
python preprocess_lmdb.py --input-lmdb /data/eyerly/splits_raw.lmdb \
    --output-lmdb /data/eyerly/splits_preprocessed.lmdb
```

### 3. Entraînement

```bash
python train_equivariant_cnn.py --lmdb-path /data/eyerly/splits_preprocessed.lmdb \
    --split-file /data/eyerly/pdb_cryoem_splits/splits.json --out-dir runs/equivariant
```

```bash
python train_cnn_baseline.py --lmdb-path /data/eyerly/splits_preprocessed.lmdb \
    --split-file /data/eyerly/pdb_cryoem_splits/splits.json \
    --augment continuous --out-dir runs/cnn_continuous
```

`--augment` : `none`, `octahedral` (24 rotations exactes du cube) ou `continuous`
(rotation SO(3) quelconque, interpolation trilinéaire). Un masque sphérique est appliqué
par défaut (`--no-spherical-mask` pour le désactiver).

Sorties de chaque entraînement (`--out-dir`) :

- `history.csv`, `history.json` : par epoch, train et val : loss, accuracy, top-3,
  precision / recall / F1 macro, ROC AUC macro et micro ;
- `training_curves.png` : courbes correspondantes, mises à jour à chaque epoch ;
- `best_model.pt` : meilleur checkpoint (macro-F1 val) ;
- `val_best_confusion.{csv,png}`, `val_best_roc.png`, `val_best_auc_per_class.png`,
  `val_best_pr.png`, `val_best_ap_per_class.png` (precision-recall),
  `val_best_metrics.json`, `val_best_classification_report.txt`, `val_best_predictions.npz`.

### 4. Évaluation sur les 3 tests

```bash
python evaluate_models.py --lmdb-path /data/eyerly/splits_preprocessed.lmdb \
    --splits /data/eyerly/pdb_cryoem_splits/splits.json \
    --model equivariant=runs/equivariant/best_model.pt \
    --model cnn_continuous=runs/cnn_continuous/best_model.pt \
    --include-val --out-dir runs/evaluation
```

Pour chaque modèle et chaque ensemble : matrice de confusion, ROC, AUC par classe et métriques.
S'y ajoutent `summary.csv` et `comparison.png` (accuracy / F1 / AUC par modèle et par résolution).

Pour comparer des modèles évalués à des moments différents (plusieurs dossiers), sans rien
recalculer :

```bash
python merge_evaluations.py runs/evaluation runs/evaluation_v2 runs/evaluation_equi \
    --rename cnn_continuous=cnn_e50 --rename equivariant=equi_origine --out-dir runs/evaluation_all
```

Un même modèle présent dans deux dossiers n'est gardé qu'une fois. Sorties : `summary.csv`,
`table_<métrique>.csv` (modèles en lignes, ensembles en colonnes), `summary.md`, `comparison.png`.
Fonctionne aussi avec les dossiers de `evaluate_flow.py`.

**Courbes precision-recall** (`*_pr.png`, `*_ap_per_class.png`, métriques `ap_macro`, `ap_micro`) :
avec 21 classes, chaque classe « contre le reste » a beaucoup plus de négatifs que de positifs, ce
qui rend la ROC flatteuse (le taux de faux positifs est dilué par tous les négatifs). La courbe
precision-recall mesure la précision des résidus annoncés pour une classe et y est plus sensible.
L'average precision (AP) en est l'aire ; le niveau du hasard est la fréquence de la classe
(environ 0.05). Pour l'ajouter à des évaluations existantes sans relancer d'inférence :
`python replot_reports.py runs`.

Convention : les moyennes macro (precision, recall, F1, AUC) portent sur les classes
présentes dans la vérité terrain de l'ensemble évalué.

## Prédiction des positions atomiques (flow matching)

À partir du cube de densité centré sur un Cα connu et du type d'acide aminé connu, on génère
les positions de tous les atomes lourds du résidu (backbone N, C, O et chaîne latérale, format
atom14, relatives au Cα).

- **Flow matching** (interpolation linéaire) : y_t = (1−t)·bruit + t·structure, le réseau prédit
  la vitesse v ≈ structure − bruit. La génération intègre l'ODE de t = 0 à 1 (Euler).
- **Contraintes chimiques** : une loss géométrique pénalise l'écart des distances 1-2 (liaisons) et
  1-3 (angles) de la structure finale estimée x̂₁ = y_t + (1−t)·v (`--geom-weight`, 0 pour la
  désactiver). Les réseaux reçoivent aussi la topologie des liaisons : biais d'attention pour le
  transformer, arêtes typées pour le modèle e3nn.
- **Réseaux** : `cnn` (CNN 3D + transformer, rotations aléatoires conjointes densité + atomes) ou
  `equivariant` (e3nn, SE(3)-équivariant par construction).

### 1. Coordonnées des atomes (une fois, à partir du LMDB et des `.cif` existants)

```bash
python extract_atom14.py --lmdb-path /data/eyerly/splits_preprocessed.lmdb \
    --cif-dir /data/eyerly/pdb_cryoem_splits --out /data/eyerly/splits_atom14.npz
```

### 2. Entraînement

```bash
python train_flow.py --model cnn --lmdb-path /data/eyerly/splits_preprocessed.lmdb \
    --atom14 /data/eyerly/splits_atom14.npz \
    --split-file /data/eyerly/pdb_cryoem_splits/splits.json --epochs 30 --out-dir runs/flow_cnn
```

```bash
python train_flow.py --model equivariant --lmdb-path /data/eyerly/splits_preprocessed.lmdb \
    --atom14 /data/eyerly/splits_atom14.npz --batch-size 16 \
    --split-file /data/eyerly/pdb_cryoem_splits/splits.json --epochs 30 --out-dir runs/flow_equivariant
```

Par epoch : loss train/val (flow + géométrie) et, sur 2048 résidus val générés, RMSD tous atomes,
backbone, chaîne latérale, fraction < 1 Å et erreur sur les liaisons (`history.csv`,
`training_curves.png`). Meilleur checkpoint : RMSD val le plus bas.

**Mode « un atome à la fois »** (`--autoregressive`, réseau `cnn` uniquement) : au lieu de
générer tous les atomes ensemble, on les place un par un dans l'ordre d'un parcours des liaisons
depuis le Cα (N, C, CB, puis O, CG, CD…). Chaque atome a son propre flow, conditionné sur les
atomes déjà placés.

- Bruit de départ centré sur l'atome parent déjà placé (`--ar-noise-center parent`, par défaut,
  écart-type `--ar-sigma` = 1.5 Å, une longueur de liaison) ou sur le Cα (`ca`).
- Entraînement des 13 flows en parallèle avec les vrais atomes précédents. Pour limiter
  l'accumulation d'erreurs à la génération, `--ar-context-noise 0.1` bruite ces atomes (en Å).
- Génération environ 13 fois plus d'appels au réseau que le mode joint.

```bash
python train_flow.py --model cnn --autoregressive --lmdb-path /data/eyerly/splits_preprocessed.lmdb \
    --atom14 /data/eyerly/splits_atom14.npz \
    --split-file /data/eyerly/pdb_cryoem_splits/splits.json --epochs 30 --out-dir runs/flow_cnn_ar
```

**Mode hybride, par blocs** (`--ar-groups`, implique `--autoregressive`) : certains atomes sont
placés ensemble, dans un même flow joint (même temps t, les atomes du bloc se voient), et les blocs
les uns après les autres.

| `--ar-groups` | Blocs (exemple TYR) |
|---|---|
| `atom` (défaut) | N · C · CB · O · CG · CD1 · CD2 · CE1 · CE2 · CZ · OH (un atome par bloc) |
| `backbone` | {N, C, O, CB} · CG · CD1 · … · OH |
| `hybrid` | {N, C, O, CB} · {CG, CD1, CD2, CE1, CE2, CZ} · OH |
| `backbone_nco` | {N, C, O} · CB · CG · CD1 · … · OH |
| `hybrid_nco` | {N, C, O} · CB · {CG, CD1, CD2, CE1, CE2, CZ} · OH |

Cycles placés d'un coup en mode `hybrid` : benzène de PHE/TYR, imidazole de HIS (azotes compris),
indole entier de TRP, CG + CD de PRO. Le bruit de départ d'un atome est centré sur l'atome déjà
placé le plus proche dans l'arbre des liaisons (Cα pour le bloc backbone, CB pour un cycle).
Motivation : en mode `atom`, N est placé seul en premier, avant que rien d'autre ne soit décidé, et
le sens de la chaîne de la glycine (sans CB, densité presque symétrique entre N et C) est inversé
deux fois plus souvent qu'en mode joint ; fermer un cycle atome par atome propage l'erreur
d'orientation du début du cycle. `backbone` seul permet de mesurer l'apport de chaque idée.

Les variantes `_nco` placent le CB après N et C, seul, comme en mode `atom`. Dans le même bloc que N et
C, le CB peut converger vers l'image miroir quand la densité est floue : le Cα est alors inversé
(acide aminé D), jusqu'à 12 % des résidus à 3–4 Å avec `backbone` / `hybrid`, contre 0 % en mode
`atom` (`analyze_flow_geometry.py`). `bash run_flow_nco.sh` entraîne `hybrid_nco` et `backbone_nco`,
les évalue et les compare aux modèles e100.

```bash
python train_flow.py --model cnn --ar-groups hybrid --lmdb-path /data/eyerly/splits_preprocessed.lmdb \
    --atom14 /data/eyerly/splits_atom14.npz \
    --split-file /data/eyerly/pdb_cryoem_splits/splits.json --epochs 30   # -> runs/flow_cnn_ar_hybrid
```

### 3. Évaluation

```bash
python evaluate_flow.py --lmdb-path /data/eyerly/splits_preprocessed.lmdb \
    --atom14 /data/eyerly/splits_atom14.npz --splits /data/eyerly/pdb_cryoem_splits/splits.json \
    --model flow_cnn=runs/flow_cnn/best_model.pt \
    --model flow_equi=runs/flow_equivariant/best_model.pt \
    --model flow_cnn_ar=runs/flow_cnn_ar/best_model.pt \
    --model flow_cnn_hybrid=runs/flow_cnn_ar_hybrid/best_model.pt \
    --sample-steps 50 --include-val --write-pdb --out-dir runs/evaluation_flow
```

Sorties par modèle et ensemble : métriques, RMSD par type d'AA (CSV + PNG), courbe cumulative des
RMSD, et avec `--write-pdb` un fichier `<PDB>_pred.pdb` et `<PDB>_true.pdb` par entrée à ouvrir avec
la carte dans ChimeraX. RMSD : atomes lourds hors Cα ; pour ASP, GLU, PHE, TYR, VAL, LEU et ARG, la meilleure des
deux numérotations des atomes symétriques est retenue (VAL CG1/CG2, LEU CD1/CD2 et ARG NH1/NH2 : mêmes
positions des atomes lourds, seuls les noms changent).

Nature des erreurs et chimie, sans inférence : précision des rotamères (χ juste à ±40°, χ1 par type
d'acide aminé), classement des résidus à RMSD > 1 Å en sens de chaîne / orientation du squelette
(> 30°) / rotamère / décalage, et mesures chimiques (écart des longueurs et des angles de liaison,
Cα inversés = acides aminés D, planéité des cycles, contacts trop proches) :

```bash
python analyze_flow_geometry.py --pred joint=runs/evaluation_flow_e100/joint/val_predictions.npz \
    --pred hybride=runs/evaluation_flow_e100/hybride/val_predictions.npz --out-dir runs/geometry_val
```

Visualisation dans ChimeraX, sans relancer d'inférence : pour une entrée d'un ensemble, une portion
de résidus consécutifs (`--window 12`) avec la vraie structure (gris, plus épaisse), les résidus
reconstruits par chaque modèle (une couleur par modèle), la carte EMDB en maillage autour de la
portion et les étiquettes (ces trois derniers avec `--details`, sinon en commentaire dans
`view.cxc`). Le B-factor des modèles prédits contient le RMSD du résidu, pour les
colorer par erreur. Portion choisie par `--pick median` (représentative, défaut), `best`, `worst`,
`aromatic` (la plus riche en cycles), ou imposée par `--residues A:50-61` ; `--list` affiche les
entrées avec leur RMSD par modèle.

```bash
python make_chimerax_view.py --atom14 /data/eyerly/splits_atom14.npz \
    --splits /data/eyerly/pdb_cryoem_splits/splits.json \
    --eval-dir runs/evaluation_flow_e100 --set test_1_2A --pick aromatic
chimerax runs/chimerax/test_1_2A_<PDB>_<chaine><debut>-<fin>/view.cxc
```

**Tableau récapitulatif** (`summarize_flow_options.py`). Rassemble, sans rien recalculer, les
`summary.csv` de `evaluate_flow.py` (moyenne ± écart-type des seeds via `seeds_summary.csv`) et les
CSV de `analyze_flow_errors.py` et `analyze_flow_geometry.py` en un tableau, un modèle par ligne ;
colonnes détaillées sur `--set` (défaut `test_3_4A`). Écrit `runs/flow_options_summary.csv` et `.md`.

```bash
python summarize_flow_options.py                 # ou --set test_2_3A --out runs/flow_options_2_3A
```

`plot_flow_options.py` en tire des barres horizontales (étiquettes en anglais, couleur par famille
d'options, barres d'erreur = écart-type des seeds) dans `runs/flow_options_plots/` :
`rmsd_by_resolution.png`, `details_<set>.png`, `failure_causes_<set>.png` (résidus ratés empilés par cause) et un fichier par panneau dans `single/`.

**Diagnostic des rotamères.** `analyze_rotamers.py` (CPU, sans inférence) compare les modèles à une
bibliothèque de rotamères construite sur le train (rotamère le plus fréquent par type, puis par type
et case (φ, ψ) du vrai squelette), mesure le χ1 juste selon la densité aux vrais atomes de la chaîne
latérale (quintiles du score z) et, pour les χ1 faux, la part « comme la bibliothèque » et la part où
la carte est plus dense sur la chaîne latérale prédite que sur la vraie. `sample_rotamers.py` (GPU)
génère K échantillons par résidu et compare l'échantillon 0, l'oracle (le meilleur des K), le choix
par la densité et le consensus ; les choix « densité » et « consensus » sont écrits au format de
`evaluate_flow.py`.

```bash
python analyze_rotamers.py --atom14 /data/eyerly/splits_atom14.npz \
    --splits /data/eyerly/pdb_cryoem_splits/splits.json \
    --ca-context /data/eyerly/splits_ca_context.npz --lmdb-path /data/eyerly/splits_preprocessed.lmdb
python sample_rotamers.py --lmdb-path /data/eyerly/splits_preprocessed.lmdb \
    --atom14 /data/eyerly/splits_atom14.npz --splits /data/eyerly/pdb_cryoem_splits/splits.json \
    --model hybrid_chain_pep=runs/flow_hybrid_chain_pep_e100/best_model.pt \
    --ca-context-file /data/eyerly/splits_ca_context.npz --k 8
```

**Loss sur les angles χ** (`--chi-weight`, réseau `cnn`). La loss géométrique ne contrôle que les
distances 1-2 et 1-3 ; une distance 1-4 ne distingue pas g+ de g−. On ajoute
`1 − cos(χ̂ − χ_vrai)` (`1 − cos 2Δ` pour ASP χ2, GLU χ3, PHE χ2, TYR χ2) sur les angles χ1–χ4 de
l'estimation `x̂₁`, pondérée par t ; en mode autorégressif, les atomes des blocs précédents sont pris
à leur position déjà placée. `loss_chi` est suivie à chaque epoch, même avec un poids 0. Suffixe du
dossier par défaut : `_chi`. `bash run_flow_chi.sh` entraîne `hybrid_chain_pep_chi` (`WEIGHTS="1 3"`
pour deux poids en parallèle), l'évalue avec `hybrid_chain_pep` et lance toutes les analyses.

**Réévaluation sans inférence.** Après un changement de l'évaluation (par exemple les atomes
symétriques de `flow_common._SYM_SWAPS`), `bash run_rescore.sh` recalcule tout à partir des
prédictions sauvegardées : `rescore_predictions.py` (RMSD de chaque `*_predictions.npz`,
`summary.csv`, figures), `sample_rotamers.py --rescore` (best-of-K à partir des échantillons), puis
toutes les analyses et résumés. Les étapes qui lisent les données (`analyze_flow_errors.py` section 4,
`analyze_rotamers.py`) sont sautées si `/data/eyerly` est absent. Dans `analyze_flow_geometry.py`,
la colonne `complet*` compte le rotamère juste en tolérant les retournements de 180° que la densité ne
distingue pas (ASN χ2, GLN χ3 : amide O/N ; HIS χ2 : cycle).

**Un exemple par type d'erreur** (`make_error_examples.py`). Le premier `--pred` classe les erreurs ;
pour chaque type, `--n` résidus typiques (RMSD proche de la médiane du type, chaîne latérale lisible,
entrées différentes ; orientation tournée de 45 à 120°, rotamère avec un χ faux de plus de 90° sur un
bon squelette). Chaque dossier contient la vraie structure du résidu (gris épais) et de ses voisins
(±`--flank`, gris fin) et le résidu prédit par chaque modèle (bleu, orange…). `--details` ajoute les
couleurs N/O, la carte, les étiquettes N/C/CB, la distance de l'atome le plus faux et une légende
(sinon en commentaire dans `view.cxc`) ; `exemples.csv` résume les mesures.

```bash
python make_error_examples.py --atom14 /data/eyerly/splits_atom14.npz \
    --splits /data/eyerly/pdb_cryoem_splits/splits.json --set test_2_3A \
    --pred hybride=runs/evaluation_flow_context_e100/hybride \
    --pred hybrid_chain_pep=runs/evaluation_flow_context_e100/hybrid_chain_pep
chimerax runs/chimerax_erreurs/test_2_3A/2_orientation_1_*/view.cxc
```

**Cα voisins et liaison peptidique** (réseau `cnn`). Le squelette d'un résidu dépend surtout de ses
voisins : C(i), O(i) et N(i+1) sont dans le plan peptidique entre Cα(i) et Cα(i+1), et la liaison
C(i)–N(i+1) mesure 1,33 Å. Chaque résidu étant prédit séparément, rien ne l'imposait jusqu'ici.

- `--ca-context chain` : Cα de i−1 et i+1 en entrée (trace ordonnée connue, hypothèse optimiste).
- `--ca-context knn` : les Cα les plus proches (16 au plus, ≤ 10 Å, toutes chaînes), sans ordre
  (Cα détectés sans chaînage, hypothèse réaliste).
- `--pep-weight 1` : loss sur les distances entre le N, C, O estimés du résidu et les vrais atomes du
  squelette des voisins (liaison C–N et distances 1-3 à travers elle).

Les Cα voisins deviennent des jetons du transformer : les atomes les voient, eux ne voient pas les
atomes (le mode autorégressif reste causal). Le contexte vient de `extract_ca_context.py`, qui relit
les `.cif` (tous les résidus, y compris ceux absents de `atom14.npz`) :

```bash
python extract_ca_context.py --atom14 /data/eyerly/splits_atom14.npz \
    --cif-dir /data/eyerly/pdb_cryoem_splits --out /data/eyerly/splits_ca_context.npz
python train_flow.py --model cnn --ar-groups hybrid --ca-context chain --pep-weight 1 \
    --ca-context-file /data/eyerly/splits_ca_context.npz --lmdb-path ... --atom14 ... --split-file ...
```

`bash run_flow_context.sh` fait tout : extraction, trois variantes hybrides (pep seule, `chain`,
`knn`) sur 100 epochs, évaluation avec la référence hybride et analyse. Le diagnostic de la liaison
peptidique entre résidus consécutifs s'obtient avec `analyze_flow_errors.py --atom14 ... --splits ...
--set val`.

Plusieurs seeds : `bash run_flow_seeds.sh` entraîne les seeds 1 et 2 (`SEEDS="1 2"`) du joint, du
backbone et de l'hybride, en plus du seed 42 de `run_flow_e100.sh`, les évalue, puis résume tout en
moyenne ± écart-type (`runs/seeds_flow_e100/` : `seeds_summary.md`, `seeds_comparison.png`,
`seeds_per_restype_<ensemble>.png`). Le résumé seul :

```bash
python summarize_seeds.py runs/evaluation_flow_e100 runs/evaluation_flow_e100_seeds \
    --ref joint --out-dir runs/seeds_flow_e100
```

Les modèles d'une même variante sont regroupés par leur nom sans le suffixe `_s<seed>`.

Analyse fine (sans inférence) à partir des prédictions sauvegardées : erreur par rang de placement
(même ordre pour tous les modèles : N, C, CB, O, CG…), avec l'erreur « locale » du vecteur
parent → atome ; fraction de résidus dont N et C sont inversés (GLY à part) ; erreur locale selon
l'erreur du parent, pour détecter un exposure bias.

```bash
python analyze_flow_errors.py \
    --pred joint=runs/evaluation_flow/flow_cnn/test_1_2A_predictions.npz \
    --pred atome=runs/evaluation_flow/flow_cnn_ar/test_1_2A_predictions.npz \
    --pred hybride=runs/evaluation_flow/flow_cnn_hybrid/test_1_2A_predictions.npz \
    --out-dir runs/analysis_test_1_2A
```
