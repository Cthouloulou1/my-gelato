# Flow matching : effet des options

RMSD moyen (A) sur chaque ensemble ; colonnes suivantes sur **test_3_4A**. Meilleur de chaque colonne en gras. ± : ecart-type entre seeds (RMSD, squelette, < 1 A) ; les autres colonnes viennent de la seed analysee.

| modele | seeds | RMSD val | RMSD 1-2 A | RMSD 2-3 A | RMSD 3-4 A | squelette | < 1 A | echecs | orientation | GLY N/C inv. | acides D | chi1 juste | clashes | err. C-N (A) | omega < 150 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *Ordre de generation (sans contexte)* | | | | | | | | | | | | | | | |
| joint | 3 | 0.546 ± 0.006 | 0.652 ± 0.003 | 1.193 ± 0.012 | 1.603 ± 0.012 | 1.222 ± 0.010 | 36.8 % ± 0.5 | 63.5 % | 41.4 % | 7.4 % | 0.8 % | 49.3 % | **0.9 %** | 1.016 | 42.2 % |
| atome | 1 | 0.578 | 0.701 | 1.355 | 1.762 | 1.339 | 34.6 % | 65.4 % | 39.6 % | 12.9 % | **0.0 %** | 54.7 % | 2.8 % | 1.126 | 46.6 % |
| backbone | 3 | 0.508 ± 0.003 | 0.618 ± 0.007 | 1.195 ± 0.001 | 1.643 ± 0.009 | 1.199 ± 0.005 | 37.4 % ± 0.1 | 62.5 % | 36.6 % | 9.4 % | 11.8 % | 53.3 % | 2.6 % | 0.984 | 39.8 % |
| hybride | 3 | 0.507 ± 0.002 | 0.607 ± 0.006 | 1.186 ± 0.012 | 1.628 ± 0.008 | 1.200 ± 0.006 | 37.8 % ± 0.1 | 62.3 % | 35.9 % | 9.7 % | 12.9 % | 52.9 % | 2.8 % | 0.988 | 39.6 % |
| backbone_nco | 1 | 0.528 | 0.632 | 1.239 | 1.686 | 1.225 | 37.1 % | 62.9 % | 37.2 % | 9.5 % | **0.0 %** | 57.3 % | 2.6 % | 1.009 | 39.7 % |
| hybrid_nco | 1 | 0.511 | 0.628 | 1.244 | 1.697 | 1.222 | 37.3 % | 62.7 % | 37.8 % | 9.6 % | **0.0 %** | 55.9 % | 2.1 % | 0.990 | 40.1 % |
| *Contexte C-alpha et loss peptidique* | | | | | | | | | | | | | | | |
| hybrid_pep | 1 | 0.503 | 0.611 | 1.179 | 1.617 | 1.188 | 38.4 % | 61.6 % | 35.1 % | 10.0 % | 11.6 % | 52.6 % | 2.0 % | 0.961 | 39.2 % |
| hybrid_knn_pep | 1 | 0.445 | 0.518 | 0.793 | 1.027 | 0.499 | 60.8 % | 39.2 % | 5.6 % | 7.8 % | 2.5 % | 68.1 % | 1.1 % | 0.261 | 10.5 % |
| hybrid_chain_pep | 1 | **0.432** | **0.504** | **0.767** | 0.924 | **0.388** | 63.7 % | 36.3 % | **4.2 %** | **0.0 %** | 0.6 % | **70.0 %** | 2.2 % | **0.067** | **4.2 %** |
| hybrid_chain_pep_chi | 1 | 0.452 | 0.523 | 0.775 | **0.921** | 0.389 | **64.3 %** | **35.7 %** | **4.2 %** | **0.0 %** | 0.6 % | 69.6 % | 1.5 % | 0.069 | 4.4 % |
| hybrid_chain_pep_chi3 | 1 | 0.477 | 0.546 | 0.801 | 0.947 | 0.417 | 62.9 % | 37.1 % | 4.8 % | **0.0 %** | 0.5 % | 69.1 % | 1.4 % | 0.083 | 5.4 % |

Sources : runs/evaluation_flow_chi_e100/summary.csv, runs/evaluation_flow_context_e100/summary.csv, runs/evaluation_flow_e100/summary.csv, runs/evaluation_flow_nco_e100/summary.csv, runs/seeds_flow_e100/seeds_summary.csv, runs/analysis_flow_chi_e100, runs/analysis_flow_context_e100, runs/analysis_flow_e100, runs/analysis_flow_nco_e100, runs/geometry_chi_e100, runs/geometry_context_e100, runs/geometry_nco_e100
