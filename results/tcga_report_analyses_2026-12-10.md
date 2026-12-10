# Analyses complémentaires (2026-12-10)

## Incertitude (sonde linéaire, test)

| Modèle | Tâche | erreurs / n | AUROC u | AUROC softmax | AUPRC u | AUPRC softmax | AUPRC hasard | AUROC intra-classe u (nb classes) |
|---|---|---|---|---|---|---|---|---|
| hysp | cancer_type | 55 / 1328 | 0.516 | 0.915 | 0.041 | 0.298 | 0.041 | 0.524 (8) |
| hysp | subtype | 139 / 748 | 0.530 | 0.814 | 0.199 | 0.462 | 0.186 | 0.474 (18) |
| euclid | cancer_type | 58 / 1328 | 0.536 | 0.912 | 0.046 | 0.370 | 0.044 | 0.565 (8) |
| euclid | subtype | 139 / 748 | 0.519 | 0.799 | 0.196 | 0.477 | 0.186 | 0.528 (19) |
| nofix | cancer_type | 118 / 1328 | 0.501 | 0.899 | 0.087 | 0.472 | 0.089 | 0.507 (15) |
| nofix | subtype | 219 / 748 | 0.499 | 0.774 | 0.289 | 0.584 | 0.293 | 0.488 (27) |

## Hétérogénéité des classes vs incertitude moyenne (types de cancer)

- hysp : rho de Spearman = 0.268 (p = 0.267, 19 classes)
- euclid : rho de Spearman = 0.318 (p = 0.185, 19 classes)

## Hiérarchie type -> sous-type (test sous-types)

| Espace | P(d sous-type < d même cancer) | P(d même cancer < d autre cancer) | d_A/d_C | d_B/d_C |
|---|---|---|---|---|
| genes (euclidien, 5000 gènes) | 0.704 | 0.946 | 0.635 | 0.707 |
| hysp: encodeur h (euclidien) | 0.674 | 0.915 | 0.533 | 0.626 |
| hysp: cible exp0(0,05 k) (Poincaré) | 0.669 | 0.898 | 0.559 | 0.641 |
| euclid: encodeur h (euclidien) | 0.674 | 0.942 | 0.460 | 0.547 |
| euclid: cible exp0(0,05 k) (Poincaré) | 0.668 | 0.934 | 0.447 | 0.525 |
| nofix: encodeur h (euclidien) | 0.650 | 0.864 | 0.394 | 0.504 |

## Qualité de représentation (encodeur gelé, test)

| Tâche | Espace | k-NN (k=10) % | silhouette |
|---|---|---|---|
| cancer_type | gènes | 95.26 | 0.1511 |
| cancer_type | hysp | 92.92 | 0.1768 |
| cancer_type | euclid | 92.55 | 0.2281 |
| cancer_type | nofix | 80.35 | 0.084 |
| subtype | gènes | 76.6 | 0.0318 |
| subtype | hysp | 71.79 | 0.0197 |
| subtype | euclid | 72.33 | 0.0201 |
| subtype | nofix | 62.57 | -0.0502 |

## Mécanisme self-paced (lot de 512, perte de Poincaré)

- hysp_ep100 : spearman(|grad_q|, r_target) = 0.983, spearman(|grad_q|, distance) = 0.693, r_target_mean = 0.476, r_target_std = 0.122
- hysp_ep200 : spearman(|grad_q|, r_target) = 0.974, spearman(|grad_q|, distance) = 0.672, r_target_mean = 0.293, r_target_std = 0.092
- hysp_scale01_ep100 : spearman(|grad_q|, r_target) = 0.967, spearman(|grad_q|, distance) = 0.733, r_target_mean = 0.757, r_target_std = 0.076
- hysp_scale01_ep200 : spearman(|grad_q|, r_target) = 0.974, spearman(|grad_q|, distance) = 0.706, r_target_mean = 0.489, r_target_std = 0.093

## Différences appariées à 1 % (test, points de pourcentage)

### cancer_type
- hysp_semi − euclid_semi : exactitude [0.3, -1.2, -0.83] (moy. -0.58), F1×100 [0.17, -1.11, -0.86] (moy. -0.6), A meilleur sur 1/3
- hysp_linear − euclid_linear : exactitude [-0.38, -1.89, -0.9] (moy. -1.06), F1×100 [-0.59, -1.36, -1.05] (moy. -1.0), A meilleur sur 0/3
- hysp_semi − logreg : exactitude [-3.92, -3.61, -3.69] (moy. -3.74), F1×100 [-4.1, -3.63, -3.23] (moy. -3.65), A meilleur sur 0/3
- hysp_semi − mlp_supervised_scratch : exactitude [-2.64, -1.65, -2.18] (moy. -2.16), F1×100 [-1.97, -1.5, -1.92] (moy. -1.8), A meilleur sur 0/3
- euclid_semi − logreg : exactitude [-4.22, -2.41, -2.86] (moy. -3.16), F1×100 [-4.27, -2.52, -2.37] (moy. -3.05), A meilleur sur 0/3
- hysp_semi − nofix_semi : exactitude [14.53, 17.17, 10.92] (moy. 14.21), F1×100 [15.18, 17.09, 11.33] (moy. 14.53), A meilleur sur 3/3
- hysp_scarf06_semi − hysp_semi : exactitude [-0.22, 2.25, 1.43] (moy. 1.15), F1×100 [-0.85, 1.96, 1.26] (moy. 0.79), A meilleur sur 2/3
- hysp_scale01_semi − hysp_semi : exactitude [-0.22, 1.2, -0.23] (moy. 0.25), F1×100 [-0.47, 0.85, -0.25] (moy. 0.04), A meilleur sur 1/3
- hysp_noscarf_semi − hysp_semi : exactitude [-0.45, 0.9, 0.75] (moy. 0.4), F1×100 [-0.37, -0.99, 0.44] (moy. -0.31), A meilleur sur 2/3
- hysp_auglight_semi − hysp_semi : exactitude [-1.35, 0.22, 0.0] (moy. -0.38), F1×100 [-1.76, -0.01, -0.37] (moy. -0.71), A meilleur sur 1/3
- hysp_linear − hysp_semi : exactitude [-0.83, -0.16, -0.3] (moy. -0.43), F1×100 [-0.95, -0.05, -0.4] (moy. -0.47), A meilleur sur 0/3
### subtype
- hysp_semi − euclid_semi : exactitude [-2.14, 0.14, -2.14] (moy. -1.38), F1×100 [-0.69, 2.03, 0.25] (moy. 0.53), A meilleur sur 1/3
- hysp_linear − euclid_linear : exactitude [-0.8, -0.13, -1.47] (moy. -0.8), F1×100 [-0.38, 1.7, -0.57] (moy. 0.25), A meilleur sur 0/3
- hysp_semi − logreg : exactitude [-9.49, -10.16, -5.61] (moy. -8.42), F1×100 [-4.86, -8.43, -2.48] (moy. -5.26), A meilleur sur 0/3
- hysp_semi − mlp_supervised_scratch : exactitude [-7.22, -4.81, -3.74] (moy. -5.26), F1×100 [-4.32, -3.24, -2.11] (moy. -3.22), A meilleur sur 0/3
- euclid_semi − logreg : exactitude [-7.35, -10.3, -3.47] (moy. -7.04), F1×100 [-4.17, -10.46, -2.73] (moy. -5.79), A meilleur sur 0/3
- hysp_semi − nofix_semi : exactitude [0.8, 3.21, 3.21] (moy. 2.41), F1×100 [5.97, 9.59, 5.39] (moy. 6.98), A meilleur sur 3/3
- hysp_scarf06_semi − hysp_semi : exactitude [0.94, 1.33, 2.14] (moy. 1.47), F1×100 [0.81, -1.38, 0.19] (moy. -0.13), A meilleur sur 3/3
- hysp_scale01_semi − hysp_semi : exactitude [0.27, -1.21, -2.14] (moy. -1.03), F1×100 [-0.17, -1.89, -2.16] (moy. -1.41), A meilleur sur 1/3
- hysp_noscarf_semi − hysp_semi : exactitude [1.87, -2.28, -0.14] (moy. -0.18), F1×100 [0.9, -1.46, -0.68] (moy. -0.41), A meilleur sur 1/3
- hysp_auglight_semi − hysp_semi : exactitude [-0.8, -2.01, -2.41] (moy. -1.74), F1×100 [-0.76, -1.28, -1.63] (moy. -1.22), A meilleur sur 0/3
- hysp_linear − hysp_semi : exactitude [0.54, -0.27, 0.13] (moy. 0.13), F1×100 [0.2, -1.08, -0.69] (moy. -0.52), A meilleur sur 2/3
