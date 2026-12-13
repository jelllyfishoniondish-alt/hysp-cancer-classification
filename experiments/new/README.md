# Adaptation au jeu de données cancer

À démarrer une fois la reproduction validée (voir `../repro/`).

Données : TCGA pan-cancer, expression mRNA (voir `CLAUDE.md`).
Tâche principale : `cancer_type`, 19 classes (18 cancers + Normal).

## À faire

- [x] Vérifier la matrice mRNA : dimensions, clé de jointure, normalisation, NaN
- [x] Découpage train/val/test par `patient` (stratifié sur `cancer_type`), sauvegardé dans un fichier
- [x] Sélection des gènes + standardisation (statistiques du train uniquement)
- [x] Feeder tabulaire dans `src/feeder/` qui renvoie deux vues augmentées
- [x] Encodeur MLP dans `src/net/`, branché à la place de ST-GCN
- [x] Corriger la saturation de la boule de Poincaré → `hyper_scale: 0.05` (voir `CLAUDE.md`, 2026-12-02)
- [x] Baselines : régression logistique, MLP supervisé (100 / 10 / 1 %) → `results/tcga_baselines_2026-12-03.md`
- [x] Baseline HYSP sans hyperbolique (cosinus seul) → modèle `euclid` de la phase 5
- [x] Protocoles : linéaire, semi-supervisé (10 % et 1 %), fine-tuning → `tools/run_tcga_grid.py`
- [x] Tâche sous-types : 50 classes, même découpage → `tools/prepare_tcga_subtype.py`, baselines dans `results/tcga-subtype_baselines_2026-12-03.md`
- [x] Métriques : accuracy + F1 macro ; analyse de l'incertitude (rayon) par classe → `tools/analyze_tcga.py`

## Journal

| Date | Qui | Commit | Config | Résultat | Remarques |
|---|---|---|---|---|---|
| 2026-11-27 | Yujing | branche `tcga-preprocessing` | `tools/prepare_tcga.py` (défauts) + `tools/tcga_baseline.py` (C=1) | Régression logistique, `cancer_type` 19 classes : test acc 0,981, F1 macro 0,981 (val 0,970 / 0,969) | 5 000 gènes, toutes les étiquettes du train ; sert de contrôle du prétraitement et de baseline |
| 2026-12-02 | Yujing | branche `tcga-phase2-hyperbolic` | `pretext_tcga.yaml`, 30 epochs, curriculum 5→15, CPU ; 6 variantes | Sans correction : perte de Poincaré figée à 16,81, gradient nul. Échelle 0,05 : perte hyp. 0,63→0,44, rayons dispersés (σ 0,12) ; linéaire val ≈ 95 % pour toutes les variantes | Choix `hyper_scale: 0.05` ; l'écrêtage met tous les rayons égaux ; tableau complet dans `CLAUDE.md` |
| 2026-12-03 | Yujing | branche `tcga-phase3-baselines` | `tools/tcga_baseline.py` (C ∈ {0,01 ; 0,1 ; 1 ; 10} choisi sur val) ; `supervised_scratch_tcga.yaml` (CPU) ; 100 % / 10 % graine 0 / 1 % graines 0-1-2 | Test : rég. log. 98,19 / 95,78 / 86,40 ± 0,96 ; MLP de zéro 97,74 / 95,63 / 84,81 ± 0,63 | L'intérêt du pré-entraînement se jouera à 1 % et 10 % |
| 2026-12-03 | Yujing | branche `tcga-phase4-subtype` | `tools/prepare_tcga_subtype.py` (≥ 20 éch., ≥ 3 en val et test) ; `tcga_baseline.py --data data/cancer/processed_subtype` ; `supervised_scratch_tcga_subtype.yaml` (CPU) | Sous-types, test : rég. log. 86,10 / 74,47 / 55,61 ± 3,49 ; MLP de zéro 86,36 / 74,73 / 52,45 ± 3,08 (100 / 10 / 1 %) | 50 classes, 16 écartées ; tâche bien plus difficile que `cancer_type` |
| 2026-12-05 | Yujing | branche `tcga-phase5-experiments` | `run_tcga_grid.py` : 3 pré-entraînements (hysp, euclid, nofix) × 200 epochs, 32 évaluations, CPU | cancer_type 1 % : HYSP 82,66 ± 1,08, euclid 83,23, nofix 68,45, rég. log. 86,40 ; subtype 1 % : 47,19 / 48,57 / 44,79 / 55,61 | Correction indispensable ; hyperbolique ≈ euclidien ; pas de gain sur les baselines ; rayon peu informatif (AUROC ≈ 0,52) |
| 2026-12-07 | Yujing | branche `tcga-phase6-improvements` | `run_tcga_grid.py` : sonde linéaire 10 % / 1 % (hysp, euclid) ; 4 variantes pré-entraînées (`hysp_auglight`, `hysp_noscarf`, `hysp_scarf06`, `hysp_scale01`) × 2 tâches | 1 % : toutes les variantes entre 81,8 et 83,8 (cancer_type) et 45,4 et 49,0 (subtype), sous la rég. log. (86,4 / 55,6) | Aucune amélioration au-delà du bruit ; hypothèses SCARF et « trop près du centre » réfutées |
