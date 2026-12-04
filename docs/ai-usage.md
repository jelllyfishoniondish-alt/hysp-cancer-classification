# Usage de l'IA

Les consignes du cours autorisent les modèles de langage à condition de les
déclarer dans le rapport et à la soutenance, en précisant leurs apports concrets.
Noter ici chaque usage significatif au fur et à mesure.

| Date | Outil | Qui | Pour quoi | Ce qui a été gardé / vérifié |
|---|---|---|---|---|
| 2026-11-24 | Claude | Yumeng | Structure initiale du dépôt, CLAUDE.md, README, notes sur l'article | Relu ; chiffres des notes vérifiés contre l'article |
| 2026-11-25 – 27 | Claude (Claude Code) | Yujing | Lecture du dépôt HYSP et des consignes ; inspection des deux fichiers parquet ; écriture de `tools/prepare_tcga.py` (jointure, log, découpage par patient, sélection de gènes, standardisation) et de `tools/tcga_baseline.py` (régression logistique) ; explications de la méthode | Plan de prétraitement validé par Yujing avant exécution ; contrôles automatiques (aucun patient partagé entre ensembles, pas de NaN) ; scores de la baseline relancés après déplacement des données |
| 2026-11-28 | Claude (Claude Code) | Yujing | Écriture du feeder TCGA (augmentations), de l'encodeur MLP, du choix CPU/GPU et des configs `config/cancer/` ; corrections de compatibilité PyTorch récent ; diagnostic de la saturation hyperbolique | Tests de bout en bout sur CPU (pré-entraînement 3 epochs, reprise, évaluation linear / semi / supervised) ; correction de la saturation laissée au binôme |
| 2026-12-02 | Claude (Claude Code) | Yujing | Phase 1 TCGA : protocole pré-entraînement / fine-tuning / test, évaluation finale unique sur le test (accuracy, F1 macro), dossiers par fraction d'étiquettes et graine ; correction du cas « 1 % d'étiquettes = 0 pas d'entraînement » | Protocole choisi par Yujing parmi les options proposées ; testé sur CPU (supervised, linear, semi 1 %) |
| 2026-12-02 | Claude (Claude Code) | Yujing | Phase 2 TCGA : options `hyper_scale` / `hyper_clip_r` avant `expmap0`, métriques de saturation, journal CSV, script `tools/check_hyperbolic.py`, comparaison de 6 variantes sur 30 epochs | Choix fait sur la validation uniquement ; gradient et rayons vérifiés avec le script de diagnostic sur les checkpoints entraînés |
| 2026-12-03 | Claude (Claude Code) | Yujing | Phase 3 TCGA : baselines régression logistique et MLP supervisé avec 100 / 10 / 1 % d'étiquettes, script `tools/collect_results.py` | Mêmes sous-ensembles d'étiquettes que HYSP (`stratified_subset`) ; hyper-paramètre choisi sur la validation, test évalué une fois ; chiffres relus dans les fichiers JSON |
| 2026-12-03 | Claude (Claude Code) | Yujing | Phase 4 TCGA : tâche sous-types (script de préparation, règles d'exclusion, configs HYSP et MLP de zéro, baselines) | Règles d'exclusion vérifiées sur les effectifs par ensemble ; contrôles automatiques (aucun patient partagé, chaque classe présente dans chaque ensemble) ; pas de nouveau découpage pour éviter toute fuite vers le pré-entraînement |
