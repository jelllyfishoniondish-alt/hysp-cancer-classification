# CLAUDE.md — contexte partagé du projet

Ce fichier est lu par Claude à l'ouverture du dépôt. Les deux membres du binôme
l'utilisent : gardez-le à jour (décisions, pièges, état d'avancement).

## Le projet

- Cours : *Apprentissage Profond*, M2 Université Paris-Saclay (Évry), 2026-2027.
  Enseignants : D. Fourer, M. Hamidi.
- Groupe 10, binôme CHEN Yumeng / DONG Yujing. Encadrant : M. Hamidi.
- Planning détaillé semaine par semaine : `docs/plan.md` (en chinois).
- Travail en binôme, trois livrables : **code**, **rapport écrit**, **soutenance**.
- Étapes demandées :
  1. Lire l'article, faire tourner le code fourni, **reproduire les résultats**.
  2. **Adapter le code au jeu de données proposé** (ici : classification de cancer).
  3. Rapport : méthode et théorie, travail réalisé, contributions personnelles,
     difficultés rencontrées et solutions.
  4. Soutenance avec démonstration.
- L'usage d'un LLM est autorisé mais **doit être déclaré** (rapport + soutenance)
  avec ses apports concrets → tenir `docs/ai-usage.md` à jour.

### Barème (/20)

Rapport 5 (structure 1, contenu 3, clarté 1) · Soutenance 5 (slides 2, clarté 1,
questions 2) · Code 10 (adaptation 3, **difficulté 5**, démo 2).
Sujet jugé difficile : on peut rendre des résultats partiels, mais il faut bien
documenter problèmes et solutions → noter les pièges au fil de l'eau ci-dessous.

### Échéances

| Date | Quoi |
|---|---|
| 14/12/2026 | Code adapté + rapport technique |
| 15/12/2026, 13h–18h | Soutenance : 15 min de présentation + 10 min de questions |

## L'article

Franco, Mandica, Munjal, Galasso. *Hyperbolic Self-Paced Learning for
Self-Supervised Skeleton-Based Action Representations* (HYSP), ICLR 2023.
arXiv:2303.06242. Code original : https://github.com/paolomandica/HYSP (MIT).
Notes détaillées : `docs/paper-notes.md`.

En bref : BYOL (paires positives uniquement) + encodeur ST-GCN ; les embeddings
sont projetés dans la boule de Poincaré, la perte est la distance de Poincaré,
l'incertitude d'un échantillon = 1 − ‖ĥ‖. Les cibles plus « certaines » donnent
des gradients plus forts → apprentissage auto-cadencé (self-paced).
Curriculum : cosinus seul jusqu'à l'époque 50, puis transition linéaire vers
Poincaré jusqu'à l'époque 100.

## Organisation du dépôt

```
src/            code HYSP original (net/, feeder/, ensemble/) + nos modifications
tools/          scripts de préparation des données NTU / PKU (originaux)
config/         configs YAML ; ntu60/ ntu120/ pkummd/ = originales
config/cancer/  nos configs pour le nouveau jeu de données
main_pretrain.py, main_eval.py   points d'entrée (PyTorch Lightning)
experiments/repro/  journal de la reproduction (commandes, logs, écarts)
experiments/new/    journal de l'adaptation au jeu de données cancer
results/        uniquement tableaux de chiffres et petites figures
docs/           notes sur l'article, README original, usage de l'IA
```

Remotes git : `origin` = notre dépôt privé, `upstream` = dépôt original des
auteurs. Ne jamais pousser vers `upstream`.

## Commandes

```bash
# pré-entraînement auto-supervisé
python main_pretrain.py --config config/ntu60/pretext/pretext_xview.yaml
# évaluation (protocol: linear | semi | supervised dans le YAML)
python main_eval.py --config config/ntu60/eval/eval_xview.yaml
```

## Conventions

- Une branche par tâche, fusion dans `main` par PR relue par l'autre membre.
- Une issue GitHub par tâche, avec un responsable.
- Chaque expérience = un fichier YAML dans `config/` + une entrée dans
  `experiments/*/README.md` (date, commit, config, résultat, remarque).
- Pas de données, checkpoints ni logs dans git (voir `.gitignore`). Données et
  poids sur Google Drive / Hugging Face ; noter le lien ici.
- Fixer la graine (`pl.seed_everything(123)` est déjà dans les scripts) et noter
  les versions exactes des paquets une fois l'environnement fonctionnel.
- **Reproduction d'abord.** Ne pas lancer les expériences sur le nouveau jeu de
  données tant qu'un résultat de l'article n'est pas reproduit à quelques points
  près : sinon impossible de savoir si un mauvais score vient de l'adaptation ou
  d'une reproduction ratée.
- Désactiver wandb ou utiliser son propre compte : les configs originales
  pointent vers `entity: pinlab-sapienza`.

## Points d'attention connus

- Si on raccourcit le pré-entraînement, `num_epoch` doit dépasser la fenêtre du
  curriculum (`initial_hyper_epoch: 50` → `final_hyper_epoch: 100`) : viser
  150–200 époques, ou réduire les deux paramètres proportionnellement.
- Démo de soutenance : pas d'entraînement en direct, charger un checkpoint.
  `python tools/demo_tcga.py` charge la sonde linéaire HYSP sauvegardée (cancer_type, epoch 74),
  prédit les 1 328 échantillons de test sur CPU en quelques secondes (95,86 %, 55 erreurs, identique à
  `test_results.json`) et affiche quelques prédictions, dont 2 erreurs.
- Coût de calcul : les auteurs entraînent ~8 h sur 4 A100, batch 512, 600 époques.
  Prévoir une version réduite (moins d'époques, sous-ensemble, batch plus petit)
  et demander des ressources aux enseignants si besoin.
- Les configs originales supposent `device: 8` et `num_workers: 32` : à adapter.
- Le README original mentionne des chemins `code/tools/`, `code/feeder/` qui
  n'existent pas : les scripts sont dans `tools/` et `src/feeder/`.
- HYSP est conçu pour des **squelettes** (graphe articulaire + ST-GCN, données
  de forme N×C×T×V×M). Un jeu de données de cancer n'a pas cette structure :
  il faudra très probablement un nouvel encodeur (CNN/ResNet pour des images,
  MLP pour des données tabulaires/omiques), un nouveau feeder et de nouvelles
  augmentations. Le cœur à conserver : BYOL + projection hyperbolique + perte de
  Poincaré + curriculum.

## Jeu de données cancer

TCGA pan-cancer, expression mRNA (gènes codants). Source : dossier Drive des
enseignants https://drive.google.com/drive/folders/1FzvH_hLan5-ISk38I_XBVojcvRQ1h_WR
Deux fichiers dans `data/cancer/` (ignorés par git, ne jamais les committer) :

- `mRNA_coding.omics.parquet` (~820 Mo) : matrice d'expression
  **9 349 échantillons × 19 887 gènes** (colonnes `ENSG…`, float32) + une colonne
  `caseID` = code d'aliquote (ex. `TCGA-HQ-A5ND-01A-11R-A26T-07`).
  Valeurs **non log-transformées** (0 à ~294 000, médiane ~0,04, ~48 % de zéros),
  aucune valeur manquante.
  ⚠️ Seuls 9 349 des 10 374 échantillons de `label.parquet` ont une expression :
  après jointure, `Normal` = 669 (et non 1 354), 8 635 patients dont 706 avec
  plusieurs échantillons (649 paires tumeur + normal).
- `label.parquet` : 10 374 lignes × 9 colonnes, une par échantillon.
  - `sampleID` (ex. `TCGA-BL-A0C8-01A`, unique) : clé de jointure avec la matrice
    (à vérifier : index ou colonne côté mRNA).
  - `patient` : 8 955 patients. **Plusieurs échantillons par patient**
    (tumeur + tissu normal) → découper train/val/test **par patient**, sinon fuite.
  - `cancer_type` : 18 types TCGA + `Normal` (1 354). Classes de 266 (SARC)
    à 1 106 (BRCA) → déséquilibré, suivre F1 macro en plus de l'accuracy.
  - `sample_type` : Tumour 9 020 / Normal 1 354.
  - `subtype` : 72 sous-types, vide pour 3 797 échantillons.
  - `surv_class` : LTS 4 434 / STS 2 903 / manquant 3 037 ; `survival` (jours),
    `vital_status`.
  - `cases` : identifiants des aliquotes par omique (mRNA, miRNA, CNV, DNAm,
    Protein) ; pas utile pour l'apprentissage.

Objectif fixé par les enseignants : **classification du type de cancer** et
**classification des sous-types**, avec trois ensembles : (1) pré-entraînement
SSL sans étiquettes, (2) fine-tuning, (3) test.

- Type de cancer : 19 classes (18 cancers + `Normal`).
- Sous-types : **tumeurs uniquement**. 896 échantillons `Normal` portent quand
  même un sous-type (étiquette du patient recopiée) → les exclure. OV, CESC et
  SARC n'ont aucun sous-type. COAD et STAD partagent le préfixe `GI.*`, LGG est
  noté `GBM_LGG.*`. Couverture partielle pour LUAD (230/583), LUSC (178/505),
  BLCA (129/413). Choix à faire (et à demander aux enseignants) : un classifieur
  global de sous-types ou un par cancer (ex. BRCA : 5 sous-types, 1 103 échantillons).
- Jointure expression ↔ étiquettes par `sampleID`, pas par `patient`
  (1 407 patients ont plusieurs échantillons). Vérifié : `sampleID` = les 16
  premiers caractères de `caseID`, et `caseID` = l'entrée `mRNA_coding|…` de
  `cases` ; les 9 349 échantillons sont appariés.
- Découpage : stratifié par `cancer_type`, groupé par `patient`, graine fixe,
  indices sauvegardés dans un fichier commun à toutes les expériences.
- Autres tâches possibles si le temps le permet : tumeur vs normal, `surv_class`.

### Données prétraitées

`python tools/prepare_tcga.py` (depuis la racine du dépôt) lit `data/cancer/*.parquet`
et écrit dans `data/cancer/processed/` (ignoré par git) :
log2(x+1) → découpage par patient stratifié sur `cancer_type` (graine 42,
train 6 671 / val 1 350 / test 1 328, ~71/14/14 %) → suppression des gènes quasi
nuls (< 1 dans > 90 % du train) → 5 000 gènes les plus variables (train) →
z-score (moyenne / écart-type du train).
Fichiers : `{train,val,test}_data.npy` (N × 5000, float32),
`{train,val,test}_label.pkl` (`(noms, étiquettes)`, même format que le feeder
original), `metadata.csv` (colonne `split` = fichier commun des indices),
`genes.txt`, `classes.txt`, `preprocess_stats.npz`.
Baselines (phase 3) : `python tools/tcga_baseline.py [--label_fraction 0.01 --subset_seed 1
--C 0.01 0.1 1 10 --out ...json]` (régression logistique, C choisi sur la validation) et
`config/cancer/eval/supervised_scratch_tcga.yaml` (même MLP entraîné de zéro, sans
pré-entraînement). Tableau : `python tools/collect_results.py <dossiers> --out results/<nom>`.
**Protocole retenu (2026-12-02)** pour les trois ensembles demandés, comme dans
l'article (pré-entraînement et évaluation sur le même ensemble d'entraînement) :

| Ensemble | Données | Étiquettes |
|---|---|---|
| Pré-entraînement | train (6 671) | non utilisées |
| Fine-tuning / sonde linéaire | train | 100 %, 10 % ou 1 % (`label_fraction`, sous-ensemble stratifié ; 3 graines `subset_seed` pour 1 %) |
| Choix de la meilleure époque | val (1 350) | oui |
| Résultat final | test (1 328), **une seule fois** avec le meilleur checkpoint | oui |

`main_eval.py` écrit `test_results.json` (accuracy, top-5, F1 macro calculés sur
tout le test), `test_logits.npy` et `test_targets.npy` dans
`<work_dir>/<protocole>[_<pct>pct_seed<graine>]/`.

### Tâche sous-types (phase 4)

`python tools/prepare_tcga_subtype.py` → `data/cancer/processed_subtype/` (même format).
Un seul classifieur global sur les sous-types moléculaires de tous les cancers
(ex. `BRCA.LumA`, `KIRC.1`, `GI.CIN`). Mêmes échantillons, gènes, z-score et
**même découpage par patient** que `cancer_type` : le même encodeur HYSP pré-entraîné
sert aux deux tâches (pas de nouveau découpage, sinon des échantillons vus au
pré-entraînement passeraient dans le test).
- Gardés : tumeurs avec un sous-type connu. Exclus : tissu normal, OV / CESC / SARC
  (aucun sous-type), sous-types inconnus `*.NA` et `*.-`.
- Classes gardées : ≥ 20 échantillons au total **et** ≥ 3 en val et en test (le
  découpage est stratifié sur `cancer_type`, certains sous-types étaient presque absents
  du test, ex. `GBM_LGG.PA-like` : 0). Résultat : **50 classes**, train 3 752 /
  val 751 / test 748 ; 16 classes écartées (liste affichée par le script).
- `GI.*` regroupe COAD et STAD : le sous-type ne dit pas l'organe.
- À 1 % d'étiquettes, `stratified_subset` garde au moins 1 échantillon par classe :
  la plupart des classes n'en ont qu'un.
- Configs : `config/cancer/eval/eval_tcga_subtype.yaml` (HYSP),
  `config/cancer/eval/supervised_scratch_tcga_subtype.yaml` (MLP de zéro) ;
  régression logistique : `tools/tcga_baseline.py --data data/cancer/processed_subtype`.

### HYSP sur TCGA

- Feeder : `src/feeder/tcga_feeder.py` (`TCGAFeeder_double` pour le
  pré-entraînement, `TCGAFeeder_single` pour l'évaluation ; augmentations SCARF,
  masquage, bruit gaussien ; `label_fraction` pour le protocole semi).
- Encodeur : `src/net/mlp_encoder.py`, choisi par `model_args.encoder: mlp`.
- Configs : `config/cancer/pretext/pretext_tcga.yaml`, `config/cancer/eval/eval_tcga.yaml`
  (`dataset: tcga`, `stream: none`, `accelerator: gpu | cpu`). Valeurs de départ, non réglées.

```bash
python main_pretrain.py --config config/cancer/pretext/pretext_tcga.yaml
python main_eval.py --config config/cancer/eval/eval_tcga.yaml
```

Sur Mac : `accelerator: cpu` (MPS ne gère pas le float64 des opérations
hyperboliques) ; environnement local : `python3 -m venv --system-site-packages .venv`
puis `pip install "pytorch-lightning==1.9.5" torchmetrics geoopt pyyaml`
(testé : torch 2.10.0, Lightning 1.9.5, torchmetrics 1.9.0, geoopt 0.5.1, Python 3.13).
Un epoch de pré-entraînement ≈ 8 s sur CPU (M4).

### Ce qu'il faut changer dans HYSP pour ces données

- Encodeur : remplacer ST-GCN par un MLP (données tabulaires, pas de graphe ni
  de dimension temporelle).
- Prétraitement : log1p si nécessaire, sélection des gènes les plus variables
  (ex. 2 000 à 5 000), standardisation calculée sur le train uniquement.
- Augmentations pour les deux vues : bruit gaussien, masquage aléatoire de
  gènes, éventuellement mélange de valeurs entre échantillons (type SCARF).
- À garder : BYOL, projection dans la boule de Poincaré, perte de Poincaré,
  curriculum cosinus → hyperbolique.
- Baselines : même modèle sans hyperbolique (cosinus seul), régression
  logistique sur les gènes, MLP supervisé.

## Répartition

| Membre | GitHub | Responsabilités |
|---|---|---|
| Yumeng CHEN | @jelllyfishoniondish-alt | À COMPLÉTER |
| Yujing DONG | @dyjdyj123 | À COMPLÉTER |

## Journal des décisions et pièges

- 2026-12-02 — **Décision : TCGA d'abord**, la reproduction NTU est reportée
  (exception à la règle « Reproduction d'abord »). Raison : délais (rendu le
  14/12) et calcul ; tout TCGA tourne sur Mac (≈ 30 min par pré-entraînement).
  Conséquence : un mauvais score TCGA ne pourra pas être attribué à coup sûr à
  l'adaptation plutôt qu'au code d'origine → le signaler dans le rapport.
- 2026-12-02 — Protocole de découpage TCGA fixé sans réponse des enseignants
  (voir « Données prétraitées ») : la val choisit l'époque, le test ne sert
  qu'une fois. Avant, le meilleur score était choisi directement sur
  l'ensemble évalué, ce qui surestime le résultat.

- 2026-11-28 — **Saturation hyperbolique** (corrigée le 2026-12-02, voir plus bas) : avec l'encodeur MLP,
  les sorties du prédicteur ont une norme ~13 à l'initialisation et ~60 après la
  phase cosinus. `expmap0` les envoie toutes sur le bord de la boule
  (1 − ‖x‖ = 1e-5, la limite de `project`) : la distance de Poincaré vaut alors
  16,81 pour tous les échantillons et **son gradient est exactement nul**. La
  phase hyperbolique n'apprend donc rien en l'état. À vérifier pendant la
  reproduction NTU (le même problème existe-t-il avec ST-GCN ?), puis choisir
  une correction : écrêtage de la norme avant `expmap0` (clipped hyperbolic
  features), facteur d'échelle fixe ou appris, etc. Script de diagnostic : mesurer
  ‖q‖, 1 − ‖expmap0(q)‖ et la norme du gradient de l'encodeur.
- 2026-11-28 — PyTorch ≥ 2.6 : `torch.load` refuse par défaut les checkpoints
  Lightning (ils contiennent un `argparse.Namespace`) → `load_weights` passe
  `weights_only=False` et `main_pretrain.py` autorise `Namespace` pour `resume_from`.
- 2026-11-28 — PyTorch récent : l'argument `verbose` des schedulers de LR n'existe
  plus → supprimé dans `train_learners.py` / `eval_learners.py`.
- 2026-11-28 — Lightning 1.9.5 (`validation_epoch_end`, `strategy=None`) fonctionne
  avec PyTorch 2.10 / Python 3.13 sur Mac (CPU). `lightning-flash` et `wandb` ne
  sont plus importés que si on les utilise (LARS, `wandb.enable`).

- 2026-11-27 — La classification `cancer_type` est très facile : une simple
  régression logistique sur 5 000 gènes atteint 98,1 % d'accuracy en test
  (F1 macro 0,981). Pour montrer l'intérêt de HYSP, privilégier les régimes à
  peu d'étiquettes (1 %, 10 %), les sous-types et l'analyse de l'incertitude.
  Confusions principales : LUAD↔LUSC, KIRC↔KIRP, PRAD/THCA↔Normal.
- 2026-11-27 — Découpage par patient obligatoire : 649 patients ont une paire
  tumeur + tissu normal ; sans regroupement, le modèle pourrait « reconnaître le
  patient ».

<!-- Ajouter ici, du plus récent au plus ancien : date — décision ou piège — pourquoi -->
- 2026-12-02 — **Correction de la saturation : `hyper_scale: 0.05`** (multiplier q et k
  par 0,05 avant `expmap0`). Options ajoutées dans `model_args` : `hyper_scale` et
  `hyper_clip_r` (écrêtage), désactivées par défaut dans le code (comportement d'origine),
  activée dans `pretext_tcga.yaml`. Comparaison sur 30 epochs (curriculum 5 → 15,
  CPU), évaluation linéaire 30 epochs sur la **validation** (le test n'a pas été utilisé) :

  | Variante | perte hyp. ep. 15 → 30 | écart-type des rayons | % au bord | gradient encodeur | linéaire val |
  |---|---|---|---|---|---|
  | aucune (HYSP d'origine) | 16,81 → 16,81 | 0 | 100 % | 0 | 95,7 |
  | écrêtage r = 2,3 | 4,68 → 4,44 | **0** (tous au même rayon) | 0 % | 0,74 | 94,9 |
  | échelle 0,1 | 2,02 → 1,81 | 0,039 | 0 % | 0,41 | 94,9 |
  | **échelle 0,05** | 0,63 → 0,44 | **0,119** | 0 % | 0,20 | 95,1 |
  | échelle 0,1 + écrêtage 2,3 | 1,28 → 1,13 | 0,070 | 0 % | — | 94,8 |
  | euclidien (cosinus seul) | — | — | — | — | 95,2 |

  Critères : gradient non nul, perte hyperbolique qui baisse, rayons dispersés (sinon
  plus d'incertitude « self-paced »). L'écrêtage seul envoie tous les points sur le même
  rayon tanh(r) : il supprime l'idée même de HYSP. Les accuracies linéaires (±1 point,
  soit ~13 échantillons sur 1 350) ne départagent pas les variantes sur ce run court.
  À surveiller sur le run complet (200 epochs, phase cosinus de 50 epochs) :
  `train/boundary_frac` doit rester ≈ 0 ; la norme avant expmap a culminé à ~52 puis
  redescendu pendant la phase cosinus (52 × 0,05 = 2,6, loin du bord).
  Non couvert : l'évaluation avec `hyper: true` (classifieur hyperbolique) n'applique pas
  ce facteur. Diagnostic : `python tools/check_hyperbolic.py -c <config> [--ckpt ...]`.
  Sans wandb, les métriques vont dans `<work_dir>/logs/version_*/metrics.csv`.
- 2026-12-03 — **Baselines TCGA** (`results/tcga_baselines_2026-12-03.md`, test, 1 % = 3 graines) :

  | Méthode | 100 % (6 671) | 10 % (668) | 1 % (69) |
  |---|---|---|---|
  | Régression logistique | 98,19 / 0,981 | 95,78 / 0,956 | 86,40 ± 0,96 / 0,852 |
  | MLP supervisé de zéro | 97,74 / 0,977 | 95,63 / 0,953 | 84,81 ± 0,63 / 0,834 |

  (accuracy % / F1 macro). Avec toutes les étiquettes la tâche est presque résolue par
  un modèle linéaire ; l'écart à exploiter pour HYSP est à 1 % (≈ 85 %) et, dans une
  moindre mesure, à 10 %. Limites : 10 % avec une seule graine ; à 1 % le MLP ne fait
  qu'un pas par epoch (69 échantillons = 1 lot), donc 100 pas en tout — même réglage
  que pour l'évaluation de HYSP, pour comparer à protocole égal.
- 2026-12-03 — **Tâche sous-types** (50 classes, voir « Tâche sous-types (phase 4) »).
  Baselines (`results/tcga-subtype_baselines_2026-12-03.md`, test, accuracy % / F1 macro) :

  | Méthode | 100 % (3 752) | 10 % (376) | 1 % (57), 3 graines |
  |---|---|---|---|
  | Régression logistique | 86,10 / 0,798 | 74,47 / 0,626 | 55,61 ± 3,49 / 0,436 |
  | MLP supervisé de zéro | 86,36 / 0,817 | 74,73 / 0,637 | 52,45 ± 3,08 / 0,416 |

  Bien plus difficile que `cancer_type` (98 %) : marge réelle pour HYSP, surtout à
  10 % et 1 %. F1 macro nettement sous l'accuracy : les petites classes sont mal
  reconnues. Test de fumée de `eval_tcga_subtype.yaml` (checkpoint 30 epochs de la
  phase 2, 10 epochs de sonde linéaire) : val 73,8 % — sert seulement à vérifier la config.
- 2026-12-05 — **Expériences principales (phase 5)**, `tools/run_tcga_grid.py` (CPU, 200 epochs,
  1 pré-entraînement par modèle) ; tableaux `results/tcga_main_2026-12-05.md`,
  `results/tcga-subtype_main_2026-12-05.md`. Accuracy test (%) :

  | | linéaire 100 % | fine-tuning 100 % | semi 10 % | semi 1 % (3 graines) |
  |---|---|---|---|---|
  | **cancer_type** HYSP (échelle 0,05) | 95,86 | 97,59 | 94,05 | 82,66 ± 1,08 |
  | euclidien (cosinus seul) | 95,63 | 97,74 | 94,28 | 83,23 ± 1,78 |
  | HYSP sans correction | 91,11 | — | — | 68,45 ± 2,49 |
  | MLP de zéro / rég. log. | — / 98,19 | 97,74 / — | 95,63 / 95,78 | 84,81 / 86,40 |
  | **subtype** HYSP | 81,42 | 85,03 | 68,18 | 47,19 ± 4,84 |
  | euclidien | 81,42 | 85,70 | 69,65 | 48,57 ± 4,89 |
  | HYSP sans correction | 70,72 | — | — | 44,79 ± 3,62 |
  | MLP de zéro / rég. log. | — / 86,10 | 86,36 / — | 74,73 / 74,47 | 52,45 / 55,61 |

  **Résultat négatif, à présenter tel quel** : (1) la correction compte (sans elle −5 à
  −14 points) ; (2) hyperbolique ≈ euclidien (écarts dans le bruit) ; (3) le pré-entraînement
  ne bat pas les baselines supervisées, surtout avec peu d'étiquettes, et la sonde linéaire
  sur l'encodeur reste sous la régression logistique sur les gènes bruts. Pistes non
  vérifiées : augmentations inadaptées (SCARF / masquage / bruit), gènes déjà presque
  linéairement séparables, fine-tuning à 1 % (100 pas, `encoder_lr` 0,01), hyper-paramètres
  non réglés, une seule graine de pré-entraînement.
  Sans correction, le modèle sort quand même de la saturation vers l'epoch 88 : la norme
  moyenne baisse lentement (même trajectoire que l'euclidien, ~19 → ~15), les vecteurs les
  plus courts finissent par quitter la zone saturée, le gradient de Poincaré redevient non nul
  et la norme s'effondre alors à ~3 ; la perte reste élevée (~10). Courbes :
  `results/figures/report/fig_pretrain.png` (`tools/make_report_figures.py`).
  Le run court de la phase 2 (30 epochs) ne pouvait pas le montrer.
- 2026-12-05 — **Incertitude (rayon)** (`tools/analyze_tcga.py`, `results/tcga_uncertainty_2026-12-05.md`,
  figures dans `results/figures/`) : le rayon ne prédit presque pas les erreurs de la sonde
  linéaire (AUROC 0,52–0,53 ; softmax 0,81–0,92). Par classe, LGG (cerveau) et LIHC (foie),
  tissus très distincts, ont l'incertitude la plus basse ; BRCA (5 sous-types) la plus
  haute — hypothèse : l'incertitude reflète l'hétérogénéité de la classe. Le contrôle
  euclidien donne une AUROC similaire : le rayon n'apporte rien de spécifique ici.
  t-SNE : les gènes bruts sont déjà bien séparés ; HYSP et euclidien similaires.
  macOS : t-SNE + torch plantait (exit 139, OpenMP) → le script force 1 thread.
- 2026-12-07 — **Tentatives d'amélioration (phase 6)**, une seule modification par
  rapport à `hysp`, 200 epochs ; tableaux `results/tcga_improvements_2026-12-07.md`,
  `results/tcga-subtype_improvements_2026-12-07.md`, `results/tcga_uncertainty_2026-12-07.md`.
  Choix prévu sur la **validation** ; tous les chiffres de test sont rapportés.

  | Variante (1 % d'étiquettes, 3 graines) | cancer_type val / test | subtype val / test |
  |---|---|---|
  | hysp, encodeur gelé (sonde linéaire) | 82,72 / 82,23 | 47,20 / 47,33 |
  | hysp, fine-tuning (phase 5) | 83,08 / 82,66 | 47,44 / 47,19 |
  | augmentations douces (0,1 / 0,1 / 0,05) | 81,30 / 82,28 | 46,40 / 45,45 |
  | sans SCARF | 81,81 / 83,06 | 47,39 / 47,01 |
  | SCARF seul à 0,6 | 83,97 / 83,81 | 48,28 / 48,98 |
  | `hyper_scale` 0,1 | 82,63 / 82,91 | 47,65 / 46,17 |
  | euclidien (phase 5) | 83,60 / 83,23 | 48,72 / 48,57 |
  | rég. log. / MLP de zéro (test) | 86,40 / 84,81 | 55,61 / 52,45 |

  (fine-tuning sauf mention ; écart-type entre graines ≈ 2 points en cancer_type, ≈ 4–5
  en subtype). Conclusions : (1) geler l'encodeur ne change rien → ce n'est pas le
  fine-tuning sur 69 échantillons qui abîme les représentations, ce sont les
  représentations elles-mêmes ; (2) l'hypothèse « SCARF nuit » est réfutée (sans SCARF ou
  plus doux : pas mieux ; SCARF plus fort : un peu mieux, mais dans le bruit) ;
  (3) avec `hyper_scale` 0,1 les points sont plus loin du centre (rayon moyen 0,60 contre
  0,41) sans aucun gain → l'hypothèse « trop près du centre, donc ≈ euclidien » n'explique
  pas l'absence de gain ; (4) aucune variante n'est meilleure sur la validation de façon
  cohérente sur les deux tâches, et toutes restent sous les baselines supervisées.
  Le rayon reste peu informatif (AUROC 0,43–0,57 contre 0,82–0,93 pour le softmax).
  Config de référence inchangée (`hyper_scale` 0,05, augmentations 0,2 / 0,2 / 0,1).
  Pratique : un capot fermé a mis le Mac en veille (« Thermal Emergency Sleep ») pendant
  4 pré-entraînements → garder le capot ouvert et sur secteur pour les longs calculs.
- 2026-12-10 — **Analyses pour le rapport (sans réentraînement)**, à partir des checkpoints
  existants : `tools/audit_saturation.py` → `results/tcga_saturation_audit_2026-12-10.{json,csv}`
  (normes, paires écrêtées, gradients radial / tangentiel) ; `tools/analyze_report_cd.py` →
  `results/tcga_report_analyses_2026-12-10.{json,md}` (différences appariées à 1 %, détection
  d'erreurs par le rayon, hiérarchie, k-NN, silhouette, corrélation gradient / rayon) ;
  `tools/make_report_figures.py` → `results/figures/report/fig_*.png` (figures du rapport).
  Constat clé : le gradient nul sans correction vient de l'écrêtage de l'argument de `artanh`
  (1 − 1e-7) dans geoopt, pas seulement de la projection (1 − 1e-5).

