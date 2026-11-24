# CLAUDE.md — contexte partagé du projet

Ce fichier est lu par Claude à l'ouverture du dépôt. Les deux membres du binôme
l'utilisent : gardez-le à jour (décisions, pièges, état d'avancement).

## Le projet

- Cours : *Apprentissage Profond*, M2 Université Paris-Saclay (Évry), 2026-2027.
  Enseignants : D. Fourer, M. Hamidi.
- Travail en binôme, trois livrables : **code**, **rapport écrit**, **soutenance**.
- Étapes demandées :
  1. Lire l'article, faire tourner le code fourni, **reproduire les résultats**.
  2. **Adapter le code au jeu de données proposé** (ici : classification de cancer).
  3. Rapport : méthode et théorie, travail réalisé, contributions personnelles,
     difficultés rencontrées et solutions.
  4. Soutenance avec démonstration.
- L'usage d'un LLM est autorisé mais **doit être déclaré** (rapport + soutenance)
  avec ses apports concrets → tenir `docs/ai-usage.md` à jour.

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

TCGA pan-cancer, expression mRNA (gènes codants). Deux fichiers dans
`data/cancer/` (ignorés par git, ne jamais les committer) :

- `mRNA_coding.omics.parquet` (~820 Mo) : matrice d'expression
  échantillons × gènes. Dimensions et normalisation : **À VÉRIFIER**
  (log ? TPM ? valeurs manquantes ?).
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

Tâche principale proposée : classification `cancer_type` (19 classes). Tâches
secondaires possibles : tumeur vs normal, sous-types, `surv_class`.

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
| À COMPLÉTER | À COMPLÉTER | À COMPLÉTER |

## Journal des décisions et pièges

<!-- Ajouter ici, du plus récent au plus ancien : date — décision ou piège — pourquoi -->
