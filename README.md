# HYSP → classification de cancer

Projet du cours *Apprentissage Profond* (M2, Université Paris-Saclay, 2026-2027).

1. Reproduction de **HYSP** — *Hyperbolic Self-Paced Learning for Self-Supervised
   Skeleton-Based Action Representations* (Franco et al., ICLR 2023,
   [arXiv:2303.06242](https://arxiv.org/abs/2303.06242)).
2. Adaptation de la méthode à un jeu de données de **classification de cancer**.

Le code de départ est celui des auteurs :
[paolomandica/HYSP](https://github.com/paolomandica/HYSP) (licence MIT, voir
`LICENSE`). Son historique git est conservé ; son README d'origine est dans
`docs/upstream-README.md`.

## Installation

```bash
conda create -n hysp python=3.9 -y
conda activate hysp
pip install -r requirements.txt
```

Une fois l'environnement fonctionnel, figer les versions :
`pip freeze > requirements.lock.txt`.

## Données

Les données ne sont pas dans le dépôt.

- **NTU-60 / NTU-120 / PKU-MMD** (reproduction) : soit le dossier
  `action_dataset` déjà prétraité (lien Google Drive dans
  `docs/upstream-README.md`), soit le prétraitement avec `tools/ntu_gendata.py`,
  `tools/pku_part1_gendata.py`, puis `src/feeder/preprocess_ntu.py` /
  `preprocess_pku.py`. Placer le résultat dans `data/action_dataset/`.
- **Jeu de données cancer** : TCGA pan-cancer, expression mRNA codante
  (`mRNA_coding.omics.parquet`) et métadonnées (`label.parquet` : type de
  cancer, sous-type, survie). Placer les deux fichiers dans `data/cancer/`.
  Détails dans `CLAUDE.md`.

## Lancer

```bash
# pré-entraînement auto-supervisé
python main_pretrain.py --config config/ntu60/pretext/pretext_xview.yaml
# évaluation : protocol = linear | semi | supervised dans le YAML
python main_eval.py --config config/ntu60/eval/eval_xview.yaml
```

Avant un premier essai, adapter dans le YAML : `device`, `num_workers`,
`batch_size`, `num_epoch`, et la section `wandb` (désactiver ou mettre son
propre compte).

## Organisation

| Dossier | Contenu |
|---|---|
| `src/`, `tools/` | code HYSP + nos modifications |
| `config/` | une config YAML par expérience (`config/cancer/` pour les nôtres) |
| `experiments/repro/` | journal de la reproduction |
| `experiments/new/` | journal de l'adaptation au jeu de données cancer |
| `results/` | tableaux de résultats et petites figures |
| `docs/` | notes sur l'article, usage de l'IA |

## Résultats

| Expérience | Article | Nous |
|---|---|---|
| NTU-60 xview, linéaire, joint | 82.6 | 65.8 (100 epochs, 16-mixed, 1 V100 ; voir experiments/repro) |
| NTU-60 xsub, linéaire, joint | 78.2 | – |
| Cancer | – | – |

## Usage de l'IA

Déclaré dans `docs/ai-usage.md`, conformément aux consignes du cours.
