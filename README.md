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
| `demo/` | démo de soutenance (NTU-60, autonome) ; démo TCGA : `tools/demo_tcga.py` |

## Résultats

| Expérience | Article | Nous |
|---|---|---|
| NTU-60 xview, linéaire, joint | 82.6 | 65.8 (100 epochs, 16-mixed, 1 V100, batch 256) ; 68.56 avec batch 32 (annexe C) — voir experiments/repro |
| NTU-60 xsub, linéaire, joint | 78.2 | – |
| TCGA, type de cancer, linéaire (100 % des étiquettes) | – | HYSP 95.86 (euclidien 95.63, régression logistique 98.19) — voir results/tcga_main_2026-12-05.md |

## Démo (soutenance)

- Partie 1, NTU-60 : dossier autonome `demo/` (notebook + checkpoint + 500 séquences), voir `demo/README.md`.
- Partie 2, TCGA : `python tools/demo_tcga.py` (évaluation seule d'un checkpoint sauvegardé ; nécessite `data/cancer/` et le checkpoint, non versionnés).

## Usage de l'IA

Déclaré dans `docs/ai-usage.md`, conformément aux consignes du cours.
