# Notes sur l'article HYSP (ICLR 2023, arXiv:2303.06242)

## Idée

Apprentissage auto-cadencé (self-paced) en auto-supervisé : sans étiquettes, la
« confiance » d'un échantillon est donnée par le **rayon de son embedding dans la
boule de Poincaré**. Incertitude u = 1 − ‖ĥ‖. Les cibles plus certaines (rayon
plus grand) produisent des gradients plus forts.

## Architecture

- Base : SkeletonCLR, transformé en **BYOL** (positifs uniquement, pas de
  memory bank ni de négatifs).
- Branche online : encodeur f → projecteur g → prédicteur q.
  Branche cible : encodeur f̂ → projecteur ĝ, mise à jour par moyenne mobile
  exponentielle, stop-gradient.
- Encodeur : ST-GCN, sortie 1024. Projecteur et prédicteur : Linear 1024 →
  BN → ReLU → Linear 1024.
- Projection hyperbolique (Éq. 2) : Exp₀ᶜ(z) = tanh(√c‖z‖) · z / (√c‖z‖), c = 1.

## Pertes

- Distance de Poincaré (Éq. 3) :
  L = arcosh(1 + 2‖h − ĥ‖² / ((1 − ‖h‖²)(1 − ‖ĥ‖²)))
- Curriculum (Éq. 7–8) : L = α·L_poin + (1 − α)·L_cos, avec α = 0 jusqu'à
  e1 = 50, montée linéaire jusqu'à e2 = 100, puis α = 1.
  Raison : à l'initialisation les embeddings sont au bord de la boule → gradients
  qui s'annulent.
- Négatifs : mal définis en hyperbolique (on ne peut pas « repousser » une
  incertitude). Avec négatifs : 82.6 → 69.7.

## Hyperparamètres (annexe B)

| Paramètre | Valeur |
|---|---|
| Optimiseur pré-entraînement | RiemannianSGD (geoopt), lr 0.2, momentum 0.9, wd 1e-4 |
| Batch | 512 |
| Époques (config) | 600, step à 400 |
| EMA | 0.999 |
| Séquences | 50 frames (interpolation linéaire) |
| Augmentations cible | normales : Shear + Crop |
| Augmentations online | extrêmes : Shear, Spatial Flip, Rotate, Axis Mask, Crop, Temporal Flip, Gaussian Noise, Gaussian Blur |
| Évaluation | 100 époques, SGD momentum 0.9 ; linéaire lr 10, semi/finetune lr 0.1, ÷10 aux époques 60 et 80 |
| Coût | ~8 h sur 4 × A100 |

Remarque (annexe C) : en évaluation linéaire, un batch plus petit aide beaucoup
(512 → 78.3, 32 → 82.6 sur NTU-60 xview).

## Résultats de référence (un seul flux, joint)

| Jeu | Protocole | Score |
|---|---|---|
| NTU-60 xsub / xview | linéaire | 78.2 / 82.6 |
| NTU-120 xsub / xset | linéaire | 61.8 / 64.6 |
| NTU-60 xsub / xview | semi-supervisé 10 % | 76.2 / 80.4 |
| NTU-60 xsub / xview | fine-tuning | 86.5 / 93.5 |
| PKU-MMD I | linéaire / semi / finetune | 83.8 / 85.0 / 94.0 |

Ablation (NTU-60 xview, linéaire) : sans hyperbolique 76.9, sans curriculum
73.9, ensemble 3 flux 85.2, aval hyperbolique 75.5.

## Cible de reproduction proposée

NTU-60 **xview**, flux joint, protocole linéaire → 82.6 (la plus documentée et
celle utilisée pour toutes les ablations). Si le calcul est limité : sous-ensemble
+ moins d'époques, et le dire clairement dans le rapport.

## Écarts article ↔ code

<!-- Noter ici toute différence trouvée entre l'article et le code (valeurs, chemins, comportements). -->
- Le README original cite `code/tools/`, `code/feeder/`, `code/ensemble/` : en
  réalité `tools/`, `src/feeder/`, `src/ensemble/`.
- La commande multi-GPU du README omet le dossier `pretext/` dans le chemin de
  config.
