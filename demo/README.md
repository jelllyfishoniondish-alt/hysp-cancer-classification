# Démo de soutenance — partie 1 : HYSP sur NTU-60 (cross-view)

Démo autonome : elle ne lit ni le jeu de données complet ni le reste du dépôt.
Encodeur ST-GCN pré-entraîné par HYSP (auto-supervisé) + classifieur linéaire
(évaluation linéaire, top-1 65.77 % sur le test xview complet), appliqué à
500 séquences fixes du test xview.

| Fichier | Rôle |
|---|---|
| `demo_ntu60_hysp.ipynb` | notebook de démo (anglais, langue de la soutenance) |
| `demo_ntu60_hysp_fr.ipynb` | même notebook en français |
| `ntu60_xview_linear_top1_65.77.ckpt` | checkpoint de l'évaluation linéaire (52 Mo) |
| `demo_subset_xview_500.npz` | 500 séquences du test xview, préparées à l'avance |
| `prepare_demo_subset.py` | script qui a produit le `.npz` (à lancer une seule fois, avant la soutenance) |
| `test_speed.py` | test rapide sans Jupyter : version de torch, device, temps d'inférence |
| `demo_skeleton.gif` | animation d'un squelette (secours si le notebook ne tourne pas) |
| `src/net/gcn/` | copie de l'encodeur ST-GCN de `src/net/gcn/`, pour que le dossier soit autonome |

## Lancer

Le notebook se lance **depuis ce dossier** (il importe `src.net.gcn` et lit le
checkpoint par chemin relatif). CPU suffisant, GPU (CUDA ou MPS) utilisé s'il existe.

```bash
pip install torch numpy matplotlib jupyter
cd demo
python test_speed.py          # vérification rapide
jupyter notebook demo_ntu60_hysp.ipynb
```

Sur Google Colab : téléverser tout le dossier `demo/` (ou le placer sur Google
Drive), se placer dedans (`%cd /content/demo`), puis exécuter le notebook.
