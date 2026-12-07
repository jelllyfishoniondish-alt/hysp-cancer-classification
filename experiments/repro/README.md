# Reproduction des résultats de l'article

Objectif principal : NTU-60 xview, flux joint, protocole linéaire (article : 82.6).

Une entrée par lancement :

| Date | Qui | Commit | Config | Matériel / durée | Résultat | Remarques |
|---|---|---|---|---|---|---|
| | | | | | | |
| 2026-12-07 | Yumeng | (branche ntu-repro) | config/ntu60/pretext/pretext_xview_100ep.yaml | MyDocker, 1 V100S 32 Go ; 3,2 min/epoch, ~5,5 h | en cours | 100 epochs (article 600), batch 128 / lr 0,05 (article 512 / 0,2 sur 8 GPU), 16-mixed (article 32), curriculum 25->50 (article 50->100). Torch de l image sans sm_70 : torch 2.14.1+cu126 dans un venv. |

### Difficultes rencontrees (2026-12-07)

- Le torch de l image MyDocker (NVIDIA 26.08) n a pas de noyaux pour la V100 (sm_70) : `no kernel image is available`. Solution : torch officiel cu126 dans `~/venv-v100`.
- pytorch-lightning 2.6 refuse `strategy=None` : remplace par `"auto"` dans main_pretrain.py et main_eval.py.
- batch 512 puis 256 : CUDA out of memory sur 32 Go en float32. Batch 128, lr mis a l echelle lineairement.
- float32 : 7,3 min/epoch (24 h pour 200 epochs). 16-mixed : 3,2 min/epoch. Choix : 100 epochs en 16-mixed, curriculum et palier de lr a la meme proportion que l article.
