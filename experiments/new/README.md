# Adaptation au jeu de données cancer

À démarrer une fois la reproduction validée (voir `../repro/`).

Données : TCGA pan-cancer, expression mRNA (voir `CLAUDE.md`).
Tâche principale : `cancer_type`, 19 classes (18 cancers + Normal).

## À faire

- [ ] Vérifier la matrice mRNA : dimensions, clé de jointure, normalisation, NaN
- [ ] Découpage train/val/test par `patient` (stratifié sur `cancer_type`), sauvegardé dans un fichier
- [ ] Sélection des gènes + standardisation (statistiques du train uniquement)
- [ ] Feeder tabulaire dans `src/feeder/` qui renvoie deux vues augmentées
- [ ] Encodeur MLP dans `src/net/`, branché à la place de ST-GCN
- [ ] Baselines : régression logistique, MLP supervisé, HYSP sans hyperbolique
- [ ] Protocoles : linéaire, semi-supervisé (10 % des étiquettes), fine-tuning
- [ ] Métriques : accuracy + F1 macro ; analyse de l'incertitude (rayon) par classe

## Journal

| Date | Qui | Commit | Config | Résultat | Remarques |
|---|---|---|---|---|---|
| | | | | | |
