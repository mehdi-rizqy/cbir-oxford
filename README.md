# Recherche d’images par le contenu — CBIR Oxford

Mini-projet Python consacré à la recherche d’images par le contenu (*Content-Based Image Retrieval*, ou CBIR) sur le jeu de données Oxford.

**Auteur :** Mehdi RIZQY

## Présentation

La recherche d’images par le contenu consiste à retrouver des images à partir de leurs caractéristiques visuelles, plutôt qu’à partir de mots-clés ou de descriptions textuelles.

Ce projet explore cette approche sur des images de bâtiments du jeu de données Oxford. Le dépôt rassemble le code source, une interface graphique et des illustrations des résultats.

## Organisation du dépôt

```text
cbir-oxford/
├── README.md               # Présentation du projet
├── cbir_core.py             # Code du moteur de recherche d’images
├── gui_app.py               # Code de l’interface graphique
├── main.py                  # Script principal
├── gnd_roxford5k.pkl        # Annotations du benchmark Revisited Oxford
├── comparaison_map.png      # Figure de comparaison des scores mAP
├── interface_v2.png         # Capture de l’interface
└── top5_resultats.png       # Illustration des cinq premiers résultats
```

## Aperçu de l’interface

![Interface de l’application](interface_v2.png)

## Exemple de résultats

La figure suivante présente un exemple des cinq premiers résultats de recherche.

![Cinq premiers résultats](top5_resultats.png)

## Évaluation

La *mean Average Precision* (mAP) est une mesure utilisée pour évaluer la qualité du classement des résultats d’un système de recherche d’images. Une valeur plus élevée indique généralement un meilleur classement des images pertinentes, à protocole d’évaluation identique.

La figure ci-dessous présente la comparaison disponible dans le projet.

![Comparaison des scores mAP](comparaison_map.png)

## Données

Les images du jeu de données ne sont pas incluses dans ce dépôt. Elles doivent être téléchargées séparément, dans le respect des conditions d’utilisation de leur source.

Le fichier `gnd_roxford5k.pkl` contient les annotations du benchmark Revisited Oxford ; il ne remplace pas le jeu d’images.

Ressources :

- [Oxford Buildings Dataset](https://www.robots.ox.ac.uk/~vgg/data/oxbuildings/)
- [Revisited Oxford et Paris](https:// revisitedoxfordparis.org/)

## Utilisation

Clonez le dépôt :

```bash
git clone https://github.com/mehdi-rizqy/cbir-oxford.git
cd cbir-oxford
```

Avant d’exécuter le projet, installez les bibliothèques utilisées par les scripts et configurez les chemins vers les données dans le code.

> La liste exacte des dépendances, les versions testées et les commandes de lancement restent à documenter pour permettre une reproduction complète de l’environnement.

## Contexte

Ce dépôt est publié dans un objectif pédagogique afin de présenter le code et les résultats d’un mini-projet de recherche d’images par le contenu.
