# QuantLab

Laboratoire de recherche quantitative en finance. Ce projet constitue un moteur d'analyse statistique et de backtesting pour les indices boursiers (S&P 500, CAC 40, etc.).

## Architecture du Projet

```text
QuantLab/
├── data/
│   ├── raw/             # Données brutes inaltérées (ex: fichiers CSV téléchargés)
│   └── processed/       # Données nettoyées et préparées pour l'analyse
├── notebooks/           # Notebooks Jupyter pour l'exploration et la R&D
├── src/                 # Code source principal (modules réutilisables)
│   ├── data/            # Scripts de téléchargement et de préparation des données
│   ├── features/        # Ingénierie des caractéristiques (feature engineering)
│   ├── models/          # Implémentation des modèles statistiques et prédictifs
│   ├── backtesting/     # Moteur de simulation historique des stratégies
│   ├── visualization/   # Outils de génération de graphiques et rapports
│   └── utils/           # Fonctions utilitaires diverses
├── reports/             # Rapports générés par le système (PDF, HTML, etc.)
├── tests/               # Tests unitaires et d'intégration (pytest)
├── docs/                # Documentation détaillée du projet
├── requirements.txt     # Dépendances Python strictes du projet
└── README.md            # Ce fichier
```

## Installation (Reproductibilité)

Ce projet nécessite Python 3.12+.

1. Cloner le dépôt.
2. Créer un environnement virtuel local (`python -m venv venv`).
3. Activer l'environnement virtuel.
4. Installer les dépendances : `pip install -r requirements.txt`.

## Normes de Développement

- Le formatage du code est assuré par **Black**.
- L'analyse statique et le linting sont réalisés avec **Ruff**.
- Les tests unitaires utilisent **pytest**.
