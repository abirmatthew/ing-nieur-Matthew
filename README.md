# Détection du Cancer de la Peau par Réseau de Neurones à Convolution

Ce projet vise à développer un modèle de deep learning pour la détection précoce du cancer de la peau à partir d'images IRM en utilisant des réseaux de neurones à convolution (CNN).

## Structure du Projet

```
cancer_peau_detection/
│
├── data/                   # Dossier pour les données
│   ├── raw/               # Images IRM brutes
│   │   ├── benign/        # Images bénignes
│   │   └── malignant/     # Images malignes
│   └── processed/         # Données prétraitées
│       ├── train/         # Ensemble d'entraînement
│       ├── val/           # Ensemble de validation
│       └── test/          # Ensemble de test
│
├── notebooks/              # Notebooks Jupyter
│   └── cancer_peau_analyse.ipynb  # Analyse et modélisation
│
├── models/                 # Modèles entraînés
├── preprocess.py           # Script de prétraitement des données
└── requirements.txt        # Dépendances Python
```

## Installation

1. Cloner le dépôt :
```bash
git clone [URL_DU_REPO]
cd prediction_cancer_peau
```

2. Créer un environnement virtuel (recommandé) :
```bash
python -m venv venv
source venv/bin/activate  # Sur Windows: .\venv\Scripts\activate
```

3. Installer les dépendances :
```bash
pip install -r requirements.txt
```

## Utilisation

1. **Préparation des données** :
   - Placer vos images IRM dans les dossiers `data/raw/benign/` et `data/raw/malignant/`
   - Exécuter le script de prétraitement :
   ```bash
   python preprocess.py
   ```

2. **Exploration et modélisation** :
   - Ouvrir le notebook Jupyter :
   ```bash
   jupyter notebook notebooks/cancer_peau_analyse.ipynb
   ```
   - Suivre les étapes dans le notebook pour l'analyse des données et l'entraînement du modèle

## Modèle

L'architecture du modèle CNN comprend :
- Couches de convolution avec activation ReLU
- Couches de max-pooling
- Couches entièrement connectées
- Dropout pour la régularisation
- Fonction d'activation sigmoïde pour la classification binaire

## Données

Les données doivent être organisées comme suit :
- `data/raw/benign/` : Images IRM de lésions cutanées bénignes
- `data/raw/malignant/` : Images IRM de mélanomes malins

## Auteurs

- [Votre Nom]

## Licence

Ce projet est sous licence MIT. Voir le fichier `LICENSE` pour plus de détails.