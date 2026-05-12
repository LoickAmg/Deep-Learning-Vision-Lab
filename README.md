# 🧪 Deep Learning Vision Lab

Deux projets de Vision par Ordinateur de bout en bout, partageant la même infrastructure de code :

| Module | Source | Dataset | Tâche |
|---|---|---|---|
| **CIFARClassifier** | TP3 | CIFAR-10 (auto-téléchargé) | Classification 10 classes |
| **SegmentationTrainer** | TP4 | Pascal VOC 2012 (~1.9 GB) | Segmentation sémantique 21 classes |

---

## 📁 Structure

```
Deep-Learning-Vision-Lab/
├── src/
│   ├── cifar_classifier.py      # TP3 — CNN Keras + matrice de confusion
│   ├── voc_dataset.py           # TP4 — Dataset VOC + augmentation Albumentations
│   ├── voc_downloader.py        # TP4 — Téléchargement automatique Pascal VOC
│   ├── segmentation_trainer.py  # TP4 — DeepLabV3+ + checkpoints + mIoU
│   └── utils.py
├── notebooks/                   # TPs originaux (référence)
├── data/
│   ├── checkpoints/             # Meilleur modèle sauvegardé (non versionné)
│   └── results/                 # Graphes, matrices de confusion
└── requirements.txt
```

---

## ⚙️ Installation

```bash
git clone https://github.com/TON_USERNAME/Deep-Learning-Vision-Lab.git
cd Deep-Learning-Vision-Lab
pip install -r requirements.txt
```

---

## 🚀 Usage

### CIFAR-10 — Classification (TP3)

```bash
# Entraînement complet (50 epochs, early stopping, checkpoint auto)
python -m src.cifar_classifier

# Entraînement avec options
python -m src.cifar_classifier --epochs 30 --batch-size 128

# Évaluation uniquement (charge le meilleur checkpoint)
python -m src.cifar_classifier --eval-only
```

Sorties générées dans `data/results/` :
- `confusion_matrix.png` — Matrice de confusion 10×10
- `training_history.png` — Courbes accuracy/loss

### Pascal VOC — Segmentation (TP4)

```bash
# Étape 1 : Télécharger le dataset (~1.9 GB, une seule fois)
python -m src.voc_downloader --data-dir data

# Étape 2 : Entraîner DeepLabV3+
python -m src.segmentation_trainer --data-dir data --epochs 30

# Évaluation uniquement (charge le meilleur checkpoint)
python -m src.segmentation_trainer --data-dir data --eval-only
```

Sortie : mIoU par classe + `data/results/seg_confusion_matrix.png`

---

## 🏗️ Architecture

### CIFAR-10 CNN (TP3)

```
Input (32,32,3) → Augmentation
  → Conv×2(32) + BN + MaxPool + Dropout(0.2)
  → Conv×2(64) + BN + MaxPool + Dropout(0.3)
  → Conv×2(128) + BN + MaxPool + Dropout(0.4)
  → Dense(128) + Dropout(0.5) → Softmax(10)
```

Callbacks : `EarlyStopping(patience=10)` · `ReduceLROnPlateau` · `ModelCheckpoint`

### DeepLabV3+ (TP4)

```
Image (3, 256, 256)
  → ResNet-50 backbone (pré-entraîné COCO)
  → ASPP (Atrous Spatial Pyramid Pooling)
  → Tête de classification (21 classes VOC)
  → Masque (256, 256)
```

- Mixed Precision (AMP) pour les GPUs CUDA
- Scheduler cosine annealing
- Early stopping sur mIoU validation

---

## 💡 Améliorations vs notebooks originaux

- **Checkpoint automatique** : le meilleur modèle est sauvegardé à chaque amélioration du mIoU (TP4) ou de la val_accuracy (TP3)
- **Matrice de confusion** : visualisation des erreurs du classifieur (ajout TP3)
- **Séparation des responsabilités** : Dataset / Trainer / Downloader dans des modules distincts
- **IoU par classe** : détail des performances sur chacune des 21 classes VOC

---

## 🔗 Liens

- Part of the **ARK-Brain** ecosystem
- [Pascal VOC 2012](http://host.robots.ox.ac.uk/pascal/VOC/) · [DeepLabV3+](https://arxiv.org/abs/1802.02611)
