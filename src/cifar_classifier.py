"""
cifar_classifier.py — Classifieur CNN sur CIFAR-10 (Keras/TensorFlow).
Source : TP3.ipynb

Architecture : 3 blocs Conv2D×2 + BatchNorm + MaxPool + Dropout → Dense(128) → Dense(10)
Améliorations vs notebook :
  - Classe CIFARClassifier (POO)
  - Sauvegarde du meilleur modèle (ModelCheckpoint)
  - Matrice de confusion + rapport de classification
  - Export du graphe d'entraînement
"""
import logging
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from src.utils import get_logger

logger = get_logger(__name__)

CLASS_NAMES = [
    "avion", "automobile", "oiseau", "chat", "cerf",
    "chien", "grenouille", "cheval", "bateau", "camion",
]
CHECKPOINT_PATH  = Path("data/checkpoints/cifar_best.keras")
RESULTS_DIR      = Path("data/results")


class CIFARClassifier:
    """
    Classifieur CNN pour CIFAR-10.

    Args:
        checkpoint_path: Chemin de sauvegarde du meilleur modèle.
    """

    def __init__(self, checkpoint_path: Path = CHECKPOINT_PATH):
        self.checkpoint_path = checkpoint_path
        self.model = None
        self.history = None

    # ── Données ───────────────────────────────────────────────────────────────

    @staticmethod
    def load_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Charge CIFAR-10 depuis Keras, normalise en [0, 1].

        Returns:
            Tuple (train_images, train_labels, test_images, test_labels).
        """
        from tensorflow.keras import datasets
        (x_train, y_train), (x_test, y_test) = datasets.cifar10.load_data()
        x_train, x_test = x_train / 255.0, x_test / 255.0
        logger.info("CIFAR-10 chargé — train: %s, test: %s", x_train.shape, x_test.shape)
        return x_train, y_train, x_test, y_test

    # ── Architecture ──────────────────────────────────────────────────────────

    def build_model(self) -> None:
        """Construit le modèle CNN avec augmentation de données."""
        import tensorflow as tf
        from tensorflow.keras import layers, models, regularizers

        L2 = 1e-4

        self.model = models.Sequential([
            layers.Input(shape=(32, 32, 3)),

            # Augmentation (active uniquement pendant l'entraînement)
            tf.keras.Sequential([
                layers.RandomFlip("horizontal"),
                layers.RandomRotation(0.1),
                layers.RandomZoom(0.1),
            ], name="augmentation"),

            # Bloc 1 — 32 filtres
            layers.Conv2D(32, 3, activation="relu", padding="same", kernel_regularizer=regularizers.l2(L2)),
            layers.BatchNormalization(),
            layers.Conv2D(32, 3, activation="relu", padding="same", kernel_regularizer=regularizers.l2(L2)),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2),
            layers.Dropout(0.2),

            # Bloc 2 — 64 filtres
            layers.Conv2D(64, 3, activation="relu", padding="same", kernel_regularizer=regularizers.l2(L2)),
            layers.BatchNormalization(),
            layers.Conv2D(64, 3, activation="relu", padding="same", kernel_regularizer=regularizers.l2(L2)),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2),
            layers.Dropout(0.3),

            # Bloc 3 — 128 filtres
            layers.Conv2D(128, 3, activation="relu", padding="same", kernel_regularizer=regularizers.l2(L2)),
            layers.BatchNormalization(),
            layers.Conv2D(128, 3, activation="relu", padding="same", kernel_regularizer=regularizers.l2(L2)),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2),
            layers.Dropout(0.4),

            layers.Flatten(),
            layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(L2)),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(10, activation="softmax"),
        ])

        self.model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        logger.info("Modèle construit — %d paramètres", self.model.count_params())

    # ── Entraînement ──────────────────────────────────────────────────────────

    def train(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 50,
        batch_size: int = 64,
    ) -> None:
        """
        Entraîne le modèle avec EarlyStopping, ReduceLROnPlateau et ModelCheckpoint.

        Args:
            x_train, y_train: Données d'entraînement.
            x_val, y_val: Données de validation.
            epochs: Nombre d'époques max.
            batch_size: Taille de batch.
        """
        from tensorflow.keras import callbacks

        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        cbs = [
            callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
            callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.1, patience=5, min_lr=1e-6),
            callbacks.ModelCheckpoint(
                str(self.checkpoint_path),
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1,
            ),
        ]

        self.history = self.model.fit(
            x_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(x_val, y_val),
            callbacks=cbs,
            verbose=1,
        )
        logger.info("✅ Entraînement terminé — meilleur modèle → %s", self.checkpoint_path)

    # ── Évaluation ────────────────────────────────────────────────────────────

    def evaluate(self, x_test: np.ndarray, y_test: np.ndarray) -> dict:
        """
        Évalue le modèle et génère la matrice de confusion.

        Args:
            x_test, y_test: Données de test.

        Returns:
            Dict {accuracy, loss, classification_report}.
        """
        import matplotlib.pyplot as plt
        import seaborn as sns
        from sklearn.metrics import classification_report, confusion_matrix

        loss, acc = self.model.evaluate(x_test, y_test, verbose=0)
        logger.info("Test — Loss : %.4f | Accuracy : %.4f", loss, acc)

        y_pred = np.argmax(self.model.predict(x_test, verbose=0), axis=1)
        y_true = y_test.flatten()

        report = classification_report(y_true, y_pred, target_names=CLASS_NAMES)
        print(f"\nAccuracy : {acc:.4f}\n\n{report}")

        # Matrice de confusion
        cm = confusion_matrix(y_true, y_pred)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt="d", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel")
        ax.set_title("Matrice de confusion — CIFAR-10")
        plt.tight_layout()
        cm_path = RESULTS_DIR / "confusion_matrix.png"
        plt.savefig(cm_path, dpi=150)
        logger.info("Matrice de confusion → %s", cm_path)
        plt.close()

        return {"accuracy": acc, "loss": loss, "report": report}

    def plot_history(self) -> None:
        """Génère et sauvegarde les courbes d'entraînement."""
        import matplotlib.pyplot as plt

        if self.history is None:
            logger.warning("Aucun historique d'entraînement disponible.")
            return

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].plot(self.history.history["accuracy"], label="Train")
        axes[0].plot(self.history.history["val_accuracy"], label="Validation")
        axes[0].set_title("Précision")
        axes[0].legend()

        axes[1].plot(self.history.history["loss"], label="Train")
        axes[1].plot(self.history.history["val_loss"], label="Validation")
        axes[1].set_title("Loss")
        axes[1].legend()

        plt.tight_layout()
        hist_path = RESULTS_DIR / "training_history.png"
        plt.savefig(hist_path, dpi=150)
        logger.info("Historique → %s", hist_path)
        plt.close()

    # ── Chargement ───────────────────────────────────────────────────────────

    @classmethod
    def load(cls, checkpoint_path: Path = CHECKPOINT_PATH) -> "CIFARClassifier":
        """Charge un modèle sauvegardé depuis un checkpoint."""
        from tensorflow.keras.models import load_model

        instance = cls(checkpoint_path=checkpoint_path)
        instance.model = load_model(str(checkpoint_path))
        logger.info("Modèle chargé depuis %s", checkpoint_path)
        return instance


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Classifieur CIFAR-10")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-only", action="store_true", help="Évalue le checkpoint existant")
    args = parser.parse_args()

    clf = CIFARClassifier()
    x_train, y_train, x_test, y_test = CIFARClassifier.load_data()

    if args.eval_only:
        clf = CIFARClassifier.load()
    else:
        clf.build_model()
        clf.train(x_train, y_train, x_test, y_test, epochs=args.epochs, batch_size=args.batch_size)
        clf.plot_history()

    clf.evaluate(x_test, y_test)
