"""
segmentation_trainer.py — Entraîneur pour la segmentation sémantique Pascal VOC.
Source : TP4.ipynb

Architecture : DeepLabV3+ (ResNet-50 backbone pré-entraîné, fine-tuning)
Métriques    : mIoU, F1 pixel, matrice de confusion
Optimisations: Mixed precision (AMP), checkpoint du meilleur modèle, scheduler cosine
"""
import logging
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from src.utils import get_logger
from src.voc_dataset import CLASS_NAMES, NUM_CLASSES, IGNORE_INDEX

logger = get_logger(__name__)

CHECKPOINT_DIR  = Path("data/checkpoints")
RESULTS_DIR     = Path("data/results")


class SegmentationTrainer:
    """
    Entraîneur complet pour DeepLabV3+ sur Pascal VOC 2012.

    Args:
        num_classes: Nombre de classes de segmentation (21 pour VOC).
        lr: Taux d'apprentissage initial.
        checkpoint_dir: Dossier de sauvegarde des checkpoints.
        use_amp: Active la précision mixte (AMP) — recommandé sur GPU.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        lr: float = 1e-4,
        checkpoint_dir: Path = CHECKPOINT_DIR,
        use_amp: bool = True,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Device : %s", self.device)

        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        self.model = self._build_model(num_classes)
        self.criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.scaler = GradScaler(enabled=use_amp and self.device.type == "cuda")
        self.use_amp = use_amp

        self.best_miou = 0.0
        self.best_path = checkpoint_dir / "best_model.pth"

    def _build_model(self, num_classes: int) -> nn.Module:
        """Charge DeepLabV3+ (ResNet-50, pré-entraîné COCO) et adapte la tête."""
        import torchvision.models.segmentation as seg_models

        model = seg_models.deeplabv3_resnet50(weights="DEFAULT")
        # Remplace la tête de classification pour VOC (21 classes)
        model.classifier[-1] = nn.Conv2d(256, num_classes, kernel_size=1)
        model.aux_classifier[-1] = nn.Conv2d(256, num_classes, kernel_size=1)
        return model.to(self.device)

    # ── Epoch ─────────────────────────────────────────────────────────────────

    def _train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0

        for images, masks in loader:
            images = images.to(self.device)
            masks  = masks.to(self.device)
            self.optimizer.zero_grad()

            with autocast(enabled=self.use_amp and self.device.type == "cuda"):
                output = self.model(images)
                loss   = self.criterion(output["out"], masks)
                if "aux" in output:
                    loss += 0.4 * self.criterion(output["aux"], masks)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            total_loss += loss.item()

        return total_loss / len(loader)

    @torch.no_grad()
    def _val_epoch(self, loader: DataLoader) -> Tuple[float, float]:
        """Retourne (val_loss, mIoU)."""
        self.model.eval()
        total_loss = 0.0
        intersection = np.zeros(NUM_CLASSES)
        union        = np.zeros(NUM_CLASSES)

        for images, masks in loader:
            images = images.to(self.device)
            masks  = masks.to(self.device)

            output = self.model(images)["out"]
            loss   = self.criterion(output, masks)
            total_loss += loss.item()

            preds = output.argmax(1).cpu().numpy()
            masks_np = masks.cpu().numpy()

            for cls in range(NUM_CLASSES):
                pred_cls = preds == cls
                true_cls = masks_np == cls
                intersection[cls] += (pred_cls & true_cls).sum()
                union[cls]        += (pred_cls | true_cls).sum()

        iou_per_class = np.divide(
            intersection, union, out=np.zeros_like(intersection), where=union > 0
        )
        miou = iou_per_class[union > 0].mean()
        return total_loss / len(loader), float(miou)

    # ── Entraînement complet ──────────────────────────────────────────────────

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 30,
        patience: int = 10,
    ) -> None:
        """
        Entraîne le modèle avec early stopping et sauvegarde du meilleur checkpoint.

        Args:
            train_loader: DataLoader d'entraînement.
            val_loader: DataLoader de validation.
            epochs: Nombre d'époques max.
            patience: Nombre d'époques sans amélioration avant arrêt.
        """
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs)
        patience_counter = 0

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_loss = self._train_epoch(train_loader)
            val_loss, miou = self._val_epoch(val_loader)
            scheduler.step()
            elapsed = time.time() - t0

            logger.info(
                "Epoch %3d/%d | train_loss=%.4f | val_loss=%.4f | mIoU=%.4f | %.1fs",
                epoch, epochs, train_loss, val_loss, miou, elapsed,
            )

            # Checkpoint si amélioration
            if miou > self.best_miou:
                self.best_miou = miou
                torch.save(self.model.state_dict(), self.best_path)
                logger.info("  ✅ Nouveau meilleur modèle sauvegardé (mIoU=%.4f)", miou)
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info("Early stopping à l'epoch %d.", epoch)
                    break

        logger.info("Entraînement terminé. Meilleur mIoU : %.4f", self.best_miou)

    # ── Évaluation finale ─────────────────────────────────────────────────────

    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        """
        Évalue le modèle (depuis le meilleur checkpoint) et génère la matrice de confusion.

        Returns:
            Dict {miou, iou_per_class (dict class→iou)}.
        """
        import matplotlib.pyplot as plt
        import seaborn as sns
        from sklearn.metrics import confusion_matrix

        logger.info("Chargement du meilleur checkpoint : %s", self.best_path)
        self.model.load_state_dict(torch.load(self.best_path, map_location=self.device))

        all_preds, all_masks = [], []
        intersection = np.zeros(NUM_CLASSES)
        union        = np.zeros(NUM_CLASSES)

        with torch.no_grad():
            for images, masks in loader:
                preds = self.model(images.to(self.device))["out"].argmax(1).cpu().numpy()
                masks_np = masks.numpy()
                all_preds.append(preds.flatten())
                all_masks.append(masks_np.flatten())
                for cls in range(NUM_CLASSES):
                    pred_cls = preds == cls
                    true_cls = masks_np == cls
                    intersection[cls] += (pred_cls & true_cls).sum()
                    union[cls]        += (pred_cls | true_cls).sum()

        iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        miou = iou[union > 0].mean()

        print(f"\nmIoU : {miou:.4f}\n")
        for i, name in enumerate(CLASS_NAMES):
            if union[i] > 0:
                print(f"  {name:15s} IoU={iou[i]:.4f}")

        # Matrice de confusion (sous-échantillonnage pour la lisibilité)
        preds_flat = np.concatenate(all_preds)
        masks_flat = np.concatenate(all_masks)
        valid = masks_flat != IGNORE_INDEX
        cm = confusion_matrix(masks_flat[valid], preds_flat[valid], labels=list(range(NUM_CLASSES)))

        fig, ax = plt.subplots(figsize=(16, 14))
        sns.heatmap(cm, annot=False, xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
        ax.set_xlabel("Prédit"); ax.set_ylabel("Réel")
        ax.set_title("Matrice de confusion — VOC Segmentation")
        plt.tight_layout()
        cm_path = RESULTS_DIR / "seg_confusion_matrix.png"
        plt.savefig(cm_path, dpi=120)
        logger.info("Matrice de confusion → %s", cm_path)
        plt.close()

        return {"miou": float(miou), "iou_per_class": dict(zip(CLASS_NAMES, iou.tolist()))}

    @classmethod
    def load_best(cls, checkpoint_path: Path = CHECKPOINT_DIR / "best_model.pth") -> "SegmentationTrainer":
        """Charge un trainer avec le meilleur checkpoint."""
        trainer = cls()
        trainer.model.load_state_dict(torch.load(checkpoint_path, map_location=trainer.device))
        logger.info("Modèle chargé depuis %s", checkpoint_path)
        return trainer


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    from torch.utils.data import DataLoader
    from src.voc_dataset import VOCSegDataset

    parser = argparse.ArgumentParser(description="Entraîneur segmentation VOC")
    parser.add_argument("--data-dir", default="data", help="Dossier racine du dataset VOC")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    train_ds = VOCSegDataset(args.data_dir, image_set="train", augment=True)
    val_ds   = VOCSegDataset(args.data_dir, image_set="val",   augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=2)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=2)

    trainer = SegmentationTrainer(lr=args.lr)

    if not args.eval_only:
        trainer.train(train_loader, val_loader, epochs=args.epochs)

    results = trainer.evaluate(val_loader)
    print(f"\nmIoU final : {results['miou']:.4f}")
