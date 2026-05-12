"""
voc_dataset.py — Dataset Pascal VOC 2012 avec augmentation Albumentations.
Source : TP4.ipynb (extrait)

Responsabilité : chargement, conversion masque couleur→classe, augmentation.
"""
import logging
from typing import Optional, Tuple

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets import VOCSegmentation

from src.utils import get_logger

logger = get_logger(__name__)

NUM_CLASSES = 21
IGNORE_INDEX = 255  # Pixels de bordure VOC ignorés par la loss

CLASS_NAMES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow", "diningtable", "dog",
    "horse", "motorbike", "person", "pottedplant", "sheep",
    "sofa", "train", "tvmonitor",
]

# Palette couleur officielle VOC (R, G, B) → index de classe
_VOC_COLORMAP = np.zeros((256, 3), dtype=np.uint8)
for i in range(21):
    idx, r, g, b = i, 0, 0, 0
    for j in range(8):
        r |= (((idx >> 0) & 1) << (7 - j))
        g |= (((idx >> 1) & 1) << (7 - j))
        b |= (((idx >> 2) & 1) << (7 - j))
        idx >>= 3
    _VOC_COLORMAP[i] = [r, g, b]

# LUT : RGB → index (lookup rapide)
_RGB_TO_CLASS = {tuple(rgb): i for i, rgb in enumerate(_VOC_COLORMAP[:21])}


def color_mask_to_class(mask_rgb: np.ndarray) -> np.ndarray:
    """
    Convertit un masque couleur VOC (H, W, 3) en masque de classes (H, W).

    Args:
        mask_rgb: Masque uint8 (H, W, 3).

    Returns:
        Masque int64 (H, W) avec valeurs 0-20 et IGNORE_INDEX pour les bordures.
    """
    h, w = mask_rgb.shape[:2]
    class_mask = np.full((h, w), IGNORE_INDEX, dtype=np.int64)
    for rgb, cls_idx in _RGB_TO_CLASS.items():
        match = np.all(mask_rgb == np.array(rgb, dtype=np.uint8), axis=-1)
        class_mask[match] = cls_idx
    return class_mask


_BASE_TRANSFORM = A.Compose([
    A.Resize(256, 256),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

_AUG_TRANSFORM = A.Compose([
    A.Resize(256, 256),
    A.HorizontalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=15, p=0.5),
    A.RandomBrightnessContrast(p=0.2),
    A.GaussianBlur(p=0.1),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])


class VOCSegDataset(Dataset):
    """
    Dataset Pascal VOC 2012 pour la segmentation sémantique.

    Args:
        root: Dossier racine contenant ``VOCdevkit/``.
        image_set: ``"train"`` ou ``"val"``.
        augment: Active l'augmentation de données (train uniquement).
    """

    def __init__(self, root: str, image_set: str = "train", augment: bool = False):
        try:
            self._voc = VOCSegmentation(
                root=root, year="2012", image_set=image_set, download=False
            )
        except RuntimeError as exc:
            raise RuntimeError(
                f"Dataset VOC introuvable dans {root}.\n"
                "Lancer d'abord : python -m src.voc_downloader"
            ) from exc

        self.transform = _AUG_TRANSFORM if augment else _BASE_TRANSFORM
        logger.info("VOCSegDataset — %s : %d images", image_set, len(self._voc))

    def __len__(self) -> int:
        return len(self._voc)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image_pil, mask_pil = self._voc[idx]
        image_np = np.array(image_pil.convert("RGB"))
        mask_rgb = np.array(mask_pil.convert("RGB"))
        mask_cls = color_mask_to_class(mask_rgb)

        augmented = self.transform(image=image_np, mask=mask_cls)
        return augmented["image"], torch.tensor(augmented["mask"], dtype=torch.long)
