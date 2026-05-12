"""
voc_downloader.py — Téléchargement et extraction automatique de Pascal VOC 2012.
Source : TP4.ipynb (PascalVOCDownloader)

Usage : python -m src.voc_downloader --data-dir data
"""
import logging
import os
import tarfile
from pathlib import Path

import requests
from tqdm import tqdm

from src.utils import get_logger

logger = get_logger(__name__)

VOC_URL  = "http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar"
VOC_SIZE = 1_940_000_000  # ~1.9 GB


def download_voc(data_dir: str = "data") -> str:
    """
    Télécharge et extrait Pascal VOC 2012 si absent.

    Args:
        data_dir: Dossier de destination.

    Returns:
        Chemin vers ``VOCdevkit/VOC2012``.
    """
    voc_path = Path(data_dir) / "VOCdevkit" / "VOC2012"

    if voc_path.exists():
        logger.info("✅ Dataset déjà disponible : %s", voc_path)
        return str(voc_path)

    Path(data_dir).mkdir(parents=True, exist_ok=True)
    tar_path = Path(data_dir) / "VOCtrainval_11-May-2012.tar"

    if not tar_path.exists():
        logger.info("Téléchargement de Pascal VOC 2012 (~1.9 GB)…")
        _download_with_progress(VOC_URL, tar_path)

    logger.info("Extraction de l'archive…")
    with tarfile.open(tar_path) as tar:
        tar.extractall(path=data_dir)

    if not voc_path.exists():
        raise RuntimeError("Extraction échouée — structure de dossier incorrecte.")

    logger.info("✅ Dataset prêt : %s", voc_path)
    return str(voc_path)


def _download_with_progress(url: str, dest: Path) -> None:
    """Télécharge un fichier avec une barre de progression tqdm."""
    try:
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()
        total = int(response.headers.get("content-length", VOC_SIZE))

        with open(dest, "wb") as f, tqdm(
            desc=dest.name, total=total, unit="B", unit_scale=True, unit_divisor=1024
        ) as bar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
    except Exception as exc:
        if dest.exists():
            dest.unlink()
        raise RuntimeError(f"Téléchargement échoué : {exc}") from exc


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Télécharge Pascal VOC 2012")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    download_voc(args.data_dir)
