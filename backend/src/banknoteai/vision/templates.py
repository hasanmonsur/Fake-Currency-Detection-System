"""Reference template bundles for sub-feature matching.

A bundle is a directory tree::

    data/templates/<bundle>/<feature_id>/01.jpg
    data/templates/<bundle>/<feature_id>/02.jpg

Bundles are imported from an *authorised* specimen source by
``tools/import_reference_dataset.py`` and are versioned independently of code.
If a bundle or feature directory is missing the pipeline reports the evidence as
``UNAVAILABLE`` -- never as a pass.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class TemplateRepository(Protocol):
    def load(self, bundle: str, feature_id: str) -> Sequence[np.ndarray]: ...

    def available(self, bundle: str) -> bool: ...


@dataclass(slots=True)
class FileSystemTemplateRepository:
    root: Path
    max_templates: int = 12

    def bundle_dir(self, bundle: str) -> Path:
        return self.root / bundle

    def available(self, bundle: str) -> bool:
        return (self.bundle_dir(bundle) / "manifest.json").is_file() or self.bundle_dir(
            bundle
        ).is_dir()

    def load(self, bundle: str, feature_id: str) -> Sequence[np.ndarray]:
        directory = self.bundle_dir(bundle) / feature_id
        if not directory.is_dir():
            return ()
        images: list[np.ndarray] = []
        for path in sorted(p for p in directory.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is not None:
                images.append(image)
            if len(images) >= self.max_templates:
                break
        return tuple(images)
