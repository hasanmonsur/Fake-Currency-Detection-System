"""Note localization (background removal) and white-balance preprocessing."""

import cv2
import numpy as np

from banknoteai.vision.preprocess import ImagePreprocessor


def _rotated_note() -> np.ndarray:
    image = np.zeros((400, 560, 3), dtype=np.uint8)
    # A bright quadrilateral "note" rotated on a dark background.
    points = np.array([[90, 70], [500, 40], [470, 330], [60, 350]], dtype=np.int32)
    cv2.fillPoly(image, [points], (235, 235, 235))
    cv2.circle(image, (280, 190), 28, (30, 30, 30), -1)
    return image


def test_localization_warps_note_and_removes_background():
    preprocessor = ImagePreprocessor(canonical_size=(560, 400))
    processed = preprocessor.process(_rotated_note())
    assert processed.localized is True
    assert processed.localization_fraction > 0.25
    # Warped frame is all note paper (bright), including corners — the dark
    # surrounding background of the original frame is gone. (The dark circle
    # drawn at the note centre must remain dark, proving content survived.)
    assert processed.bgr[60, 80].mean() > 100
    assert processed.bgr[8, 8].mean() > 100
    assert processed.bgr[200, 280].mean() < 80


def test_localization_falls_back_on_uniform_image():
    preprocessor = ImagePreprocessor(canonical_size=(320, 200))
    processed = preprocessor.process(np.full((200, 320, 3), 128, dtype=np.uint8))
    assert processed.localized is False
    assert processed.bgr.shape == (200, 320, 3)


def test_localization_can_be_disabled():
    preprocessor = ImagePreprocessor(canonical_size=(560, 400), localize=False)
    processed = preprocessor.process(_rotated_note())
    assert processed.localized is False
    assert processed.bgr[8, 8].mean() < 60  # dark background retained


def test_white_balance_reduces_channel_cast():
    # Strong red cast: BGR means far apart before balancing.
    image = np.zeros((200, 320, 3), dtype=np.uint8)
    image[:] = (60, 90, 210)
    preprocessor = ImagePreprocessor(canonical_size=(320, 200), localize=False)
    processed = preprocessor.process(image)
    means = processed.bgr.reshape(-1, 3).mean(axis=0)
    assert float(means.max() - means.min()) < 40.0


def test_white_balance_can_be_disabled():
    image = np.zeros((200, 320, 3), dtype=np.uint8)
    image[:] = (60, 90, 210)
    preprocessor = ImagePreprocessor(canonical_size=(320, 200), localize=False, white_balance=False)
    processed = preprocessor.process(image)
    means = processed.bgr.reshape(-1, 3).mean(axis=0)
    assert float(means.max() - means.min()) > 100.0
