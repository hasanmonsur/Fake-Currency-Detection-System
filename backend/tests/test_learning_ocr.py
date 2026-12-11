"""OCR reading and manual-learning sample lifecycle."""

import cv2
import numpy as np
import pytest
from test_api import bootstrap, login

from banknoteai.vision.ocr import (
    _shared_digit_suffix,
    consensus_merge,
    contains_bengali,
    extract_serial_candidates,
    merge_ocr_lines,
    normalize_digits,
    suggest_denominations,
)


def test_serial_candidates_normalize_bengali_digits_and_dedupe():
    assert normalize_digits("এবি১২৩৪৫৬") == "এবি123456"
    candidates = extract_serial_candidates("Serial AB১২৩৪৫৬ ref 987654321 AB123456")
    assert candidates[0] == "AB123456"
    assert candidates.count("AB123456") == 1
    assert "987654321" in candidates


def _text_png() -> bytes:
    image = np.full((72, 192), 255, dtype=np.uint8)
    cv2.putText(image, "AB123456", (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2)
    ok, encoded = cv2.imencode(".png", image, params=[cv2.IMWRITE_PNG_COMPRESSION, 9])
    assert ok
    data = encoded.tobytes()
    assert len(data) <= 1024, len(data)  # conftest upload bound
    return data


def _blank_png() -> bytes:
    ok, encoded = cv2.imencode(".png", np.zeros((32, 64, 3), dtype=np.uint8))
    assert ok
    return encoded.tobytes()


def _authed(client):
    bootstrap(client)
    client.headers["Authorization"] = "Bearer " + login(client)["access_token"]


def test_ocr_endpoint_returns_lines_structure(client):
    _authed(client)
    response = client.post(
        "/api/v1/ocr/read", files={"file": ("note.png", _text_png(), "image/png")}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert (
        body["engine"] in {"rapidocr", "unavailable"}
        or "rapidocr" in body["engine"]
        or "easyocr" in body["engine"]
    )
    assert isinstance(body["lines"], list)
    assert isinstance(body["serial_candidates"], list)
    assert isinstance(body["denominations"], list)
    if "rapidocr" in body["engine"]:
        assert body["text"]  # rendered text should be read by the bundled OCR models


def _line(text, confidence, box, engine="easyocr"):
    return {"text": text, "confidence": confidence, "box": box, "engine": engine}


def test_merge_bengali_line_replaces_overlapping_latin():
    primary = [_line("5100", 0.63, [[0, 0], [50, 0], [50, 20], [0, 20]], "rapidocr")]
    extra = [_line("বাংলাদেশ", 0.8, [[2, 2], [48, 2], [48, 18], [2, 18]])]
    merged = merge_ocr_lines(primary, extra)
    assert [line["text"] for line in merged] == ["বাংলাদেশ"]
    assert merged[0]["engine"] == "easyocr"


def test_merge_drops_low_confidence_and_duplicates():
    primary = [_line("AB123456", 0.9, [[0, 0], [60, 0], [60, 20], [0, 20]], "rapidocr")]
    extra = [
        _line("বাংলা", 0.1, [[0, 30], [40, 30], [40, 48], [0, 48]]),  # low-conf Bengali dropped
        _line(
            "noise words", 0.4, [[0, 60], [60, 60], [60, 78], [0, 78]]
        ),  # low-conf English dropped
        _line("AB123456", 0.99, [[0, 0], [60, 0], [60, 20], [0, 20]]),  # duplicate text dropped
        _line("clear english extra", 0.85, [[0, 90], [80, 90], [80, 108], [0, 108]]),  # kept
    ]
    merged = merge_ocr_lines(primary, extra)
    texts = [line["text"] for line in merged]
    assert texts == ["AB123456", "clear english extra"]


def test_contains_bengali_detection():
    assert contains_bengali("বাংলাদেশ ব্যাংক")
    assert contains_bengali("mixed ১০০ text")
    assert not contains_bengali("BANGLADESH BANK 100")


def _box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def test_consensus_majority_fixes_digit_error():
    lines = [
        _line("5100", 0.6, _box(0, 0, 60, 20), "rapidocr"),
        _line("500", 0.9, _box(1, 1, 59, 19), "rapidocr"),
        _line("500", 0.8, _box(0, 0, 61, 21), "rapidocr"),
    ]
    merged = consensus_merge(lines)
    assert len(merged) == 1
    assert merged[0]["text"] == "500"
    assert merged[0]["agreement"] == 2
    assert merged[0]["cluster_size"] == 3


def test_consensus_drops_singleton_junk():
    lines = [
        _line("G00", 0.2, _box(0, 0, 40, 15), "rapidocr"),
        _line("AB123456", 0.95, _box(0, 30, 80, 50), "rapidocr"),
        _line("AB123456", 0.9, _box(1, 31, 79, 49), "rapidocr"),
    ]
    merged = consensus_merge(lines)
    assert [line["text"] for line in merged] == ["AB123456"]


def test_consensus_bengali_read_wins_serial_cluster():
    # Latin passes misread Bengali serial digits; the bn recognizer's Bengali
    # reading of the same region must win the cluster despite fewer votes.
    lines = [
        _line("71359147", 0.9, _box(10, 100, 110, 120), "rapidocr"),
        _line("71359147", 0.85, _box(11, 101, 109, 119), "rapidocr"),
        _line("ঝ১৩৫৯১৪৭", 0.7, _box(10, 100, 110, 120), "easyocr"),
    ]
    merged = consensus_merge(lines)
    assert len(merged) == 1
    assert merged[0]["text"] == "ঝ১৩৫৯১৪৭"
    assert merged[0]["engine"] == "easyocr"


def test_denomination_suggestions_unique_snap_only():
    suggestions = suggest_denominations("5100 taka 500 and 5010 notes")
    by_raw = {s["raw"]: s for s in suggestions}
    assert by_raw["500"] == {"raw": "500", "suggested": 500, "exact": True}
    assert by_raw["5010"]["suggested"] == 500 and by_raw["5010"]["exact"] is False
    assert "5100" not in by_raw  # ambiguous (500 and 100 both distance 1) -> no guess


def test_serial_candidates_accept_bengali_prefix():
    candidates = extract_serial_candidates("নোট ঝ১৩৫৯১৪৭ শেষ")
    assert any(c.endswith("1359147") for c in candidates)


def test_shared_digit_suffix_recovers_serial_core():
    assert _shared_digit_suffix(["71359147", "??1359147", "??1359107"]) == "1359147"
    assert _shared_digit_suffix(["71359147", "41359147"]) == "1359147"
    assert _shared_digit_suffix(["71359147"]) is None
    merged = consensus_merge(
        [
            _line("71359147", 0.9, _box(0, 0, 80, 20), "rapidocr"),
            _line("??1359147", 0.89, _box(1, 1, 81, 21), "rapidocr"),
        ]
    )
    assert merged[0]["variants"] == ["71359147", "??1359147"]


def test_learning_sample_create_list_image_and_export(client):
    _authed(client)
    created = client.post(
        "/api/v1/learning/samples",
        files={"file": ("note.png", _text_png(), "image/png")},
        data={
            "profile_key": "BDT:100:2023",
            "authenticity": "unknown",
            "side": "front",
            "physical_note_id": "BD-DEMO-001",
            "note": "unlabeled demo fixture",
        },
    )
    assert created.status_code == 201, created.text
    sample = created.json()
    assert sample["profile_key"] == "BDT:100:2023"
    assert sample["physical_note_id"] == "BD-DEMO-001"

    duplicate = client.post(
        "/api/v1/learning/samples",
        files={"file": ("note.png", _text_png(), "image/png")},
        data={"profile_key": "BDT:100:2023", "authenticity": "genuine"},
    )
    assert duplicate.status_code == 400

    listed = client.get("/api/v1/learning/samples?profile_key=BDT:100:2023")
    assert listed.status_code == 200
    assert [s["id"] for s in listed.json()] == [sample["id"]]

    image = client.get(f"/api/v1/learning/{sample['id']}/image")
    assert image.status_code == 200
    assert image.content[:8] == b"\x89PNG\r\n\x1a\n"

    exported = client.post("/api/v1/learning/export", json={"profile_key": "BDT:100:2023"})
    assert exported.status_code == 200, exported.text
    body = exported.json()
    assert body["samples"] == 1
    assert body["audit"]["integrity_ok"] is True
    # One sample cannot satisfy every split/label eligibility rule yet — reported honestly.
    assert body["audit"]["training_metadata_checks_passed"] is False
    assert client.get("/api/v1/audit/verify").json()["ok"] is True


def test_learning_sample_validation(client):
    _authed(client)
    bad_label = client.post(
        "/api/v1/learning/samples",
        files={"file": ("note.png", _blank_png(), "image/png")},
        data={"profile_key": "BDT:100:2023", "authenticity": "maybe"},
    )
    assert bad_label.status_code == 400
    not_image = client.post(
        "/api/v1/learning/samples",
        files={"file": ("note.png", b"not an image", "image/png")},
        data={"profile_key": "BDT:100:2023", "authenticity": "unknown"},
    )
    assert not_image.status_code == 400


@pytest.mark.parametrize("authenticity", ["genuine", "counterfeit", "unknown"])
def test_learning_accepts_all_labels(client, authenticity):
    _authed(client)
    created = client.post(
        "/api/v1/learning/samples",
        files={"file": ("note.png", _blank_png(), "image/png")},
        data={
            "profile_key": "BDT:500:2023",
            "authenticity": authenticity,
            "physical_note_id": f"BD-{authenticity}-1",
        },
    )
    assert created.status_code == 201, created.text
