"""OCR reading and manual-learning sample lifecycle."""

import cv2
import numpy as np
import pytest
from test_api import bootstrap, login

from banknoteai.vision.ocr import extract_serial_candidates, normalize_digits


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
    assert body["engine"] in {"rapidocr", "unavailable"}
    assert isinstance(body["lines"], list)
    assert isinstance(body["serial_candidates"], list)
    if body["engine"] == "rapidocr":
        assert body["text"]  # rendered text should be read by the bundled OCR models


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
