"""Magnetic/thickness measurement transport and channel-routed verification."""

import cv2
import numpy as np
from test_api import bootstrap, login

from banknoteai.domain.enums import CaptureChannel, EvidenceKind, EvidenceStatus
from banknoteai.domain.models import CurrencyProfile, FeatureSpec
from banknoteai.vision.pipeline import VisionPipeline


def _profile() -> CurrencyProfile:
    return CurrencyProfile(
        "TEST",
        1,
        "A",
        "1",
        features=(
            FeatureSpec(
                "mag.peak",
                "Magnetic ink peak",
                EvidenceKind.MAGNETIC,
                mandatory=True,
                channel=CaptureChannel.MAGNETIC,
                params={"field": "peak", "min_value": 10.0, "max_value": 50.0, "unit": "mV"},
            ),
            FeatureSpec(
                "thick.mean",
                "Note thickness",
                EvidenceKind.THICKNESS,
                mandatory=False,
                channel=CaptureChannel.THICKNESS,
                params={"field": "mean_um", "min_value": 70.0, "max_value": 110.0, "unit": "µm"},
            ),
            FeatureSpec(
                "uv.mark",
                "UV marking",
                EvidenceKind.TEMPLATE_MATCH,
                mandatory=False,
                channel=CaptureChannel.UV,
                params={"min_avg_ssim": 0.9, "max_ssim_override": 0.99},
            ),
        ),
    )


class _FakeTemplates:
    def __init__(self, images):
        self.images = images

    def load(self, bundle, feature_id):
        return self.images


def _images():
    rng = np.random.default_rng(3)
    rgb = rng.integers(80, 200, (300, 600, 3), dtype=np.uint8)
    uv = rng.integers(0, 255, (300, 600, 3), dtype=np.uint8)
    return rgb, uv


def _evidence_by_id(profile, **kwargs):
    rgb, uv = _images()
    pipeline = VisionPipeline(_FakeTemplates((uv,)), enable_ocr=False)
    if "uv" in kwargs:
        kwargs.pop("uv")
    outcome = pipeline.verify(profile, rgb, **kwargs)
    return {e.feature_id: e for e in outcome.evidence}


def test_numeric_measurements_pass_in_range():
    evidence = _evidence_by_id(
        _profile(),
        measurements={
            CaptureChannel.MAGNETIC: {"peak": 25.0},
            CaptureChannel.THICKNESS: {"mean_um": 90.0},
        },
        channel_images={CaptureChannel.UV: _images()[1]},
    )
    assert evidence["mag.peak"].status is EvidenceStatus.PASS
    assert evidence["thick.mean"].status is EvidenceStatus.PASS


def test_numeric_measurement_fails_out_of_range():
    evidence = _evidence_by_id(_profile(), measurements={CaptureChannel.MAGNETIC: {"peak": 500.0}})
    assert evidence["mag.peak"].status is EvidenceStatus.FAIL
    assert "500" in evidence["mag.peak"].detail


def test_missing_measurements_and_channel_images_are_unavailable():
    evidence = _evidence_by_id(_profile())
    assert evidence["mag.peak"].status is EvidenceStatus.UNAVAILABLE
    assert evidence["thick.mean"].status is EvidenceStatus.UNAVAILABLE
    assert evidence["uv.mark"].status is EvidenceStatus.UNAVAILABLE
    assert "cannot substitute" in evidence["uv.mark"].detail


def test_missing_field_and_missing_range_are_inconclusive():
    evidence = _evidence_by_id(_profile(), measurements={CaptureChannel.MAGNETIC: {"other": 1.0}})
    assert evidence["mag.peak"].status is EvidenceStatus.INCONCLUSIVE

    profile = CurrencyProfile(
        "TEST",
        1,
        "A",
        "1",
        features=(
            FeatureSpec(
                "mag.any",
                "Magnetic present",
                EvidenceKind.MAGNETIC,
                channel=CaptureChannel.MAGNETIC,
                params={"field": "peak"},
            ),
        ),
    )
    evidence = _evidence_by_id(profile, measurements={CaptureChannel.MAGNETIC: {"peak": 5.0}})
    assert evidence["mag.any"].status is EvidenceStatus.INCONCLUSIVE


def test_uv_template_verifies_against_uv_frame_only():
    from banknoteai.vision.preprocess import ImagePreprocessor

    rgb, uv = _images()
    # Production templates are crops from the same channel preprocessing pipeline.
    uv_template = ImagePreprocessor().process(uv).blurred
    pipeline = VisionPipeline(_FakeTemplates((uv_template,)), enable_ocr=False)
    outcome = pipeline.verify(_profile(), rgb, channel_images={CaptureChannel.UV: uv})
    by_id = {e.feature_id: e for e in outcome.evidence}
    assert by_id["uv.mark"].status is EvidenceStatus.PASS


def _tiny_png() -> bytes:
    ok, encoded = cv2.imencode(".png", np.zeros((32, 64, 3), dtype=np.uint8))
    assert ok
    return encoded.tobytes()


def _enrol(client, name, serial, channels):
    response = client.post(
        "/api/v1/devices/",
        json={"name": name, "serial_number": serial, "channels": channels},
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_measurement_transport_over_capture_api(client):
    bootstrap(client)
    client.headers["Authorization"] = "Bearer " + login(client)["access_token"]

    device = _enrol(
        client, "Multi-sensor demo", "SN-SENSOR-1", ["RGB_FRONT", "MAGNETIC", "THICKNESS"]
    )
    api_key = device["key_hash"]  # enrolment response carries the one-time secret here
    started = client.post(
        "/api/v1/captures/",
        json={"device_id": device["id"], "profile_key": "BDT:500:2023"},
        headers={"X-Device-Key": api_key},
    )
    assert started.status_code == 201, started.text
    session_id = started.json()["id"]

    frame = client.post(
        f"/api/v1/captures/{session_id}/frames?channel=RGB_FRONT",
        files={"file": ("note.png", _tiny_png(), "image/png")},
    )
    assert frame.status_code == 201, frame.text

    measured = client.post(
        f"/api/v1/captures/{session_id}/measurements",
        json={
            "channel": "MAGNETIC",
            "values": {"peak": 42.0, "rms": 3.5},
            "calibration_id": "CAL-2026-01",
        },
    )
    assert measured.status_code == 201, measured.text

    duplicate = client.post(
        f"/api/v1/captures/{session_id}/measurements",
        json={"channel": "MAGNETIC", "values": {"peak": 1.0}, "calibration_id": "CAL-2026-01"},
    )
    assert duplicate.status_code == 400

    wrong_channel = client.post(
        f"/api/v1/captures/{session_id}/measurements",
        json={"channel": "UV", "values": {"peak": 1.0}, "calibration_id": "CAL-2026-01"},
    )
    assert wrong_channel.status_code == 400

    assert client.post(f"/api/v1/captures/{session_id}/complete").status_code == 200
    analyzed = client.post(f"/api/v1/captures/{session_id}/analyze")
    assert analyzed.status_code == 200, analyzed.text
    # The scaffold profile declares no magnetic feature, but the measurement is retained evidence.
    assert len(analyzed.json()["evidence_refs"]) >= 2
    assert analyzed.json()["result"] != "PASS"  # screening build can never authenticate


def test_measurement_rejected_for_device_without_channel(client):
    bootstrap(client)
    client.headers["Authorization"] = "Bearer " + login(client)["access_token"]

    device = _enrol(client, "RGB only", "SN-RGB-ONLY", ["RGB_FRONT"])
    started = client.post(
        "/api/v1/captures/",
        json={"device_id": device["id"], "profile_key": "BDT:500:2023"},
        headers={"X-Device-Key": device["key_hash"]},
    )
    assert started.status_code == 201, started.text
    session_id = started.json()["id"]

    measured = client.post(
        f"/api/v1/captures/{session_id}/measurements",
        json={"channel": "THICKNESS", "values": {"mean_um": 95.0}, "calibration_id": "CAL-1"},
    )
    assert measured.status_code == 400
    assert "does not support" in measured.json()["error"]


def test_measurement_requires_calibration_id(client):
    bootstrap(client)
    client.headers["Authorization"] = "Bearer " + login(client)["access_token"]
    device = _enrol(client, "Calibrated", "SN-CAL-1", ["RGB_FRONT", "MAGNETIC"])
    started = client.post(
        "/api/v1/captures/",
        json={"device_id": device["id"], "profile_key": "BDT:500:2023"},
        headers={"X-Device-Key": device["key_hash"]},
    )
    session_id = started.json()["id"]
    measured = client.post(
        f"/api/v1/captures/{session_id}/measurements",
        json={"channel": "MAGNETIC", "values": {"peak": 1.0}, "calibration_id": "   "},
    )
    assert measured.status_code == 400
