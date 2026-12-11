from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from banknoteai.domain.enums import CaptureChannel, DeviceStatus, EvidenceKind, EvidenceStatus
from banknoteai.domain.errors import DeviceError
from banknoteai.domain.models import CurrencyProfile, FeatureSpec
from banknoteai.hardware import Measurement, acquire_required
from banknoteai.vision.onnx import OnnxRuntime
from banknoteai.vision.pipeline import VisionPipeline


def test_hardware_requires_capability_and_calibration():
    class Device:
        channels = frozenset({CaptureChannel.RGB_FRONT})

        def status(self):
            return DeviceStatus.OK

        def capture(self, channel):
            return Measurement(channel, b"fixture", "image/png", datetime.now(timezone.utc), "")

    device = Device()
    with pytest.raises(DeviceError, match="lacks"):
        acquire_required(device, (CaptureChannel.UV,))
    with pytest.raises(DeviceError, match="uncalibrated"):
        acquire_required(device, (CaptureChannel.RGB_FRONT,))


def test_verifier_crash_returns_inconclusive_and_sensor_never_uses_rgb():
    class BrokenTemplates:
        def load(self, *args):
            raise ValueError("test missing template")

    features = (
        FeatureSpec("broken", "Broken", EvidenceKind.TEMPLATE_MATCH),
        FeatureSpec("uv", "UV", EvidenceKind.TEMPLATE_MATCH, channel=CaptureChannel.UV),
    )
    profile = CurrencyProfile("TEST", 1, "fixture", "test", features=features)
    outcome = VisionPipeline(BrokenTemplates(), enable_ocr=False).verify(
        profile, np.zeros((200, 400, 3), dtype=np.uint8)
    )
    assert outcome.by_id()["broken"].status is EvidenceStatus.INCONCLUSIVE
    assert outcome.by_id()["uv"].status is EvidenceStatus.UNAVAILABLE


def test_onnx_cpu_preprocessing_and_output_contract(monkeypatch, tmp_path):
    import onnxruntime

    observed = {}

    class Session:
        def __init__(self, path, *, sess_options, providers):
            observed["providers"] = providers

        def get_inputs(self):
            return [SimpleNamespace(name="image", type="tensor(float)", shape=[1, 3, 4, 8])]

        def get_outputs(self):
            return [SimpleNamespace(name="scores")]

        def run(self, names, inputs):
            observed["tensor"] = inputs["image"]
            return [np.array([[0.25, 0.75]])]

    monkeypatch.setattr(onnxruntime, "InferenceSession", Session)
    manifest = {
        "name": "unit-test",
        "version": "1",
        "runtime": {"size": [8, 4], "labels": ["a", "b"]},
    }
    runtime = OnnxRuntime(tmp_path / "fixture.onnx", manifest)
    image = np.zeros((10, 20, 3), dtype=np.uint8)
    image[:, :, 2] = 255
    assert runtime.classify(image) == {"a": 0.25, "b": 0.75}
    assert observed["providers"] == ["CPUExecutionProvider"]
    assert observed["tensor"].shape == (1, 3, 4, 8)
    assert np.all(observed["tensor"][:, 0] == 1)
    with pytest.raises(ValueError, match="one calibrated"):
        runtime.score(image)
