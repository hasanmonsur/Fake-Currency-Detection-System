"""CPU inference for approved, signed ONNX artifacts with an explicit input contract."""

from pathlib import Path

import cv2
import numpy as np


class OnnxRuntime:
    def __init__(self, path: Path, manifest: dict):
        import onnxruntime as ort

        self.name = f"{manifest['name']}:{manifest['version']}"
        self.config = manifest["runtime"]
        self.width, self.height = (int(v) for v in self.config["size"])
        if not (1 <= self.width <= 4096 and 1 <= self.height <= 4096):
            raise ValueError("invalid model input size")
        self.mean = np.asarray(self.config.get("mean", [0, 0, 0]), dtype=np.float32)
        self.std = np.asarray(self.config.get("std", [1, 1, 1]), dtype=np.float32)
        if self.mean.shape != (3,) or self.std.shape != (3,) or not np.all(self.std > 0):
            raise ValueError("normalization must specify three positive standard deviations")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or inputs[0].type != "tensor(float)":
            raise ValueError("only single float32 NCHW image inputs are supported")
        self.input_name = inputs[0].name
        self.output_name = self.config.get("output_name", self.session.get_outputs()[0].name)

    def _run(self, image_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(cv2.resize(image_bgr, (self.width, self.height)), cv2.COLOR_BGR2RGB)
        tensor = (rgb.astype(np.float32) / 255.0 - self.mean) / self.std
        tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])
        values = np.asarray(
            self.session.run([self.output_name], {self.input_name: tensor})[0], dtype=np.float64
        ).reshape(-1)
        if not values.size or not np.all(np.isfinite(values)):
            raise ValueError("model returned invalid output")
        return values

    def classify(self, image_bgr: np.ndarray) -> dict[str, float]:
        labels = self.config["labels"]
        values = self._run(image_bgr)
        if len(labels) != len(values) or len(set(labels)) != len(labels):
            raise ValueError("model output does not match unique manifest labels")
        if self.config.get("output_type") == "logits":
            values = np.exp(values - values.max())
            values /= values.sum()
        if np.any(values < 0) or np.any(values > 1) or not np.isclose(values.sum(), 1, atol=1e-3):
            raise ValueError("classifier must return normalized probabilities")
        return dict(zip(labels, (float(v) for v in values), strict=True))

    def score(self, image_bgr: np.ndarray) -> float:
        values = self._run(image_bgr)
        if values.size != 1 or not 0 <= values[0] <= 1:
            raise ValueError("anomaly model must return one calibrated score in [0, 1]")
        return float(values[0])
