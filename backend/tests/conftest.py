import pytest
from fastapi.testclient import TestClient

from banknoteai.api.main import create_app
from banknoteai.config import Settings


@pytest.fixture
def client(tmp_path):
    settings = Settings(
        _env_file=None,
        env="test",
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        evidence_dir=tmp_path / "evidence",
        models_dir=tmp_path / "models",
        enable_ocr=False,
        max_upload_bytes=1024,
    )
    with TestClient(create_app(settings)) as client:
        yield client
