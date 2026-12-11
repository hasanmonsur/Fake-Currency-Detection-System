"""Explicitly seed reviewed profile configuration into a migrated database."""

from ..config import get_settings
from .db.session import create_engine_from_settings, create_session_factory
from .registry_provider import seed_profiles


def main():
    settings = get_settings()
    engine = create_engine_from_settings(settings)
    try:
        print(
            f"Seeded {seed_profiles(create_session_factory(engine), settings.registry_dir)} profiles"
        )
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
