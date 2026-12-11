"""Currency and series registry.

Profiles are data, not code: adding a denomination or design series is a reviewed
configuration change (maker-checker in the portal), never a deploy. Unknown
designs resolve to *unsupported* rather than being forced into the nearest match.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..domain.enums import AuthenticationResult, CaptureChannel, EvidenceKind
from ..domain.models import CurrencyProfile, DecisionPolicy, FeatureSpec, Region

SUPPORTED_SCHEMA_VERSION = 1


class RegistryError(ValueError):
    pass


def _region(raw: Mapping[str, Any] | None) -> Region | None:
    if raw is None:
        return None
    return Region(x0=int(raw["x0"]), y0=int(raw["y0"]), x1=int(raw["x1"]), y1=int(raw["y1"]))


def _feature(raw: Mapping[str, Any], canonical: tuple[int, int]) -> FeatureSpec:
    kind = EvidenceKind(raw["kind"])
    region = _region(raw.get("region"))
    if region is not None and (region.x1 > canonical[0] or region.y1 > canonical[1]):
        raise RegistryError(
            f"feature {raw.get('id')}: region {region.as_dict()} exceeds canonical frame {canonical}"
        )
    return FeatureSpec(
        id=str(raw["id"]),
        label=str(raw.get("label", raw["id"])),
        kind=kind,
        region=region,
        mandatory=bool(raw.get("mandatory", True)),
        weight=float(raw.get("weight", 1.0)),
        channel=CaptureChannel(raw.get("channel", "RGB_FRONT")),
        params=dict(raw.get("params", {})),
    )


def profile_from_dict(raw: Mapping[str, Any]) -> CurrencyProfile:
    if int(raw.get("schema_version", 0)) != SUPPORTED_SCHEMA_VERSION:
        raise RegistryError(
            f"unsupported schema version {raw.get('schema_version')!r}; "
            f"expected {SUPPORTED_SCHEMA_VERSION}"
        )
    canonical = tuple(int(v) for v in raw.get("canonical_size", (1167, 519)))  # type: ignore[assignment]
    policy_raw = raw.get("policy", {})
    policy = DecisionPolicy(
        policy_version=str(policy_raw.get("policy_version", "1.0")),
        pass_threshold=float(policy_raw.get("pass_threshold", 0.80)),
        review_threshold=float(policy_raw.get("review_threshold", 0.55)),
        missing_evidence_outcome=AuthenticationResult(
            policy_raw.get("missing_evidence_outcome", "REVIEW")
        ),
        fail_fast_on_mandatory_failure=bool(policy_raw.get("fail_fast_on_mandatory_failure", True)),
    )
    features = tuple(_feature(f, canonical) for f in raw.get("features", ()))
    ids = [f.id for f in features]
    if len(ids) != len(set(ids)):
        raise RegistryError(f"duplicate feature ids in {raw.get('code')}/{raw.get('denomination')}")
    if not any(f.mandatory for f in features):
        raise RegistryError(
            f"profile {raw.get('code')}:{raw.get('denomination')} declares no mandatory feature"
        )
    for feature in features:
        if feature.kind is EvidenceKind.SERIAL_FORMAT and feature.mandatory:
            raise RegistryError("serial format cannot be mandatory until OCR is validated")
    return CurrencyProfile(
        code=str(raw["code"]).upper(),
        denomination=int(raw["denomination"]),
        series=str(raw["series"]),
        profile_version=str(raw.get("profile_version", "1.0.0")),
        canonical_size=(canonical[0], canonical[1]),
        required_channels=tuple(
            CaptureChannel(c) for c in raw.get("required_channels", ["RGB_FRONT"])
        ),
        features=features,
        template_bundle=str(raw.get("template_bundle", "")),
        policy=policy,
        enabled=bool(raw.get("enabled", True)),
        notes=str(raw.get("notes", "")),
    )


@dataclass(slots=True)
class CurrencyRegistry:
    profiles: dict[str, CurrencyProfile]

    # ------------------------------------------------------------------
    @classmethod
    def from_directory(cls, directory: Path) -> CurrencyRegistry:
        profiles: dict[str, CurrencyProfile] = {}
        if not directory.is_dir():
            raise RegistryError(f"registry directory not found: {directory}")
        for path in sorted(directory.glob("*.json")):
            with path.open("r", encoding="utf-8") as handle:
                try:
                    profile = profile_from_dict(json.load(handle))
                except (KeyError, TypeError) as exc:
                    raise RegistryError(f"{path.name}: malformed profile ({exc})") from exc
            if profile.key in profiles:
                raise RegistryError(f"duplicate profile key {profile.key} in {path.name}")
            profiles[profile.key] = profile
        if not profiles:
            raise RegistryError(f"no profiles found in {directory}")
        return cls(profiles=profiles)

    def get(self, code: str, denomination: int, series: str) -> CurrencyProfile | None:
        return self.profiles.get(f"{code.upper()}:{denomination}:{series}")

    def resolve(
        self, code: str, denomination: int | None, series: str | None = None
    ) -> CurrencyProfile | None:
        candidates = [
            p
            for p in self.profiles.values()
            if p.code == code.upper()
            and (denomination is None or p.denomination == denomination)
            and (series is None or p.series == series)
            and p.enabled
        ]
        if len(candidates) == 1:
            return candidates[0]
        return None

    def list(self, *, enabled_only: bool = True) -> list[CurrencyProfile]:
        profiles: Iterable[CurrencyProfile] = self.profiles.values()
        return sorted(
            (p for p in profiles if p.enabled or not enabled_only),
            key=lambda p: (p.code, p.denomination, p.series),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SUPPORTED_SCHEMA_VERSION,
            "profiles": [p.to_dict() for p in self.list(enabled_only=False)],
        }
