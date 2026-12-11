"""Automatic best-profile routing: OCR hints -> best enabled profile.

Routing precedence: exact currency+denomination > same currency >
configured fallback. OCR never asserts authenticity — it only selects
which registered profile evaluates the note.
"""

from dataclasses import dataclass

import pytest

from banknoteai.application.profile_routing import detect_currency_hints, route_profile


@dataclass
class FakeProfile:
    key: str
    code: str
    denomination: int
    profile_version: str = "1.0.0"
    enabled: bool = True


PROFILES = [
    FakeProfile("BDT:100:2023", "BDT", 100, "0.1.0"),
    FakeProfile("BDT:500:2023", "BDT", 500, "0.1.0"),
    FakeProfile("BDT:1000:2023", "BDT", 1000, "0.1.0"),
    FakeProfile("INR:500:2016", "INR", 500, "1.0.0"),
    FakeProfile("INR:2000:2016", "INR", 2000, "1.0.0"),
]


def route(text, default="BDT:100:2023", profiles=PROFILES, denominations=None):
    ocr = {"text": text}
    if denominations is not None:
        ocr["denominations"] = denominations
    return route_profile(ocr, profiles, default)


def test_bengali_taka_words_route_exact():
    decision = route("পাঁচশত টাকা\nবাংলাদেশ ব্যাংক")
    assert decision.profile_key == "BDT:500:2023"
    assert decision.basis == "exact"
    assert decision.detected_currency == "BDT"
    assert decision.detected_denomination == 500


def test_digit_next_to_taka_routes_exact():
    decision = route("500 TAKA")
    assert decision.profile_key == "BDT:500:2023"
    assert decision.basis == "exact"


def test_english_rupees_route_to_inr_exact():
    decision = route("FIVE HUNDRED RUPEES RESERVE BANK OF INDIA", default="BDT:100:2023")
    assert decision.profile_key == "INR:500:2016"
    assert decision.basis == "exact"
    assert decision.detected_currency == "INR"


def test_ocr_denomination_suggestion_counts_as_vote():
    decision = route(
        "টাকা",
        denominations=[{"raw": "1000", "suggested": 1000, "exact": True}],
    )
    assert decision.profile_key == "BDT:1000:2023"
    assert decision.basis == "exact"


def test_currency_without_denomination_uses_same_currency_default():
    decision = route("বাংলাদেশ ব্যাংক টাকা", default="BDT:100:2023")
    assert decision.profile_key == "BDT:100:2023"
    assert decision.basis == "currency"
    assert decision.detected_denomination is None


def test_currency_without_denomination_ignores_foreign_default():
    decision = route("টাকা", default="INR:2000:2016")
    assert decision.profile_key == "BDT:100:2023"  # lowest BDT denomination
    assert decision.basis == "currency"


def test_no_hints_fall_back_to_configured_default():
    decision = route("some unreadable note texture", default="INR:500:2016")
    assert decision.profile_key == "INR:500:2016"
    assert decision.basis == "fallback"
    assert decision.detected_currency is None


def test_none_ocr_falls_back():
    decision = route_profile(None, PROFILES, "BDT:100:2023")
    assert decision.profile_key == "BDT:100:2023"
    assert decision.basis == "fallback"


def test_tied_currency_signals_fall_back():
    decision = route("taka rupees", default="INR:500:2016")
    assert decision.detected_currency is None  # never guess between currencies
    assert decision.profile_key == "INR:500:2016"
    assert decision.basis == "fallback"


def test_denomination_words_without_currency_fall_back():
    decision = route("five hundred", default="BDT:100:2023")
    assert decision.profile_key == "BDT:100:2023"
    assert decision.basis == "fallback"


def test_disabled_exact_profile_is_never_selected():
    profiles = [
        FakeProfile("BDT:100:2023", "BDT", 100, "0.1.0"),
        FakeProfile("BDT:500:2023", "BDT", 500, "0.1.0", enabled=False),
    ]
    decision = route("পাঁচশত টাকা", profiles=profiles)
    assert decision.profile_key == "BDT:100:2023"
    assert decision.basis == "currency"


def test_detected_currency_without_any_profile_falls_back():
    inr_only = [p for p in PROFILES if p.code == "INR"]
    decision = route("টাকা", default="INR:500:2016", profiles=inr_only)
    assert decision.profile_key == "INR:500:2016"
    assert decision.basis == "fallback"


def test_highest_version_wins_among_exact_matches():
    profiles = [
        FakeProfile("BDT:500:2023", "BDT", 500, "0.1.0"),
        FakeProfile("BDT:500:2024", "BDT", 500, "1.0.0"),
    ]
    decision = route("পাঁচশত টাকা", profiles=profiles)
    assert decision.profile_key == "BDT:500:2024"
    assert decision.basis == "exact"


def test_detect_hints_without_ocr():
    hints = detect_currency_hints(None)
    assert hints.currency is None and hints.denomination is None and hints.confidence == 0.0


def test_bengali_script_alone_is_bdt_evidence():
    hints = detect_currency_hints({"text": "কিছু বাংলা লেখা পড়া যায়"})
    assert hints.currency == "BDT"
    assert "script:bengali" in hints.signals


def test_bangladesh_word_in_bengali_is_bdt_evidence():
    decision = route("বাংলাদেশ")
    assert decision.detected_currency == "BDT"
    assert decision.basis == "currency"


def test_chandrabindu_dropped_ocr_spelling_still_detects_500():
    # Regression (500-taka fixture): EasyOCR reads পাচশত (ঁ dropped) for পাঁচশত.
    decision = route("পাচশত টাকা")
    assert decision.detected_denomination == 500
    assert decision.profile_key == "BDT:500:2023"
    assert decision.basis == "exact"


def test_english_denomination_word_needs_word_boundary():
    # "often" contains the substring "ten" but must not vote for 10.
    decision = route("taka often")
    assert decision.detected_currency == "BDT"
    assert decision.detected_denomination is None
    assert decision.basis == "currency"


def test_repeated_numeral_tokens_detect_denomination():
    decision = route("500 500 টাকা")
    assert decision.detected_denomination == 500
    assert decision.profile_key == "BDT:500:2023"


def test_currency_word_before_numeral_detects_denomination():
    decision = route("টাকা 500")
    assert decision.detected_denomination == 500
    assert decision.profile_key == "BDT:500:2023"
    assert decision.basis == "exact"


def test_junk_token_on_next_line_does_not_block_denomination():
    # Regression (500-taka fixture): OCR text is "পাচশত টাকা\n1800\n...";
    # the next-line junk token 1800 must not tie-block the real 500 word vote.
    decision = route("পাচশত টাকা\n1800\n71359147")
    assert decision.detected_denomination == 500
    assert decision.profile_key == "BDT:500:2023"
    assert decision.basis == "exact"


def test_nearest_denomination_profile_when_no_exact_match():
    # 200 taka detected; no BDT:200 profile exists. Nearest is BDT:100
    # (log distance), not the configured BDT:500 default.
    decision = route("দুইশত টাকা", default="BDT:500:2023")
    assert decision.detected_denomination == 200
    assert decision.basis == "currency"
    assert decision.profile_key == "BDT:100:2023"


def test_decision_context_routing_round_trip():
    from banknoteai.domain.models import DecisionContext

    ctx = DecisionContext(routing={"detected_denomination": 500, "basis": "exact"})
    restored = DecisionContext.from_dict(ctx.to_dict())
    assert restored.routing == {"detected_denomination": 500, "basis": "exact"}
    assert DecisionContext.from_dict({}).routing == {}  # legacy rows replay fine


def test_stray_single_digit_suggestion_cannot_route_to_small_denomination():
    # Regression (60-taka commemorative): garbled OCR produced an exact "2"
    # suggestion from a stray digit; weak evidence must not route to BDT:2
    # when the real denomination evidence (60) is present.
    profiles = [
        FakeProfile("BDT:2:2023", "BDT", 2, "0.1.0"),
        FakeProfile("BDT:60:2012", "BDT", 60, "0.1.0"),
    ]
    ocr = {
        "text": "commemorative note bangladesh bank 60 2012",
        "denominations": [
            {"raw": "2", "suggested": 2, "exact": True},
            {"raw": "60", "suggested": 60, "exact": True},
        ],
    }
    decision = route_profile(ocr, profiles, "BDT:60:2012")
    assert decision.detected_denomination == 60
    assert decision.profile_key == "BDT:60:2012"
    assert decision.basis == "exact"


def test_small_denomination_needs_phrase_evidence():
    # A genuine small denomination printed as a phrase ("2 টাকা") is strong
    # same-line evidence and still routes exactly.
    profiles = [
        FakeProfile("BDT:2:2023", "BDT", 2, "0.1.0"),
        FakeProfile("BDT:100:2023", "BDT", 100, "0.1.0"),
    ]
    decision = route_profile({"text": "2 টাকা"}, profiles, "BDT:100:2023")
    assert decision.detected_denomination == 2
    assert decision.profile_key == "BDT:2:2023"
    assert decision.basis == "exact"


def test_strong_word_vote_beats_weak_token_junk():
    # Junk numeral tokens on following lines are weak evidence only; the
    # denomination word on the টাকা line is strong and must win.
    decision = route("পাঁচশত টাকা\n100\n100\n100")
    assert decision.detected_denomination == 500
    assert decision.profile_key == "BDT:500:2023"


def test_seed_profiles_inserts_only_missing(tmp_path):
    from sqlalchemy import delete

    from banknoteai.config import Settings
    from banknoteai.infrastructure.db.models import CurrencyProfileRecord
    from banknoteai.infrastructure.db.session import (
        create_engine_from_settings,
        create_session_factory,
        init_schema,
    )
    from banknoteai.infrastructure.registry_provider import DbProfileProvider, seed_profiles

    settings = Settings(
        _env_file=None,
        env="test",
        database_url=f"sqlite:///{tmp_path / 'seed.db'}",
        evidence_dir=tmp_path / "evidence",
        models_dir=tmp_path / "models",
        enable_ocr=False,
        jwt_secret="test-secret-for-seed-0123456789",
        evidence_encryption_key="test-evidence-key-for-seed-0123456789",
    )
    factory = create_session_factory(create_engine_from_settings(settings))
    init_schema(create_engine_from_settings(settings))

    assert seed_profiles(factory, settings.registry_dir) == 11
    assert seed_profiles(factory, settings.registry_dir) == 0  # idempotent

    with factory() as session:
        session.execute(
            delete(CurrencyProfileRecord).where(CurrencyProfileRecord.key == "BDT:500:2023")
        )
        session.commit()
    assert seed_profiles(factory, settings.registry_dir) == 1  # only the missing one

    keys = {p.key for p in DbProfileProvider(factory, settings.registry_dir).list()}
    assert keys == {
        "BDT:1:2023",
        "BDT:2:2023",
        "BDT:5:2023",
        "BDT:10:2023",
        "BDT:20:2023",
        "BDT:50:2023",
        "BDT:60:2012",
        "BDT:100:2023",
        "BDT:200:2023",
        "BDT:500:2023",
        "BDT:1000:2023",
    }


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
