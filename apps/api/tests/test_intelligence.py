from __future__ import annotations

import model_card
import verification


def test_verify_numbers_flags_unsupported_and_exempts_years():
    evidence = {"rows": 242, "accuracy": 0.8765, "nested": {"mean": 125000.25}}
    answer = "Dataset berisi 242 baris dengan akurasi 0.8765 dan rata-rata 125000.25 (lihat [Jurnal, 2025, hlm. 3]). Nilai 9999 tidak ada."
    result = verification.verify_numbers(answer, evidence)
    assert "242" in answer
    assert result["unsupported"] == ["9999"]
    assert result["supported"] >= 3
    assert 0 < result["ratio"] < 1
    formatted = verification.verify_numbers("Total nilai 125.000 dan 1.234,25.", {"a": 125000, "b": 1234.25})
    assert formatted["unsupported"] == []


def test_verify_numbers_supports_all_numbers_when_empty_answer():
    result = verification.verify_numbers("", {"x": 1})
    assert result["total"] == 0
    assert result["ratio"] == 1.0


def test_verify_text_against_sources_mentions_titles():
    sources = [
        {"title": "Analisis Kepuasan Pelanggan", "page": 4, "doc_id": "abc"},
        {"title": "Jurnal Lain", "page": 2, "doc_id": "def"},
    ]
    cited = verification.verify_text_against_sources(
        "Temuan ini sejalan dengan Analisis Kepuasan Pelanggan [hlm. 4].",
        sources,
    )
    assert len(cited) == 1
    assert cited[0]["doc_id"] == "abc"
    assert cited[0]["page"] == 4


def test_build_verification_levels():
    high = verification.build_verification("Nilai 60 baris.", {"rows": 60}, [])
    assert high["level"] == "tinggi"
    low = verification.build_verification("Nilai 12345 dan 67890.", {"rows": 60}, [])
    assert low["level"] == "perlu ditinjau"
    assert set(low["unsupported"]) == {"12345", "67890"}


def test_build_model_card_classification():
    result = {
        "target": "puas",
        "task": "classification",
        "best_model": "Logistic Regression",
        "n_rows": 100,
        "n_train": 80,
        "n_test": 20,
        "n_features": 5,
        "models": {
            "Logistic Regression": {"accuracy": 0.9, "f1_macro": 0.88},
            "Random Forest": {"accuracy": 0.85, "f1_macro": 0.8},
        },
        "best_metrics": {"accuracy": 0.9, "f1_macro": 0.88, "precision_macro": 0.9, "recall_macro": 0.87},
        "feature_importance": [{"feature": "umur", "importance": 0.2}, {"feature": "belanja", "importance": 0.5}],
        "cleaning": {"rows_original": 105, "duplicates_removed": 5, "rows_used": 100},
        "random_state": 42,
        "test_size": 0.2,
    }
    card = model_card.build_model_card(result)
    assert card["best_model"] == "Logistic Regression"
    assert card["metrics"]["accuracy"] == 0.9
    assert card["ranking"][0]["model"] == "Logistic Regression"
    assert card["top_features"][0]["feature"] == "belanja"
    assert "puas" in card["narrative"]
    assert card["limitations"]
    assert card["reproducibility"] == {"random_state": 42, "test_size": 0.2}


def test_build_model_card_regression_ranking():
    result = {
        "target": "harga",
        "task": "regression",
        "best_model": "Random Forest",
        "best_metrics": {"r2": 0.8, "rmse": 10.5, "mae": 8.1},
        "models": {
            "Linear Regression": {"r2": 0.6, "rmse": 15.0},
            "Random Forest": {"r2": 0.8, "rmse": 10.5},
        },
        "feature_importance": [],
    }
    card = model_card.build_model_card(result)
    assert card["ranking"][0]["model"] == "Random Forest"
    assert card["metrics"] == {"r2": 0.8, "rmse": 10.5, "mae": 8.1}
    assert "harga" in card["narrative"]
