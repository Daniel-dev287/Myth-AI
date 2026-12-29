from __future__ import annotations

from typing import Any, Dict, List


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def _primary_metrics(task: str, metrics: Dict[str, Any]) -> Dict[str, Any]:
    if task == "classification":
        keys = ["accuracy", "f1_macro", "precision_macro", "recall_macro"]
    elif task == "ordinal_classification":
        keys = ["qwk", "accuracy", "mae"]
    elif task == "count_prediction":
        keys = ["rmse", "mae", "r2", "poisson_deviance"]
    elif task == "time_series_forecast":
        keys = ["r2", "rmse", "mae", "mape_pct"]
    else:
        keys = ["r2", "rmse", "mae"]
    return {k: metrics.get(k) for k in keys if k in metrics}


def _best_ci(result: Dict[str, Any], primary_metric: str) -> Dict[str, Any] | None:
    uncertainty = result.get("uncertainty") or {}
    bootstrap = uncertainty.get("bootstrap") if isinstance(uncertainty, dict) else {}
    intervals = bootstrap.get("metrics") if isinstance(bootstrap, dict) else {}
    if isinstance(intervals, dict) and isinstance(intervals.get(primary_metric), dict):
        return intervals[primary_metric]
    models = result.get("models") or {}
    best = models.get(result.get("best_model"))
    if isinstance(best, dict):
        test = best.get("test")
        if isinstance(test, dict):
            ci = test.get("confidence_interval")
            if isinstance(ci, dict) and isinstance(ci.get(primary_metric), dict):
                return ci[primary_metric]
    return None


def build_model_card(result: Dict[str, Any]) -> Dict[str, Any]:
    target = result.get("target", "")
    task = result.get("task", "regression")
    best_model = result.get("best_model", "")
    metrics_all = result.get("models") or {}
    best_metrics = result.get("best_metrics") or {}
    feature_importance = result.get("feature_importance") or []
    cleaning = result.get("cleaning") or {}
    validation = result.get("validation") or {}
    is_v2 = bool(result.get("schema_version", 1) >= 2 and validation)

    primary_key = validation.get("primary_metric") if is_v2 else None
    higher_is_better = bool(validation.get("higher_is_better", True)) if is_v2 else True

    ranking: List[Dict[str, Any]] = []
    for name, metrics in metrics_all.items():
        if not isinstance(metrics, dict):
            continue
        if is_v2 and isinstance(metrics.get("cv"), dict):
            cv = metrics["cv"]
            mean = cv.get("mean") if isinstance(cv.get("mean"), dict) else {}
            std = cv.get("std") if isinstance(cv.get("std"), dict) else {}
            score = mean.get(primary_key) if primary_key else cv.get("primary_mean")
            std_value = std.get(primary_key) if primary_key else cv.get("primary_std")
            test_metrics = (metrics.get("test") or {}).get("metrics") if isinstance(metrics.get("test"), dict) else None
            test_score = test_metrics.get(primary_key) if isinstance(test_metrics, dict) and primary_key else None
            ranking.append({
                "model": name,
                "score": float(score) if isinstance(score, (int, float)) else None,
                "cv_std": float(std_value) if isinstance(std_value, (int, float)) else None,
                "test_score": float(test_score) if isinstance(test_score, (int, float)) else None,
            })
        else:
            score = metrics.get("accuracy") if task == "classification" else metrics.get("r2")
            if score is None and task == "classification":
                score = metrics.get("f1_macro")
            ranking.append({"model": name, "score": float(score) if isinstance(score, (int, float)) else None})

    if is_v2:
        ranking.sort(
            key=lambda r: (
                r["score"] is None,
                (-r["score"] if higher_is_better else r["score"]) if r["score"] is not None else 0.0,
            )
        )
    else:
        ranking.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0.0)))

    top_features = [
        {"feature": f.get("feature"), "importance": f.get("importance")}
        for f in sorted(feature_importance, key=lambda x: float(x.get("importance") or 0), reverse=True)[:8]
    ]
    metric_labels = {
        "accuracy": "Akurasi", "f1_macro": "F1-macro", "precision_macro": "Presisi-macro",
        "recall_macro": "Recall-macro", "r2": "R²", "rmse": "RMSE", "mae": "MAE",
        "qwk": "QWK", "poisson_deviance": "Poisson deviance", "mape_pct": "MAPE (%)",
    }
    primary = _primary_metrics(task, best_metrics)
    lines: List[str] = []

    if is_v2:
        cv = result.get("cv") or {}
        best_cv = result.get("best_cv_metrics") or {}
        strategy = validation.get("strategy") or cv.get("strategy") or "cv"
        folds = validation.get("cv_folds_used", cv.get("folds", "-"))
        repeats = validation.get("cv_repeats", cv.get("repeats", 1))
        lines.append(
            f"Model terbaik: {best_model or '-'} untuk memprediksi target '{target}' "
            f"({result.get('task_label') or task})."
        )
        lines.append(
            f"Protokol validasi: {strategy} ({folds} fold × {repeats} repeat, random_state "
            f"{validation.get('random_state', result.get('random_state', 42))}). "
            f"Test set diisolasi sejak awal dan tidak dipakai memilih model; pemilihan model memakai "
            f"metrik utama {primary_key} pada data non-test."
        )
        lines.append(
            f"Dataset dipakai {result.get('n_rows', 0)} baris "
            f"({result.get('n_train', validation.get('n_dev', 0))} non-test / {result.get('n_test', 0)} test) "
            f"dengan {result.get('n_features', 0)} fitur."
        )
        if isinstance(best_cv.get("mean"), (int, float)):
            lines.append(
                f"Metrik CV model terpilih ({metric_labels.get(primary_key, primary_key)}): "
                f"{_fmt(float(best_cv['mean']))} ± {_fmt(float(best_cv.get('std') or 0.0))}."
            )
        lines.append(
            "Evaluasi test final: "
            + ", ".join(f"{metric_labels.get(k, k)}={_fmt(v)}" for k, v in primary.items()) + "."
        )
        ci = _best_ci(result, primary_key) if primary_key else None
        if isinstance(ci, dict) and ci.get("lower") is not None and ci.get("upper") is not None:
            level = (result.get("uncertainty") or {}).get("confidence_level", 0.95)
            lines.append(
                f"Interval kepercayaan {int(round(float(level) * 100))}% bootstrap untuk "
                f"{metric_labels.get(primary_key, primary_key)}: [{_fmt(ci.get('lower'))}, {_fmt(ci.get('upper'))}]."
            )
        if top_features:
            lines.append("Fitur paling berpengaruh: " + ", ".join(str(f["feature"]) for f in top_features[:5]) + ".")
        if cleaning:
            lines.append(
                f"Pembersihan: {cleaning.get('rows_original', 0)} baris awal, duplikat dihapus "
                f"{cleaning.get('duplicates_removed', 0)}, baris dipakai "
                f"{cleaning.get('rows_used', result.get('n_rows', 0))}."
            )
        diag_warnings = (
            list((result.get("diagnostics") or {}).get("data", {}).get("warnings") or [])
            + list((result.get("diagnostics") or {}).get("model", {}).get("warnings") or [])
        )
        if diag_warnings:
            lines.append(f"Diagnostik mencatat {len(diag_warnings)} peringatan yang perlu ditinjau: {diag_warnings[0]}")
        lines.append("Keterbatasan: evaluasi hanya berlaku pada distribusi data yang diberikan; korelasi bukan sebab-akibat.")
    else:
        lines = [
            f"Model terbaik: {best_model or '-'} untuk memprediksi target '{target}' ({task}).",
            f"Dataset dilatih pada {result.get('n_rows', 0)} baris ({result.get('n_train', 0)} latih / {result.get('n_test', 0)} uji) dengan {result.get('n_features', 0)} fitur.",
            "Metrik: " + ", ".join(f"{metric_labels.get(k, k)}={_fmt(v)}" for k, v in primary.items()) + ".",
        ]
        if top_features:
            lines.append("Fitur paling berpengaruh: " + ", ".join(str(f["feature"]) for f in top_features[:5]) + ".")
        if cleaning:
            lines.append(
                f"Pembersihan: {cleaning.get('rows_original', 0)} baris awal, duplikat dihapus {cleaning.get('duplicates_removed', 0)}, "
                f"baris dipakai {cleaning.get('rows_used', result.get('n_rows', 0))}."
            )
        lines.append("Keterbatasan: evaluasi hanya berlaku pada distribusi data yang diberikan; korelasi bukan sebab-akibat.")

    reproducibility: Dict[str, Any] = {
        "random_state": result.get("random_state", validation.get("random_state", 42)),
        "test_size": result.get("test_size", validation.get("test_size", 0.2)),
    }
    if is_v2:
        reproducibility.update({
            "validation_strategy": validation.get("strategy"),
            "cv_folds": validation.get("cv_folds_used"),
            "cv_repeats": validation.get("cv_repeats"),
            "time_ordered": validation.get("time_ordered"),
            "purge_gap": validation.get("purge_gap"),
        })

    limitations: List[str] = []
    if is_v2:
        limitations.append(
            "Test set dievaluasi satu kali untuk model terpilih; performa pada data baru dapat berbeda."
        )
        if validation.get("time_ordered"):
            limitations.append(
                "Validasi temporal mengasumsikan pola masa lalu masih relevan; perubahan rezim dapat menurunkan performa."
            )
        else:
            limitations.append(
                f"Model dipilih dari {validation.get('strategy', 'CV')}; data uji tetap terkunci sehingga estimasi generalisasi lebih jujur."
            )
        limitations.append("Importance menunjukkan kontribusi prediktif, bukan hubungan sebab-akibat.")
    else:
        limitations = [
            "Evaluasi mengandalkan split train/test tunggal; generalisasi perlu validasi tambahan.",
            "Importance menunjukkan kontribusi prediktif, bukan hubungan sebab-akibat.",
        ]

    return {
        "target": target,
        "task": task,
        "best_model": best_model,
        "metrics": primary,
        "ranking": ranking,
        "top_features": top_features,
        "cleaning": cleaning,
        "reproducibility": reproducibility,
        "narrative": " ".join(lines),
        "limitations": limitations,
        "validation": validation if is_v2 else None,
        "uncertainty": result.get("uncertainty") if is_v2 else None,
    }
