from __future__ import annotations

from typing import Any, Dict, List


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def _primary_metrics(task: str, metrics: Dict[str, Any]) -> Dict[str, Any]:
    keys = ["accuracy", "f1_macro", "precision_macro", "recall_macro"] if task == "classification" else ["r2", "rmse", "mae"]
    return {k: metrics.get(k) for k in keys if k in metrics}


def build_model_card(result: Dict[str, Any]) -> Dict[str, Any]:
    target = result.get("target", "")
    task = result.get("task", "regression")
    best_model = result.get("best_model", "")
    metrics_all = result.get("models") or {}
    best_metrics = result.get("best_metrics") or {}
    feature_importance = result.get("feature_importance") or []
    cleaning = result.get("cleaning") or {}

    ranking = []
    for name, metrics in metrics_all.items():
        if not isinstance(metrics, dict):
            continue
        score = metrics.get("accuracy") if task == "classification" else metrics.get("r2")
        if score is None and task == "classification":
            score = metrics.get("f1_macro")
        ranking.append({"model": name, "score": float(score) if isinstance(score, (int, float)) else None})
    ranking.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0.0)))

    top_features = [
        {"feature": f.get("feature"), "importance": f.get("importance")}
        for f in sorted(feature_importance, key=lambda x: float(x.get("importance") or 0), reverse=True)[:8]
    ]
    metric_labels = {
        "accuracy": "Akurasi", "f1_macro": "F1-macro", "precision_macro": "Presisi-macro",
        "recall_macro": "Recall-macro", "r2": "R²", "rmse": "RMSE", "mae": "MAE",
    }
    primary = _primary_metrics(task, best_metrics)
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
    return {
        "target": target,
        "task": task,
        "best_model": best_model,
        "metrics": primary,
        "ranking": ranking,
        "top_features": top_features,
        "cleaning": cleaning,
        "reproducibility": {"random_state": result.get("random_state", 42), "test_size": result.get("test_size", 0.2)},
        "narrative": " ".join(lines),
        "limitations": [
            "Evaluasi mengandalkan split train/test tunggal; generalisasi perlu validasi tambahan.",
            "Importance menunjukkan kontribusi prediktif, bukan hubungan sebab-akibat.",
        ],
    }
