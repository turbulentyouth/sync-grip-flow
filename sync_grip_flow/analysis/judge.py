from __future__ import annotations


def judge_sync_status(report: dict) -> dict:
    """Classify sync quality from lag/correlation metrics."""
    best_lag = int(report.get("best_lag", 0))
    best_corr = float(report.get("best_corr", 0.0))
    peak_margin = float(report.get("peak_margin", 0.0))
    warnings = list(report.get("warnings", []))

    reasons: list[str] = []
    if warnings:
        reasons.extend(warnings)

    if warnings or best_corr < 0.25 or peak_margin < 0.04:
        if best_corr < 0.25:
            reasons.append(f"best_corr {best_corr:.3f} is below 0.25.")
        if peak_margin < 0.04:
            reasons.append(f"peak_margin {peak_margin:.3f} is below 0.04.")
        return {"status": "inconclusive", "reasons": reasons}

    if abs(best_lag) >= 3 and best_corr >= 0.35:
        reasons.append(
            f"abs(best_lag) is {abs(best_lag)}, indicating a likely frame offset."
        )
        reasons.append(f"best_corr {best_corr:.3f} is high enough to trust the lag.")
        return {"status": "fail", "reasons": reasons}

    if abs(best_lag) <= 1 and best_corr >= 0.40 and peak_margin >= 0.08:
        reasons.append("best_lag, best_corr, and peak_margin meet PASS thresholds.")
        return {"status": "pass", "reasons": reasons}

    if (
        abs(best_lag) == 2
        or 0.25 <= best_corr < 0.40
        or 0.04 <= peak_margin < 0.08
    ):
        if abs(best_lag) == 2:
            reasons.append("best_lag is exactly 2 frames.")
        if 0.25 <= best_corr < 0.40:
            reasons.append(f"best_corr {best_corr:.3f} is in the warning range.")
        if 0.04 <= peak_margin < 0.08:
            reasons.append(f"peak_margin {peak_margin:.3f} is in the warning range.")
        return {"status": "warning", "reasons": reasons}

    reasons.append("Metrics do not match a decisive PASS, WARNING, or FAIL pattern.")
    return {"status": "inconclusive", "reasons": reasons}
