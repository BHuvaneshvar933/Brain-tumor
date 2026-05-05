import json
import os
import joblib
import pandas as pd
import numpy as np

# ── Severity questions use a 1-10 scale; binary questions use y/n ──
BINARY_QUESTIONS = {
    "seizure":             "New-onset seizure in adult",
    "focal_deficit":       "One-sided weakness or numbness (Focal Deficit)",
    "vision_speech_loss":  "Sudden/progressive vision loss or speech difficulty",
    "rapid_decline":       "Rapid neurological decline over days/weeks",
    "age_over_50":         "Patient over 50 years of age",
    "cancer_history":      "History of cancer or immunocompromised state",
}

SCALE_QUESTIONS = {
    "progressive_headache": "Rate the severity of your headaches getting progressively worse (1 = none, 10 = unbearable)",
    "morning_headache":     "Rate how often/severe headaches are worst in the morning (1 = never, 10 = every morning, severe)",
    "nausea_vomiting":      "Rate the severity of headache-associated nausea or vomiting (1 = none, 10 = daily/severe)",
    "cognitive_changes":    "Rate the degree of memory or personality changes you have noticed (1 = none, 10 = severe/alarming)",
}

# Threshold above which a scale answer is treated as a positive finding in the report
SCALE_FINDING_THRESHOLD = 5


def _ask_binary(desc: str) -> int:
    """Ask a yes/no question. Returns 1 or 0."""
    while True:
        ans = input(f"  - {desc}? (y/n): ").strip().lower()
        if ans in ("y", "yes"):
            return 1
        if ans in ("n", "no"):
            return 0
        print("    Please enter y or n.")


def _ask_scale(desc: str) -> int:
    """Ask a 1-10 severity question. Returns an integer 1-10."""
    while True:
        ans = input(f"  - {desc}: ").strip()
        if ans.isdigit() and 1 <= int(ans) <= 10:
            return int(ans)
        print("    Please enter a number between 1 and 10.")


def run_triage():
    """
    Conducts a hybrid clinical triage questionnaire for brain tumor risk screening.

    - Binary (y/n) questions are used for discrete neurological events (red flags,
      age threshold, and cancer history).
    - Continuous 1-10 severity scales are used for gradable symptom dimensions
      (headache severity, morning pattern, nausea, cognitive changes).

    Returns a dictionary with risk_level, score, and findings.
    """
    print("\n" + "=" * 60)
    print("      CLINICAL TRIAGE: AI-ASSISTED BRAIN TUMOR SCREENING")
    print("=" * 60)
    print("This tool is a clinical decision support system, not a diagnosis.")
    print("\nPart A — Binary (yes/no) questions:\n")

    features = {}
    findings = []

    # ── Part A: Binary questions ──────────────────────────────────────
    for key, desc in BINARY_QUESTIONS.items():
        val = _ask_binary(desc)
        features[key] = val
        if val:
            findings.append(desc)

    # ── Critical Red Flag Check ───────────────────────────────────────
    RED_FLAGS = ["seizure", "focal_deficit", "vision_speech_loss", "rapid_decline"]
    is_critical = any(features[k] for k in RED_FLAGS)

    if is_critical:
        return {
            "risk_level": "HIGH",
            "score": "CRITICAL TRIGGER",
            "findings": findings,
            "recommendation": "URGENT medical evaluation and neuroimaging indicated (High Priority).",
        }

    # ── Part B: Severity scale questions ─────────────────────────────
    print("\nPart B — Severity scale questions (1 = none/mild, 10 = severe/frequent):\n")
    for key, desc in SCALE_QUESTIONS.items():
        val = _ask_scale(desc)
        features[key] = val                       # raw 1-10 stored for ML model
        if val >= SCALE_FINDING_THRESHOLD:
            findings.append(f"{SCALE_QUESTIONS[key]} [score: {val}/10]")

    # ── Mode Selection: ML model or rule-based fallback ───────────────
    model_path = "triage_model.joblib"
    if os.path.exists(model_path):
        print("\n-> Running AI-Assisted Risk Assessment (Random Forest)...")
        try:
            model = joblib.load(model_path)
            # Column order must match training data
            col_order = list(BINARY_QUESTIONS.keys()) + list(SCALE_QUESTIONS.keys())
            input_df = pd.DataFrame([{k: features[k] for k in col_order}])
            risk_idx = model.predict(input_df)[0]
            risk_map = {0: "LOW", 1: "MODERATE", 2: "HIGH"}
            risk = risk_map[risk_idx]
            score = "AI-Predicted"
        except Exception as e:
            print(f"Error running ML model: {e}. Falling back to rule-based logic.")
            risk, score = calculate_fallback_score(features)
    else:
        print("\n-> Running Rule-Based Risk Assessment (Fallback Mode)...")
        risk, score = calculate_fallback_score(features)

    # ── Recommendation ────────────────────────────────────────────────
    if risk == "HIGH":
        rec = "Medical evaluation and MRI consideration (High Priority)."
    elif risk == "MODERATE":
        rec = "Consult with a physician to determine if MRI is necessary."
    else:
        rec = "Routine clinical monitoring suggested."

    return {
        "risk_level": risk,
        "score": score,
        "findings": findings,
        "recommendation": rec,
    }


def calculate_fallback_score(f: dict):
    """
    Weighted scoring used when the ML model is unavailable.

    Binary features contribute their weight directly (0 or 1 × weight).
    Scale features (1-10) are normalized to [0, 1] before weighting so that
    their contribution is proportional to reported severity.
    """
    # Weights for binary features
    binary_weights = {
        "age_over_50":    2,
        "cancer_history": 3,
    }
    # Weights for scale features (applied to normalized value = raw / 10)
    scale_weights = {
        "progressive_headache": 4,   # up to 4 pts at severity 10
        "morning_headache":     2,
        "nausea_vomiting":      2,
        "cognitive_changes":    4,
    }

    score = 0.0
    score += sum(f[k] * w for k, w in binary_weights.items())
    score += sum((f[k] / 10.0) * w for k, w in scale_weights.items())

    if score >= 6:
        return "HIGH", round(score, 2)
    if score >= 3:
        return "MODERATE", round(score, 2)
    return "LOW", round(score, 2)


if __name__ == "__main__":
    triage_result = run_triage()
    print("\n" + "-" * 30)
    print(f"TRIAGE RISK LEVEL: {triage_result['risk_level']}")
    print(f"TRIAGE SCORE:      {triage_result['score']}")
    print(f"RECOMMENDATION:    {triage_result['recommendation']}")
    print("-" * 30 + "\n")
