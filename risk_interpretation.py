"""Risk interpretation layer for benign/malignant predictions.

This module is intentionally pure Python so it can be reused from notebooks,
scripts, or a future API layer.
"""

from __future__ import annotations


def interpret_risk(prediction, probability):
    """Interpret model output into a risk level and next-step recommendation.

    Args:
        prediction: str, expected "benign" or "malignant" (case-insensitive).
        probability: float in [0, 1]. This should be the confidence for the
            provided `prediction` (e.g., if prediction is "benign", pass the
            model's benign confidence).

    Returns:
        dict with keys:
            prediction, confidence, risk_level, explanation, recommendation

    Side effects:
        Prints a clean CLI formatted summary.
    """

    if not isinstance(prediction, str):
        raise TypeError("prediction must be a string")

    pred = prediction.strip().lower()
    if pred not in {"benign", "malignant"}:
        raise ValueError('prediction must be either "benign" or "malignant"')

    try:
        prob = float(probability)
    except (TypeError, ValueError) as exc:
        raise TypeError("probability must be a float") from exc

    if not (0.0 <= prob <= 1.0):
        raise ValueError("probability must be between 0 and 1")

    if pred == "benign":
        if prob >= 0.85:
            risk_level = "LOW"
            explanation = "The tumor is likely non-cancerous with high confidence."
            recommendation = "Routine monitoring is sufficient."
        elif prob >= 0.6:
            risk_level = "MODERATE"
            explanation = "The tumor appears benign but with moderate confidence."
            recommendation = "Further diagnostic imaging is recommended."
        else:
            risk_level = "UNCERTAIN"
            explanation = "The model is not confident about the benign classification."
            recommendation = "Consult a specialist for further evaluation."
    else:  # malignant
        if prob >= 0.85:
            risk_level = "HIGH"
            explanation = "The tumor is likely cancerous with high confidence."
            recommendation = "Immediate medical attention is strongly advised."
        elif prob >= 0.6:
            risk_level = "MODERATE-HIGH"
            explanation = "The tumor may be malignant but with moderate confidence."
            recommendation = "Urgent diagnostic confirmation is recommended."
        else:
            risk_level = "UNCERTAIN"
            explanation = "The model is not confident about the malignant classification."
            recommendation = "Further medical testing is required."

    result = {
        "prediction": pred,
        "confidence": round(prob * 100, 2),
        "risk_level": risk_level,
        "explanation": explanation,
        "recommendation": recommendation,
    }

    # Clean CLI output
    print(f"Prediction: {pred.capitalize()}")
    print(f"Confidence: {result['confidence']}%")
    print(f"Risk Level: {risk_level}")
    print(f"Explanation: {explanation}")
    print(f"Recommendation: {recommendation}")

    return result
