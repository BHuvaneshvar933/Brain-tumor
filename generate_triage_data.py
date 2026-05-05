import csv
import random


def generate_dataset(filename="clinical_triage_data.csv", num_records=1000):
    """
    Generates a synthetic hybrid clinical triage dataset.

    Binary features  (0 or 1):  seizure, focal_deficit, vision_speech_loss,
                                 rapid_decline, age_over_50, cancer_history
    Scale features   (1 to 10): progressive_headache, morning_headache,
                                 nausea_vomiting, cognitive_changes
    """
    headers = [
        # Binary (y/n) features
        "seizure", "focal_deficit", "vision_speech_loss", "rapid_decline",
        "age_over_50", "cancer_history",
        # Severity scale (1-10) features
        "progressive_headache", "morning_headache",
        "nausea_vomiting", "cognitive_changes",
        # Target label
        "outcome_risk",
    ]

    with open(filename, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(headers)

        for _ in range(num_records):
            # ── Binary features (0 = No, 1 = Yes) ─────────────────────
            s = {}
            s["seizure"]            = random.choices([0, 1], weights=[0.90, 0.10])[0]
            s["focal_deficit"]      = random.choices([0, 1], weights=[0.88, 0.12])[0]
            s["vision_speech_loss"] = random.choices([0, 1], weights=[0.88, 0.12])[0]
            s["rapid_decline"]      = random.choices([0, 1], weights=[0.88, 0.12])[0]
            s["age_over_50"]        = random.choices([0, 1], weights=[0.60, 0.40])[0]
            s["cancer_history"]     = random.choices([0, 1], weights=[0.85, 0.15])[0]

            # ── Scale features (1-10 severity ratings) ─────────────────
            # Most patients report low severity; skew toward lower scores
            s["progressive_headache"] = random.choices(range(1, 11),
                weights=[25, 20, 15, 12, 10, 7, 5, 3, 2, 1])[0]
            s["morning_headache"]     = random.choices(range(1, 11),
                weights=[30, 20, 15, 10, 8, 6, 4, 3, 2, 2])[0]
            s["nausea_vomiting"]      = random.choices(range(1, 11),
                weights=[30, 22, 16, 10, 7, 5, 4, 3, 2, 1])[0]
            s["cognitive_changes"]    = random.choices(range(1, 11),
                weights=[28, 20, 15, 12, 9, 6, 4, 3, 2, 1])[0]

            # ── Hidden scoring logic (mirrors updated fallback scorer) ──
            score = 0

            # Red flags → immediately high risk
            if any([s["seizure"], s["focal_deficit"],
                    s["vision_speech_loss"], s["rapid_decline"]]):
                score += 10

            # Binary contributions
            score += s["age_over_50"]    * 2
            score += s["cancer_history"] * 3

            # Normalized scale contributions (scale / 10 × weight)
            score += (s["progressive_headache"] / 10) * 4
            score += (s["morning_headache"]     / 10) * 2
            score += (s["nausea_vomiting"]      / 10) * 2
            score += (s["cognitive_changes"]    / 10) * 4

            # Outcome label (0 = Low, 1 = Moderate, 2 = High)
            if score >= 8:
                outcome = 2
            elif score >= 4:
                outcome = 1
            else:
                outcome = 0

            # Inject 5% noise for realistic data imperfection
            if random.random() < 0.05:
                outcome = random.randint(0, 2)

            writer.writerow([s[h] for h in headers[:-1]] + [outcome])

    print(f"Successfully generated {num_records} records in '{filename}'")


if __name__ == "__main__":
    generate_dataset()
