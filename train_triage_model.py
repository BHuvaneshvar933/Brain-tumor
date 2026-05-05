import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

def train_model(csv_file="clinical_triage_data.csv"):
    """
    Trains a Random Forest Classifier on triage data.
    """
    print(f"--- Loading Dataset: {csv_file} ---")
    df = pd.read_csv(csv_file)

    # Features and Target
    X = df.drop("outcome_risk", axis=1)
    y = df["outcome_risk"]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train Random Forest
    print("--- Training Random Forest Model ---")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    print("\nMODEL PERFORMANCE:")
    print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Low", "Moderate", "High"]))

    # Save Model
    model_name = "triage_model.joblib"
    joblib.dump(model, model_name)
    print(f"\nModel saved successfully as '{model_name}'")

if __name__ == "__main__":
    train_model()
