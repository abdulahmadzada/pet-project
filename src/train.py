from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
DATA_PATH = Path("data/telco_churn.csv")
MODEL_PATH = Path("models/churn_model.joblib")
FIG_DIR = Path("reports/figures")
MODEL_PATH.parent.mkdir(exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_and_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop(columns=["customerID"]) 
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = OneHotEncoder(handle_unknown="ignore")

    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def evaluate(name: str, model: Pipeline, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }

    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title(f"Confusion Matrix: {name}")
    plt.savefig(FIG_DIR / f"cm_{name}.png", bbox_inches="tight")
    plt.close()
    return metrics


def plot_feature_importance(model: Pipeline, top_n: int = 15) -> None:
    names = model.named_steps["prep"].get_feature_names_out()
    importances = model.named_steps["clf"].feature_importances_
    top = (
        pd.Series(importances, index=names)
        .sort_values(ascending=True)
        .tail(top_n)
    )
    top.plot(kind="barh", figsize=(8, 6))
    plt.title("Top feature importances (Random Forest)")
    plt.savefig(FIG_DIR / "feature_importance.png", bbox_inches="tight")
    plt.close()


def main() -> None:
    df = load_and_clean(DATA_PATH)
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    # stratify сохраняет долю оттока одинаковой в train и test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    candidates = {
        "logreg": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    results, fitted = [], {}
    for name, clf in candidates.items():
        pipe = Pipeline([("prep", build_preprocessor(X)), ("clf", clf)])
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        results.append(evaluate(name, pipe, X_test, y_test))

    results_df = pd.DataFrame(results).round(4)
    print(results_df.to_string(index=False))
    results_df.to_csv("reports/metrics.csv", index=False)

    plot_feature_importance(fitted["random_forest"])

    best_name = results_df.sort_values("roc_auc", ascending=False).iloc[0]["model"]
    joblib.dump(fitted[best_name], MODEL_PATH)
    print(f"Лучшая модель: {best_name}. Сохранена в {MODEL_PATH}")


if __name__ == "__main__":
    main()