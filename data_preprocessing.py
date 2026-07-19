"""
train_model.py

Melatih & membandingkan beberapa model klasifikasi sentimen:
1. Logistic Regression
2. Multinomial Naive Bayes
3. Random Forest

Setiap model di-tuning dengan GridSearchCV, dievaluasi dengan metrik
Accuracy, Precision, Recall, F1-Score, dan ROC-AUC pada data validasi.
Model terbaik (F1-Score tertinggi) disimpan ke models/best_model.pkl
beserta TF-IDF vectorizer ke models/preprocessing.pkl.

Jalankan dari root repo:
    python src/train_model.py
"""

import os
import json
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

PROCESSED_DIR = "data/processed"
MODELS_DIR = "models"


def load_data():
    train_df = pd.read_csv(f"{PROCESSED_DIR}/train.csv")
    val_df = pd.read_csv(f"{PROCESSED_DIR}/val.csv")
    return train_df, val_df


def evaluate(model, X, y_true):
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("[1/4] Memuat data hasil preprocessing ...")
    train_df, val_df = load_data()
    train_df["ulasan_bersih"] = train_df["ulasan_bersih"].fillna("")
    val_df["ulasan_bersih"] = val_df["ulasan_bersih"].fillna("")

    print("[2/4] Membangun fitur TF-IDF ...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
    X_train = vectorizer.fit_transform(train_df["ulasan_bersih"])
    X_val = vectorizer.transform(val_df["ulasan_bersih"])
    y_train = train_df["label_encoded"]
    y_val = val_df["label_encoded"]

    print("[3/4] Melatih & tuning model ...")
    results = {}
    fitted_models = {}

    # --- Model 1: Logistic Regression ---
    print("      -> Logistic Regression (GridSearchCV)")
    lr_grid = GridSearchCV(
        LogisticRegression(max_iter=1000, class_weight="balanced"),
        param_grid={"C": [0.1, 1, 5, 10]},
        cv=5, scoring="f1", n_jobs=-1,
    )
    lr_grid.fit(X_train, y_train)
    fitted_models["Logistic Regression"] = lr_grid.best_estimator_
    results["Logistic Regression"] = evaluate(lr_grid.best_estimator_, X_val, y_val)
    results["Logistic Regression"]["best_params"] = lr_grid.best_params_

    # --- Model 2: Multinomial Naive Bayes ---
    print("      -> Multinomial Naive Bayes (GridSearchCV)")
    nb_grid = GridSearchCV(
        MultinomialNB(),
        param_grid={"alpha": [0.1, 0.5, 1.0, 2.0]},
        cv=5, scoring="f1", n_jobs=-1,
    )
    nb_grid.fit(X_train, y_train)
    fitted_models["Naive Bayes"] = nb_grid.best_estimator_
    results["Naive Bayes"] = evaluate(nb_grid.best_estimator_, X_val, y_val)
    results["Naive Bayes"]["best_params"] = nb_grid.best_params_

    # --- Model 3: Random Forest ---
    print("      -> Random Forest (GridSearchCV)")
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42, class_weight="balanced"),
        param_grid={"n_estimators": [200, 400], "max_depth": [None, 30]},
        cv=3, scoring="f1", n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    fitted_models["Random Forest"] = rf_grid.best_estimator_
    results["Random Forest"] = evaluate(rf_grid.best_estimator_, X_val, y_val)
    results["Random Forest"]["best_params"] = rf_grid.best_params_

    # --- Model 4 (opsional): XGBoost, jika library tersedia ---
    if XGBOOST_AVAILABLE:
        print("      -> XGBoost (GridSearchCV)")
        xgb_grid = GridSearchCV(
            XGBClassifier(eval_metric="logloss", random_state=42),
            param_grid={"n_estimators": [200, 400], "max_depth": [4, 6], "learning_rate": [0.1, 0.3]},
            cv=3, scoring="f1", n_jobs=-1,
        )
        xgb_grid.fit(X_train, y_train)
        fitted_models["XGBoost"] = xgb_grid.best_estimator_
        results["XGBoost"] = evaluate(xgb_grid.best_estimator_, X_val, y_val)
        results["XGBoost"]["best_params"] = xgb_grid.best_params_
    else:
        print("      -> XGBoost dilewati (library belum terinstall, jalankan: pip install xgboost)")

    print("[4/4] Memilih model terbaik berdasarkan F1-Score (data validasi) ...")
    best_name = max(results, key=lambda k: results[k]["f1"])
    best_model = fitted_models[best_name]
    print(f"      Model terbaik: {best_name} (F1={results[best_name]['f1']:.4f})")

    joblib.dump(best_model, f"{MODELS_DIR}/best_model.pkl")
    joblib.dump(vectorizer, f"{MODELS_DIR}/preprocessing.pkl")
    with open(f"{MODELS_DIR}/model_results.json", "w") as f:
        json.dump({"results": results, "best_model": best_name}, f, indent=2)
    with open(f"{MODELS_DIR}/model_comparison.md", "w") as f:
        f.write("# Perbandingan Performa Model (data validasi)\n\n")
        f.write("| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |\n")
        f.write("|---|---|---|---|---|---|\n")
        for name, r in results.items():
            mark = " **(terbaik)**" if name == best_name else ""
            f.write(
                f"| {name}{mark} | {r['accuracy']:.4f} | {r['precision']:.4f} | "
                f"{r['recall']:.4f} | {r['f1']:.4f} | {r['roc_auc']:.4f} |\n"
            )

    print(f"\nModel disimpan di '{MODELS_DIR}/best_model.pkl'")
    print(f"Vectorizer disimpan di '{MODELS_DIR}/preprocessing.pkl'")
    print(f"Tabel perbandingan disimpan di '{MODELS_DIR}/model_comparison.md'")


if __name__ == "__main__":
    main()
