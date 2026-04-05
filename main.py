import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score, classification_report,
    precision_score, recall_score, f1_score, confusion_matrix
)
import mlflow
import mlflow.sklearn
import psutil
import time

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("HeartDisease_Prediction")


#  Data preprocessing 
def preprocess_data(data):
    data['age_thalach_ratio']   = data['age'] / (data['thalach'] + 1)
    data['chol_per_age']        = data['chol'] / (data['age'] + 1)
    data['bp_chol_product']     = data['trestbps'] * data['chol'] / 10000
    data['thalach_exang']       = data['thalach'] * (1 - data['exang'])
    data['oldpeak_slope']       = data['oldpeak'] * (data['slope'] + 1)

    data['high_age']          = (data['age']     > 55  ).astype(int)
    data['low_thalach']       = (data['thalach'] < 140 ).astype(int)
    data['high_oldpeak']      = (data['oldpeak'] > 1.5 ).astype(int)
    data['typical_angina']    = (data['cp']      == 0  ).astype(int)
    data['reversible_defect'] = (data['thal']    == 3  ).astype(int)
    data['multi_vessel']      = (data['ca']      >= 2  ).astype(int)

    target_col = 'target'
    numeric_features = [c for c in data.columns if c != target_col]

    scaler = MinMaxScaler()
    data[numeric_features] = scaler.fit_transform(data[numeric_features])
    X = data.drop(target_col, axis=1)
    y = data[target_col]
    return X, y


#  Algorithm 1: Gaussian Naive Bayes
def train_gnb_model(X_train, y_train):
    best_score, best_vs = 0, 1e-9
    for vs in [1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6]:
        clf   = GaussianNB(var_smoothing=vs)
        score = cross_val_score(clf, X_train, y_train, cv=5,
                                scoring='accuracy').mean()
        if score > best_score:
            best_score, best_vs = score, vs

    print(f"  Best var_smoothing: {best_vs}  (CV accuracy: {best_score:.4f})")
    clf = GaussianNB(var_smoothing=best_vs)
    clf.fit(X_train, y_train)
    return clf


#  Algorithm 2: Decision Tree 
def train_dt_model(X_train, y_train):
    best_score, best_depth = 0, 5
    for depth in [3, 4, 5, 6, 7, 8, None]:
        clf   = DecisionTreeClassifier(
            max_depth=depth, criterion='gini',
            class_weight='balanced', random_state=42
        )
        score = cross_val_score(clf, X_train, y_train, cv=5,
                                scoring='accuracy').mean()
        if score > best_score:
            best_score, best_depth = score, depth

    print(f"  Best max_depth: {best_depth}  (CV accuracy: {best_score:.4f})")
    clf = DecisionTreeClassifier(
        max_depth=best_depth,
        min_samples_split=5,
        min_samples_leaf=3,
        criterion='gini',
        class_weight='balanced',
        random_state=42
    )
    clf.fit(X_train, y_train)
    return clf


#  Model evaluation 
def evaluate_model(model, X_test, y_test):
    y_pred   = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"  Accuracy: {accuracy:.4f}")
    print("  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Disease', 'Disease']))


#  MLflow logging 
def log_to_mlflow(model, model_name, X_train, X_test, y_train, y_test):
    with mlflow.start_run(run_name=model_name):
        for param, value in model.get_params().items():
            mlflow.log_param(param, value)

        y_pred    = model.predict(X_test)
        accuracy  = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='macro', zero_division=0)
        recall    = recall_score(y_test, y_pred, average='macro', zero_division=0)
        f1        = f1_score(y_test, y_pred, average='macro', zero_division=0)
        cm        = confusion_matrix(y_test, y_pred)

        mlflow.log_metric("accuracy",  accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall",    recall)
        mlflow.log_metric("f1-score",  f1)

        mlflow.log_metrics({
            "true_positive":  int(cm[1][1]),
            "false_positive": int(cm[0][1]),
            "true_negative":  int(cm[0][0]),
            "false_negative": int(cm[1][0])
        })

        mlflow.log_metric("system_cpu_usage",    psutil.cpu_percent(interval=1))
        mlflow.log_metric("system_memory_usage", psutil.virtual_memory().percent)

        t0 = time.time()
        model.fit(X_train, y_train)
        mlflow.log_metric("system_model_training", time.time() - t0)

        evaluate_model(model, X_test, y_test)
        mlflow.sklearn.log_model(
            model,
            name=model_name,
            serialization_format='skops',
            pip_requirements=['scikit-learn==1.8.0', 'skops==0.13.0']
        )

        print(f"\n  [MLflow] {model_name} logged")
        print(f"  accuracy={accuracy:.4f} | precision={precision:.4f} | "
              f"recall={recall:.4f} | f1={f1:.4f}")
        print(f"  TP={cm[1][1]} FP={cm[0][1]} TN={cm[0][0]} FN={cm[1][0]}")

def main():
    data = pd.read_csv("data/heart_disease.csv")
    print(f"Dataset loaded: {data.shape[0]} rows × {data.shape[1]} columns")

    X, y = preprocess_data(data)
    print(f"Features after engineering: {X.shape[1]}")
    print(f"Class balance — No Disease: {(y==0).sum()} | Disease: {(y==1).sum()}")

    # 75% train, 25% test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")

    # Algorithm 1: Gaussian Naive Bayes
    print("\n" + "=" * 60)
    print("  ALGORITHM 1: Gaussian Naive Bayes")
    print("=" * 60)
    gnb = train_gnb_model(X_train, y_train)
    log_to_mlflow(gnb, "GaussianNB", X_train, X_test, y_train, y_test)

    # Algorithm 2: Decision Tree
    print("\n" + "=" * 60)
    print("  ALGORITHM 2: Decision Tree Classifier")
    print("=" * 60)
    dt = train_dt_model(X_train, y_train)
    log_to_mlflow(dt, "DecisionTree", X_train, X_test, y_train, y_test)

    # Final comparison
    print("\n" + "=" * 60)
    print("  FINAL ACCURACY COMPARISON")
    print("=" * 60)
    for name, model in [("GaussianNB", gnb), ("DecisionTree", dt)]:
        acc = accuracy_score(y_test, model.predict(X_test))
        print(f"  {name:<20} {acc:.4f}")
    print("\n  MLflow logging complete.")
    print("  Open http://localhost:5000 to view all runs.")


if __name__ == "__main__":
    main()
