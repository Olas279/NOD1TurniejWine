"""
Turniej klasyfikatorów — zbiór Wine (WERSJA STARTOWA)
"""
import argparse
import json
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.datasets import load_wine
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import all_estimators

# stałe protokołu 
SPLIT_SEED = 42
TEST_SIZE = 0.2
OUTER_SEED = 2026
OUTER_SPLITS, OUTER_REPEATS = 5, 2
INNER_SPLITS = 3
INNER_SEED = 2026         
SCORING = "f1_macro" 


# 1. Dane
def load_data():
    data = load_wine(as_frame=True)
    X, y = data.data, data.target
    return X, y, list(data.target_names)


def make_split(X, y):
    idx = np.arange(len(y))
    dev_idx, test_idx = train_test_split(
        idx, test_size=TEST_SIZE, stratify=y, random_state=SPLIT_SEED)
    return np.sort(dev_idx), np.sort(test_idx)


def data_stats(X, y, dev_idx, test_idx, out):
    rows = [
        ("n_samples", len(X)), ("n_features", X.shape[1]),
        ("n_classes", y.nunique()),
        ("missing_values", int(X.isna().sum().sum())),
        ("duplicate_feature_rows", int(X.duplicated().sum())),
        ("n_dev", len(dev_idx)), ("n_test", len(test_idx)),
    ]
    for c in sorted(y.unique()):
        rows.append((f"class_{c}_all", int((y == c).sum())))
        rows.append((f"class_{c}_dev", int((y.iloc[dev_idx] == c).sum())))
        rows.append((f"class_{c}_test", int((y.iloc[test_idx] == c).sum())))
    pd.DataFrame(rows, columns=["stat", "value"]).to_csv(
        out / "data_stats.csv", index=False)

    # statystyki opisowe (średnia, SD, min, Q1, mediana, Q3, max) — development
    desc = X.iloc[dev_idx].describe().T
    desc.to_csv(out / "feature_stats_dev.csv")
    X.iloc[dev_idx].corr().to_csv(out / "correlation_dev.csv")
    return dict(rows)


# 2. Rejestr klas all_estimators() — punkt wyjścia do tabeli 44 klas
EXCLUDED = {
    "ClassifierChain": "Zadanie wieloetykietowe; Wine ma jedną etykietę.",
    "MultiOutputClassifier": "Wiele zmiennych docelowych; Wine ma jedną.",
    "FixedThresholdClassifier": "Próg klasyfikacji binarnej; trzy klasy.",
    "TunedThresholdClassifierCV": "Optymalizacja progu binarnego; trzy klasy.",
    "LogisticRegressionCV": "Wewnętrzny dobór C; odpowiednik Pipeline + GridSearchCV.",
    "RidgeClassifierCV": "Wewnętrzny dobór alpha; odpowiednik Pipeline + GridSearchCV.",
}


def api_registry(tested_classes, out):
    rows = []
    for name, _cls in all_estimators(type_filter="classifier"):
        if name in EXCLUDED:
            status, why = "poza rankingiem", EXCLUDED[name]
        elif name in tested_classes:
            status, why = "przetestowana", ""
        else:
            status, why = "TODO", "jeszcze nie dodana do rejestru"
        rows.append((name, status, why))
    df = pd.DataFrame(rows, columns=["class", "status", "justification"])
    df.to_csv(out / "api_registry.csv", index=False)
    return df


# 3. Rejestr konfiguracji
#    base   = jawny model bazowy (z preprocessingiem, ustalone ustawienia)
#    grid   = siatka dla GridSearchCV (klucze z prefiksem model__)
def scaled(model):
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def raw(model):
    return Pipeline([("model", model)])


def build_registry():
    R = []

    def add(name, pipe, grid, prep, why):
        R.append(dict(name=name, pipe=pipe, grid=grid, prep=prep, why=why,
                      estimator=type(pipe.named_steps["model"]).__name__))

    add("Dummy (most_frequent)", raw(DummyClassifier(strategy="most_frequent")),
        {}, "brak", "punkt odniesienia")
    add("LogisticRegression", scaled(LogisticRegression(max_iter=5000)),
        {"model__C": [0.01, 0.1, 1, 10]}, "StandardScaler", "model liniowy")
    add("RidgeClassifier", scaled(RidgeClassifier()),
        {"model__alpha": [0.1, 1, 10, 100]}, "StandardScaler", "liniowy, L2")
    add("LinearSVC", scaled(LinearSVC(max_iter=20000, random_state=0)),
        {"model__C": [0.01, 0.1, 1, 10]}, "StandardScaler", "liniowy SVM")
    add("SVC (RBF)", scaled(SVC(kernel="rbf")),
        {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01]},
        "StandardScaler", "nieliniowy SVM")
    add("KNeighbors", scaled(KNeighborsClassifier()),
        {"model__n_neighbors": [3, 5, 9],
         "model__weights": ["uniform", "distance"]},
        "StandardScaler", "metoda odległościowa — wymaga skalowania")
    add("DecisionTree", raw(DecisionTreeClassifier(random_state=0)),
        {"model__max_depth": [2, 4, None], "model__min_samples_leaf": [1, 3]},
        "brak (drzewo)", "interpretowalny model nieliniowy")
    add("RandomForest", raw(RandomForestClassifier(n_estimators=200, random_state=0)),
        {"model__max_depth": [None, 5], "model__min_samples_leaf": [1, 3]},
        "brak (las)", "zespół drzew")
    add("GaussianNB", raw(GaussianNB()), {}, "brak", "prosty model probabilistyczny")
    add("MLP", scaled(MLPClassifier(solver="lbfgs", max_iter=2000, random_state=0)),
        {"model__hidden_layer_sizes": [(20,), (50,)], "model__alpha": [1e-4, 0.1]},
        "StandardScaler", "sieć neuronowa")
    # TODO: dodać pozostałe klasy (AdaBoost, Bagging, ExtraTrees, HistGB, GB,
    #       LDA, QDA, NearestCentroid, RadiusNeighbors, SGD, Perceptron,
    #       PassiveAggressive, NuSVC x2, SVC poly/sigmoid/linear, OvO, OvR,
    #       OutputCode, Calibrated, Stacking, Voting hard/soft, GaussianProcess,
    #       LabelPropagation, LabelSpreading, SelfTraining, BernoulliNB,
    #       MultinomialNB, ComplementNB, CategoricalNB, ExtraTree, ...)
    for r in R:
        r["n_candidates"] = int(np.prod([len(v) for v in r["grid"].values()])) if r["grid"] else 1
    return R





