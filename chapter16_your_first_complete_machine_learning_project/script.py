"""Chapter 16: Your First Complete Machine Learning Project -- the code from the book, run top to bottom."""


# Exploring and Preparing the Data

import numpy as np
import pandas as pd

rng = np.random.default_rng(16)
n = 2000
distance = rng.gamma(2.0, 90, n).round().clip(5, 1200)
weight = rng.gamma(1.6, 2.5, n).round(1).clip(0.1, 30)
service = rng.choice(["standard", "express"], n, p=[0.7, 0.3])
region = rng.choice(["north", "south", "east", "west"], n, p=[0.25, 0.3, 0.25, 0.2])
day = rng.choice(["weekday", "weekend"], n, p=[0.8, 0.2])
weather = rng.choice(["clear", "rain", "snow"], n, p=[0.6, 0.3, 0.1])
load = rng.uniform(40, 100, n).round()

score = (-3.6 + 0.006 * distance + 0.06 * weight - 1.6 * (service == "express")
         + 1.0 * (weather == "rain") + 2.6 * (weather == "snow")
         + 2.2 * (load > 85) + 1.2 * (day == "weekend") + 0.7 * (region == "north"))
late = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)

weather = np.where(rng.random(n) < 0.05, None, weather)
load = np.where(rng.random(n) < 0.04, np.nan, load)
promised = np.where(service == "express", 1, 3)
transit = np.where(late == 1, promised + rng.integers(1, 4, n),
                   (promised - rng.integers(0, 2, n)).clip(1))

parcels = pd.DataFrame({
    "parcel_id": [f"P{i:05d}" for i in range(1, n + 1)],
    "distance": distance, "weight": weight, "service": service,
    "region": region, "day": day, "weather": weather, "load": load,
    "transit_days": transit, "late": late})
print(parcels.head(3).T)

print(parcels.isna().sum())

print(parcels["late"].mean().round(3))  # 0.284

print(parcels[["distance", "weight", "load"]].describe().round(1))

print(parcels.groupby("weather")["late"].mean().round(2))

bands = pd.cut(parcels["load"], [40, 55, 70, 85, 100], include_lowest=True)
print(parcels.groupby(bands, observed=True)["late"].mean().round(2))

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score

leaky = pd.get_dummies(parcels[["transit_days", "service"]])
scores = cross_val_score(DecisionTreeClassifier(), leaky, parcels["late"], cv=5)
print(scores.mean())  # 1.0

from sklearn.model_selection import train_test_split

X = parcels.drop(columns=["parcel_id", "transit_days", "late"])
y = parcels["late"]
X_rest, X_test, y_rest, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print(len(X_rest), len(X_test))  # 1600 400

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

numbers = Pipeline([("fill", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler())])
categories = Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                       ("encode", OneHotEncoder(handle_unknown="ignore"))])
prepare = ColumnTransformer([
    ("numbers", numbers, ["distance", "weight", "load"]),
    ("categories", categories, ["service", "region", "day", "weather"])])


# Building and Comparing Models

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

candidates = {
    "baseline": DummyClassifier(),
    "logistic": LogisticRegression(),
    "neighbours": KNeighborsClassifier(n_neighbors=25),
    "tree": DecisionTreeClassifier(max_depth=4, random_state=0),
    "svm": SVC(),
    "forest": RandomForestClassifier(n_estimators=300, random_state=0)}

from sklearn.model_selection import StratifiedKFold, cross_validate

folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
for name, model in candidates.items():
    pipe = Pipeline([("prepare", prepare), ("classify", model)])
    scores = cross_validate(pipe, X_rest, y_rest, cv=folds,
                            scoring=["accuracy", "roc_auc"])
    print(f"{name:11} {scores['test_accuracy'].mean():.3f} "
          f"{scores['test_roc_auc'].mean():.3f}")


# Tuning and Testing the Final Model

from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint

ranges = {"classify__min_samples_leaf": randint(1, 60),
          "classify__max_features": [0.3, 0.5, 0.7, 1.0]}
forest = Pipeline([
    ("prepare", prepare),
    ("classify", RandomForestClassifier(n_estimators=300, random_state=0))])
search = RandomizedSearchCV(forest, ranges, n_iter=20, cv=folds, scoring="roc_auc",
                            random_state=0, n_jobs=-1)
search.fit(X_rest, y_rest)
print(search.best_params_, round(search.best_score_, 3))

from sklearn.model_selection import cross_val_predict

chance = cross_val_predict(search.best_estimator_, X_rest, y_rest, cv=folds,
                           method="predict_proba")[:, 1]

MISSED, WARN = 10, 2

def cost_per_parcel(truth, warned):
    missed = ((truth == 1) & ~warned).sum()
    return (MISSED * missed + WARN * warned.sum()) / len(truth)

for threshold in [0.1, 0.2, 0.3, 0.4, 0.5]:
    print(threshold, round(cost_per_parcel(y_rest.values, chance >= threshold), 2))
print("nobody", round(cost_per_parcel(y_rest.values, chance > 1), 2))
print("everyone", round(cost_per_parcel(y_rest.values, chance >= 0), 2))

from sklearn.metrics import roc_auc_score

final = search.best_estimator_
test_chance = final.predict_proba(X_test)[:, 1]
print(round(roc_auc_score(y_test, test_chance), 3))  # 0.823

from sklearn.metrics import confusion_matrix

warned = test_chance >= 0.2
print(confusion_matrix(y_test, warned))
print(round(cost_per_parcel(y_test.values, warned), 2))
print(round(cost_per_parcel(y_test.values, test_chance >= 0), 2))


# Presenting Your Results

from sklearn.inspection import permutation_importance

result = permutation_importance(final, X_test, y_test, scoring="roc_auc",
                                n_repeats=10, random_state=0)

importance = pd.Series(result.importances_mean, index=X_test.columns)
print(importance.sort_values(ascending=False).round(3))

import joblib

joblib.dump(final, "late_parcels.joblib")
model = joblib.load("late_parcels.joblib")

tomorrow = pd.DataFrame({
    "distance": [40, 620], "weight": [1.2, 9.5], "service": ["express", "standard"],
    "region": ["south", "north"], "day": ["weekday", "weekend"],
    "weather": ["clear", "snow"], "load": [60, 92]})
risk = model.predict_proba(tomorrow)[:, 1]
print(risk.round(2), risk >= 0.2)


# Practice and Review

MISSED, WARN = 10, 4
for threshold in [0.2, 0.3, 0.4, 0.5]:
    print(threshold, round(cost_per_parcel(y_rest.values, chance >= threshold), 2))
print("nobody", round(cost_per_parcel(y_rest.values, chance > 1), 2))
print("everyone", round(cost_per_parcel(y_rest.values, chance >= 0), 2))

X_busy = X_rest.assign(busy=(X_rest["load"] > 85).astype(int))
prepare_busy = ColumnTransformer([
    ("numbers", numbers, ["distance", "weight", "load", "busy"]),
    ("categories", categories, ["service", "region", "day", "weather"])])
for name in ["logistic", "forest"]:
    before = Pipeline([("prepare", prepare), ("classify", candidates[name])])
    after = Pipeline([("prepare", prepare_busy), ("classify", candidates[name])])
    a = cross_val_score(before, X_rest, y_rest, cv=folds, scoring="roc_auc").mean()
    b = cross_val_score(after, X_busy, y_rest, cv=folds, scoring="roc_auc").mean()
    print(name, round(a, 3), round(b, 3))

from scipy.stats import loguniform

logistic = Pipeline([("prepare", prepare), ("classify", LogisticRegression())])
search_c = RandomizedSearchCV(logistic, {"classify__C": loguniform(0.001, 100)},
                              n_iter=20, cv=folds, scoring="roc_auc", random_state=0)
search_c.fit(X_rest, y_rest)
print(round(search_c.best_params_["classify__C"], 2), round(search_c.best_score_, 3))
