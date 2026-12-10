"""Chapter 14: Tuning Your Model -- the code from the book, run top to bottom."""


# Parameters and Hyperparameters

from sklearn.neighbors import KNeighborsClassifier

print(", ".join(sorted(KNeighborsClassifier().get_params())))


# Grid Search

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(5)
n = 600
months = rng.integers(1, 37, size=n)
visits = rng.gamma(2.0, 2.5, size=n).round().clip(0, 25)
distance = rng.uniform(0.5, 15, size=n).round(1)
contract = rng.choice(["monthly", "yearly"], size=n, p=[0.6, 0.4])
score = (0.6 - 0.45 * visits + 0.12 * distance - 0.04 * months
         + 1.3 * (contract == "monthly"))
chance = 1 / (1 + np.exp(-score))
cancelled = (rng.random(n) < chance).astype(int)
members = pd.DataFrame({"months": months, "visits": visits,
                        "distance": distance, "contract": contract,
                        "cancelled": cancelled})

X = members[["months", "visits", "distance", "contract"]]
y = members["cancelled"]
X_rest, X_test, y_rest, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_rest, y_rest, test_size=0.25, random_state=42, stratify=y_rest)

from sklearn.model_selection import StratifiedKFold

folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def make_pipeline(model, scale=True):
    numbers = StandardScaler() if scale else "passthrough"
    prepare = ColumnTransformer([
        ("numbers", numbers, ["months", "visits", "distance"]),
        ("categories", OneHotEncoder(drop="if_binary"), ["contract"]),
    ])
    return Pipeline([("prepare", prepare), ("classify", model)])

from sklearn.model_selection import GridSearchCV

search = GridSearchCV(make_pipeline(KNeighborsClassifier()),
                      {"classify__n_neighbors": [1, 5, 11, 21, 41, 81]},
                      cv=folds)
search.fit(X_rest, y_rest)
print(search.best_params_, round(search.best_score_, 3))

results = pd.DataFrame(search.cv_results_)
print(results[["param_classify__n_neighbors", "mean_test_score",
               "std_test_score"]].round(3))

from sklearn.tree import DecisionTreeClassifier

grid = {"classify__max_depth": [2, 3, 4, 6, None],
        "classify__min_samples_leaf": [1, 10, 20, 40]}
tree_search = GridSearchCV(make_pipeline(DecisionTreeClassifier(random_state=0),
                                         scale=False), grid, cv=folds)
tree_search.fit(X_rest, y_rest)
print(tree_search.best_params_, round(tree_search.best_score_, 3))


# Random Search

from scipy.stats import loguniform

print(loguniform(0.01, 100).rvs(size=6, random_state=0).round(3))

from sklearn.model_selection import RandomizedSearchCV
from sklearn.svm import SVC

ranges = {"classify__C": loguniform(0.01, 100),
          "classify__gamma": loguniform(0.001, 10)}
svm_random = RandomizedSearchCV(make_pipeline(SVC()), ranges, n_iter=25,
                                cv=folds, random_state=0)
svm_random.fit(X_rest, y_rest)
print({k: round(float(v), 3) for k, v in svm_random.best_params_.items()})
print(round(svm_random.best_score_, 3))


# Tuning a Whole Pipeline

from sklearn.linear_model import LogisticRegression

options = [
    {"classify": [LogisticRegression()], "classify__C": [0.1, 0.3, 1, 3]},
    {"classify": [KNeighborsClassifier()], "classify__n_neighbors": [11, 21, 41]},
    {"classify": [SVC()], "classify__C": [0.1, 1, 10]},
]
contest = GridSearchCV(make_pipeline(LogisticRegression()), options,
                       cv=folds, n_jobs=-1)
contest.fit(X_rest, y_rest)
print(contest.best_params_, round(contest.best_score_, 3))


# Keeping the Test Set Honest

final = contest.best_estimator_
print(round(final.score(X_test, y_test), 3))  # 0.783

peek = {}
for k in range(1, 122, 2):
    model = make_pipeline(KNeighborsClassifier(k)).fit(X_rest, y_rest)
    peek[k] = model.score(X_test, y_test)
best_k = max(peek, key=peek.get)
print(best_k, round(peek[best_k], 3))  # 63 0.8

rng = np.random.default_rng(99)
n = 5000
months = rng.integers(1, 37, size=n)
visits = rng.gamma(2.0, 2.5, size=n).round().clip(0, 25)
distance = rng.uniform(0.5, 15, size=n).round(1)
contract = rng.choice(["monthly", "yearly"], size=n, p=[0.6, 0.4])

score = (0.6 - 0.45 * visits + 0.12 * distance - 0.04 * months
         + 1.3 * (contract == "monthly"))
true_chance = 1 / (1 + np.exp(-score))
fresh_y = (rng.random(n) < true_chance).astype(int)
fresh = pd.DataFrame({"months": months, "visits": visits,
                      "distance": distance, "contract": contract})

peeked = make_pipeline(KNeighborsClassifier(63)).fit(X_rest, y_rest)
print(round(peeked.score(fresh, fresh_y), 3))
print(round(final.score(fresh, fresh_y), 3))
print(round(((true_chance >= 0.5).astype(int) == fresh_y).mean(), 3))


# Practice and Review

grid = {"classify__n_neighbors": [1, 5, 11, 21, 41, 81],
        "classify__weights": ["uniform", "distance"]}
search = GridSearchCV(make_pipeline(KNeighborsClassifier()), grid, cv=folds)
search.fit(X_rest, y_rest)
print(search.best_params_, round(search.best_score_, 3))

svm_random = RandomizedSearchCV(make_pipeline(SVC()), ranges, n_iter=60,
                                cv=folds, random_state=0)
svm_random.fit(X_rest, y_rest)
print({k: round(float(v), 3) for k, v in svm_random.best_params_.items()})
print(round(svm_random.best_score_, 3))

from scipy.stats import randint
from sklearn.ensemble import RandomForestClassifier

ranges = {"classify__n_estimators": randint(50, 501),
          "classify__min_samples_leaf": randint(1, 41)}
forest_search = RandomizedSearchCV(
    make_pipeline(RandomForestClassifier(random_state=0), scale=False),
    ranges, n_iter=20, cv=folds, random_state=0)
forest_search.fit(X_rest, y_rest)
print(forest_search.best_params_, round(forest_search.best_score_, 3))
