"""Chapter 10: Decision Trees -- the code from the book, run top to bottom."""


# Deciding Like a Flowchart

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

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text

def tree_model(depth=None, leaf=1):
    prepare = ColumnTransformer([
        ("numbers", "passthrough", ["months", "visits", "distance"]),
        ("categories", OneHotEncoder(drop="if_binary"), ["contract"]),
    ], verbose_feature_names_out=False)
    tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf,
                                  random_state=0)
    return Pipeline([("prepare", prepare), ("classify", tree)])

small = tree_model(depth=2).fit(X_train, y_train)
names = list(small.named_steps["prepare"].get_feature_names_out())
print(export_text(small.named_steps["classify"], feature_names=names,
                  show_weights=True))


# How a Tree Chooses a Question

def gini(answers):
    p = answers.mean()
    return 1 - p ** 2 - (1 - p) ** 2

print(round(gini(y_train), 3))  # 0.477

rare = X_train["visits"] <= 4.5
print(round(gini(y_train[rare]), 3), round(gini(y_train[~rare]), 3))  # 0.49 0.317


# Growing and Limiting a Tree

full = tree_model().fit(X_train, y_train)
grown = full.named_steps["classify"]
print(grown.get_depth(), grown.get_n_leaves())
print(full.score(X_train, y_train), round(full.score(X_val, y_val), 3))

for depth in [1, 2, 3, 4, 5, 6, None]:
    model = tree_model(depth=depth).fit(X_train, y_train)
    print(depth, round(model.score(X_train, y_train), 3),
          round(model.score(X_val, y_val), 3))


# Reading and Drawing a Tree

tree3 = tree_model(depth=3).fit(X_train, y_train)
importance = tree3.named_steps["classify"].feature_importances_
print(pd.Series(importance, index=names).round(2))

from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 5))
plot_tree(small.named_steps["classify"], feature_names=names,
          class_names=["stay", "cancel"], filled=True)
plt.show()


# Trees for Predicting Numbers

from sklearn.metrics import mean_absolute_error

rng = np.random.default_rng(11)
speed = rng.uniform(20, 130, size=30).round()
litres = (5 + 0.0012 * (speed - 70) ** 2
          + rng.normal(0, 0.5, size=30)).round(1)
trips = pd.DataFrame({"speed": speed, "litres": litres})
speed_train, speed_val, fuel_train, fuel_val = train_test_split(
    trips[["speed"]], trips["litres"], test_size=0.5, random_state=0)

from sklearn.tree import DecisionTreeRegressor

fuel_tree = DecisionTreeRegressor(max_depth=2, random_state=0)
fuel_tree.fit(speed_train, fuel_train)
print(export_text(fuel_tree, feature_names=["speed"]))

for depth in [1, 2, 3, None]:
    fuel_tree = DecisionTreeRegressor(max_depth=depth, random_state=0)
    fuel_tree.fit(speed_train, fuel_train)
    error = mean_absolute_error(fuel_val, fuel_tree.predict(speed_val))
    print(depth, round(error, 2))


# Practice and Review

short = X_train["months"] <= 12
a, b = y_train[short], y_train[~short]
print(round((len(a) * gini(a) + len(b) * gini(b)) / 360, 3))  # 0.476

for leaf in [5, 10, 20, 40]:
    model = tree_model(leaf=leaf).fit(X_train, y_train)
    print(leaf, model.named_steps["classify"].get_n_leaves(),
          round(model.score(X_train, y_train), 3),
          round(model.score(X_val, y_val), 3))

me = pd.DataFrame({"months": [10], "visits": [6], "distance": [3.0],
                   "contract": ["monthly"]})
print(small.predict_proba(me).round(2))
