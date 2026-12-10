"""Chapter 12: Random Forests and Bagging -- the code from the book, run top to bottom."""


# Why Many Opinions Beat One

import numpy as np

rng = np.random.default_rng(0)
guesses = 1198 + rng.normal(0, 75, size=787)

print(round(np.abs(guesses - 1198).mean()))
print(round(np.median(guesses)))

copied = 1300 + rng.normal(0, 10, size=787)
print(round(np.median(copied)))  # 1300


# Bagging: Many Models on Different Samples

rng = np.random.default_rng(0)
rows = rng.integers(0, 10, size=10)
print(np.sort(rows))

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

for seed in range(4):
    sample = X_train.sample(frac=1, replace=True, random_state=seed)
    answers = y_train.loc[sample.index]
    tree = tree_model().fit(sample, answers)
    grown = tree.named_steps["classify"]
    print(round(grown.tree_.threshold[0], 1), grown.get_n_leaves(),
          round(tree.score(X_val, y_val), 3))

from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier

bagged = Pipeline([
    ("prepare", tree_model().named_steps["prepare"]),
    ("classify", BaggingClassifier(DecisionTreeClassifier(),
                                   n_estimators=200, random_state=0)),
])
bagged.fit(X_train, y_train)
print(round(bagged.score(X_val, y_val), 3))  # 0.733


# The Random Forest

from sklearn.ensemble import RandomForestClassifier

forest = Pipeline([
    ("prepare", tree_model().named_steps["prepare"]),
    ("classify", RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                        oob_score=True, random_state=0)),
])
forest.fit(X_train, y_train)
print(round(forest.score(X_val, y_val), 3))  # 0.775

leaver = pd.DataFrame({"months": [2], "visits": [1], "distance": [12.0],
                       "contract": ["monthly"]})
prepared = forest.named_steps["prepare"].transform(leaver)
trees = forest.named_steps["classify"].estimators_
print(sum(int(tree.predict(prepared)[0]) for tree in trees))  # 252

print(round(forest.named_steps["classify"].oob_score_, 3))  # 0.717

from sklearn.datasets import load_digits

digits = load_digits()
D_train, D_val, d_train, d_val = train_test_split(
    digits.data, digits.target, test_size=0.25,
    random_state=0, stratify=digits.target)

single = DecisionTreeClassifier(random_state=0).fit(D_train, d_train)
digit_forest = RandomForestClassifier(n_estimators=300, random_state=0)
digit_forest.fit(D_train, d_train)
print(round(single.score(D_val, d_val), 3))
print(round(digit_forest.score(D_val, d_val), 3))


# Which Features Matter Most

names = forest.named_steps["prepare"].get_feature_names_out()
importance = forest.named_steps["classify"].feature_importances_
print(pd.Series(importance, index=names).round(2))

from sklearn.inspection import permutation_importance

result = permutation_importance(forest, X_val, y_val,
                                n_repeats=20, random_state=0)
print(pd.Series(result.importances_mean, index=X_val.columns).round(3))


# Strengths and Limits of Forests

rng = np.random.default_rng(7)
n = 300
age = rng.integers(1, 15, size=n)
km = (age * rng.normal(12000, 3000, size=n)).round(-2)
fuel = rng.choice(["petrol", "diesel", "electric"], size=n, p=[0.5, 0.3, 0.2])
gearbox = rng.choice(["manual", "automatic"], size=n)
noise = rng.normal(0, 1500, size=n)
price = (32000 - 1200 * age - 0.04 * km
         + 4000 * (fuel == "electric") + 1500 * (gearbox == "automatic") + noise)
cars = pd.DataFrame({"age": age, "km": km, "fuel": fuel,
                     "gearbox": gearbox, "price": price.round(-1)})
cars.loc[rng.choice(n, size=24, replace=False), "km"] = np.nan

car_X = cars[["age", "km", "fuel", "gearbox"]]
car_rest, car_test, price_rest, price_test = train_test_split(
    car_X, cars["price"], test_size=0.2, random_state=42)
car_train, car_val, price_train, price_val = train_test_split(
    car_rest, price_rest, test_size=0.25, random_state=42)

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

car_prepare = ColumnTransformer([
    ("numbers", Pipeline([("fill", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), ["age", "km"]),
    ("categories", OneHotEncoder(handle_unknown="ignore"), ["fuel", "gearbox"]),
])

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

line = Pipeline([("prepare", car_prepare), ("regress", LinearRegression())])
car_forest = Pipeline([("prepare", car_prepare),
                       ("regress", RandomForestRegressor(n_estimators=300,
                                                         random_state=0))])
for car_model in [line, car_forest]:
    car_model.fit(car_train, price_train)
    print(round(mean_absolute_error(price_val, car_model.predict(car_val))))

old = pd.DataFrame({"age": [14, 20, 30], "km": [170000, 240000, 360000],
                    "fuel": ["petrol"] * 3, "gearbox": ["manual"] * 3})
print(line.predict(old).round(-1))
print(car_forest.predict(old).round(-1))


# Practice and Review

for size in [10, 50, 787, 5000]:
    rng = np.random.default_rng(0)
    crowd = 1198 + rng.normal(0, 75, size=size)
    print(size, round(abs(np.median(crowd) - 1198)))

rng = np.random.default_rng(0)
rows = rng.integers(0, 1000, size=1000)
print(len(np.unique(rows)))  # 622

for features in [1, 2, 4]:
    model = Pipeline([
        ("prepare", tree_model().named_steps["prepare"]),
        ("classify", RandomForestClassifier(
            n_estimators=300, min_samples_leaf=20,
            max_features=features, random_state=0)),
    ])
    model.fit(X_train, y_train)
    print(features, round(model.score(X_val, y_val), 3))
