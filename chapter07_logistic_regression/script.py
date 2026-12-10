"""Chapter 7: Logistic Regression -- the code from the book, run top to bottom."""


# From Numbers to Categories

import numpy as np
import pandas as pd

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
print(members["cancelled"].mean().round(3))  # 0.392

from sklearn.model_selection import train_test_split

X = members[["months", "visits", "distance", "contract"]]
y = members["cancelled"]
X_rest, X_test, y_rest, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_rest, y_rest, test_size=0.25, random_state=42, stratify=y_rest)

from sklearn.linear_model import LinearRegression

straight = LinearRegression().fit(X_train[["visits"]], y_train)
few_visits = pd.DataFrame({"visits": [0, 5, 15, 23]})
print(straight.predict(few_visits).round(2))  # [ 0.69  0.39 -0.2  -0.68]


# The Sigmoid Curve

scores = np.array([-4, -2, 0, 2, 4])
print((1 / (1 + np.exp(-scores))).round(3))  # [0.018 0.119 0.5   0.881 0.982]


# Training a Logistic Regression Model

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

prepare = ColumnTransformer([
    ("numbers", StandardScaler(), ["months", "visits", "distance"]),
    ("categories", OneHotEncoder(drop="if_binary"), ["contract"]),
])
classifier = Pipeline([("prepare", prepare),
                       ("classify", LogisticRegression())])
classifier.fit(X_train, y_train)

print(classifier.predict_proba(X_val.head(4)).round(2))
print(classifier.predict(X_val.head(4)))

chance = classifier.predict_proba(X_val)[:, 1]
offer = (chance >= 0.3).astype(int)
print(offer.sum())  # 73

print(round(classifier.score(X_val, y_val), 3))  # 0.808
print(round((y_val == 0).mean(), 3))  # 0.608


# Reading the Results

names = classifier.named_steps["prepare"].get_feature_names_out()
weights = classifier.named_steps["classify"].coef_[0]
print(pd.Series(weights, index=names).round(2))

pair = pd.DataFrame({"months": [24, 2], "visits": [10, 1],
                     "distance": [2.0, 12.0],
                     "contract": ["yearly", "monthly"]})
print(classifier.predict_proba(pair)[:, 1].round(2))  # [0.02 0.86]


# More Than Two Classes

from sklearn.datasets import load_digits

digits = load_digits()
print(digits.data.shape)  # (1797, 64)
print(digits.images[0].astype(int))

D_train, D_val, d_train, d_val = train_test_split(
    digits.data, digits.target, test_size=0.25,
    random_state=0, stratify=digits.target)
reader = Pipeline([("scale", StandardScaler()),
                   ("classify", LogisticRegression(max_iter=1000))])
reader.fit(D_train, d_train)
print(round(reader.score(D_val, d_val), 3))  # 0.969

print(reader.predict_proba(D_val[:1]).round(2))


# Practice and Review

print(round(1 / (1 + np.exp(-1)), 3))  # 0.731

for threshold in [0.2, 0.3, 0.4, 0.5]:
    offer = chance >= threshold
    caught = (offer & (y_val == 1)).sum()
    wasted = offer.sum() - caught
    missed = (y_val == 1).sum() - caught
    print(threshold, offer.sum(), caught, wasted, missed * 40 + wasted)

three = pd.DataFrame({"months": [12, 30, 6], "visits": [4, 12, 0],
                      "distance": [5.0, 1.5, 14.0],
                      "contract": ["monthly", "yearly", "monthly"]})
print(classifier.predict_proba(three)[:, 1].round(2))  # [0.53 0.01 0.9 ]
