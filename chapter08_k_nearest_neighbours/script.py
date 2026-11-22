"""Chapter 8: K Nearest Neighbours -- code from the book, run top to bottom."""


import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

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

prepare = ColumnTransformer([
    ("numbers", StandardScaler(), ["months", "visits", "distance"]),
    ("categories", OneHotEncoder(drop="if_binary"), ["contract"]),
])
classifier = Pipeline([("prepare", prepare),
                       ("classify", LogisticRegression())])
classifier.fit(X_train, y_train)


# Learning from Your Neighbours

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.neighbors import KNeighborsClassifier

def neighbours_model(k, number_step):
    prepare = ColumnTransformer([
        ("numbers", number_step, ["months", "visits", "distance"]),
        ("categories", OneHotEncoder(drop="if_binary"), ["contract"]),
    ])
    return Pipeline([("prepare", prepare),
                     ("classify", KNeighborsClassifier(n_neighbors=k))])

finder = neighbours_model(25, StandardScaler())
finder.fit(X_train, y_train)

newcomer = pd.DataFrame({"months": [4], "visits": [2.0],
                         "distance": [9.0], "contract": ["monthly"]})
print(finder.predict_proba(newcomer).round(2))

prepared = finder.named_steps["prepare"].transform(newcomer)
distances, rows = finder.named_steps["classify"].kneighbors(prepared)
print(y_train.iloc[rows[0]].sum())

print(X_train.iloc[rows[0][:5]])

# Measuring Distance Between Points

print(np.sqrt((5 - 2) ** 2 + (5 - 9) ** 2))

# Choosing the Value of K

for k in [1, 5, 25, 151]:
    model = neighbours_model(k, StandardScaler()).fit(X_train, y_train)
    print(k, round(model.score(X_train, y_train), 3),
          round(model.score(X_val, y_val), 3))

# Why Scaling Matters So Much Here

metres_train = X_train.assign(distance=X_train["distance"] * 1000)
metres_val = X_val.assign(distance=X_val["distance"] * 1000)

for step in ["passthrough", StandardScaler()]:
    model = neighbours_model(25, step).fit(metres_train, y_train)
    print(round(model.score(metres_val, y_val), 3))

# Strengths and Weaknesses

# Practice and Review

# What Comes Next
