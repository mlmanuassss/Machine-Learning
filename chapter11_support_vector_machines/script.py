"""Chapter 11: Support Vector Machines -- the code from the book, run top to bottom."""


# The Widest Street Between Two Classes

import numpy as np
import pandas as pd

students = pd.DataFrame({
    "study": [1, 2, 2, 3, 4, 3, 6, 7, 7, 8, 9, 6],
    "sleep": [5, 4, 7, 5, 6, 8, 7, 5, 8, 6, 7, 9],
    "passed": [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
})

from sklearn.svm import SVC

street = SVC(kernel="linear", C=1000)
street.fit(students[["study", "sleep"]], students["passed"])
print(street.coef_, street.intercept_)

new = pd.DataFrame({"study": [5, 5.5], "sleep": [6, 6]})
print(street.predict(new))
print(street.decision_function(new).round(2))


# Support Vectors: The Points That Matter

print(street.support_vectors_)

print(round(2 / np.linalg.norm(street.coef_), 2))  # 2.24


# Soft Margins: Allowing a Few Mistakes

extra = pd.DataFrame({"study": [3.5], "sleep": [6.5], "passed": [1]})
untidy = pd.concat([students, extra], ignore_index=True)

for C in [0.1, 1000]:
    street = SVC(kernel="linear", C=C)
    street.fit(untidy[["study", "sleep"]], untidy["passed"])
    width = 2 / np.linalg.norm(street.coef_)
    print(C, round(width, 2), len(street.support_))


# When a Straight Line Is Not Enough

temp = np.array([10, 13, 16, 18, 20, 22, 24, 26, 29, 32, 35])
comfy = np.array([0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0])

flat = SVC(kernel="linear", C=1000)
flat.fit(temp.reshape(-1, 1), comfy)
print(round(flat.score(temp.reshape(-1, 1), comfy), 3))  # 0.545

lifted = np.column_stack([temp, (temp - 22) ** 2])
flat.fit(lifted, comfy)
print(flat.score(lifted, comfy))  # 1.0

from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split

R, r = make_circles(n_samples=200, noise=0.08, factor=0.45, random_state=1)
R_train, R_val, r_train, r_val = train_test_split(R, r, test_size=0.5,
                                                  random_state=0)
for kernel in ["linear", "rbf"]:
    rings = SVC(kernel=kernel).fit(R_train, r_train)
    print(kernel, rings.score(R_val, r_val))


# Training a Support Vector Machine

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
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def svm_model(kernel, C=1, gamma="scale"):
    prepare = ColumnTransformer([
        ("numbers", StandardScaler(), ["months", "visits", "distance"]),
        ("categories", OneHotEncoder(drop="if_binary"), ["contract"]),
    ])
    return Pipeline([("prepare", prepare),
                     ("classify", SVC(kernel=kernel, C=C, gamma=gamma))])

for kernel in ["linear", "rbf"]:
    for C in [0.1, 1, 10]:
        model = svm_model(kernel, C).fit(X_train, y_train)
        print(kernel, C, round(model.score(X_train, y_train), 3),
              round(model.score(X_val, y_val), 3))

for gamma in [0.1, 1, 10, 100]:
    model = svm_model("rbf", 1, gamma).fit(X_train, y_train)
    print(gamma, round(model.score(X_train, y_train), 3),
          round(model.score(X_val, y_val), 3))


# Practice and Review

moved = students.copy()
moved.loc[10, "study"] = 10
street = SVC(kernel="linear", C=1000)
street.fit(moved[["study", "sleep"]], moved["passed"])
print(street.coef_, street.intercept_)

moved = students.copy()
moved.loc[4, "study"] = 3
street.fit(moved[["study", "sleep"]], moved["passed"])
print(street.coef_.round(2), street.intercept_.round(2))

lifted15 = np.column_stack([temp, (temp - 15) ** 2])
flat.fit(lifted15, comfy)
print(flat.score(lifted15, comfy))  # 1.0

for gamma in [0.1, 1, 10, 100]:
    rings = SVC(kernel="rbf", gamma=gamma).fit(R_train, r_train)
    print(gamma, rings.score(R_train, r_train), rings.score(R_val, r_val))
