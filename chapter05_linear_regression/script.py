"""Chapter 5: Linear Regression -- the code from the book, run top to bottom."""


# Finding the Best Line Through the Data

import pandas as pd

six = pd.DataFrame({"age": [2, 4, 5, 7, 9, 12],
                    "price": [27, 24, 23, 19, 17, 11]})


# Measuring Error

guess = -1.5 * six["age"] + 30
errors = six["price"] - guess
print(errors.tolist())  # [0.0, 0.0, 0.5, -0.5, 0.5, -1.0]
print(round((errors ** 2).mean(), 3))  # 0.292


# Training a Linear Regression Model

from sklearn.linear_model import LinearRegression

line = LinearRegression()
line.fit(six[["age"]], six["price"])
print(line.coef_.round(2), round(line.intercept_, 2))  # [-1.58] 30.44

errors = six["price"] - line.predict(six[["age"]])
print(round((errors ** 2).mean(), 3))  # 0.215

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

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

X = cars[["age", "km", "fuel", "gearbox"]]
y = cars["price"]
X_rest, X_test, y_rest, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(
    X_rest, y_rest, test_size=0.25, random_state=42)

number_steps = Pipeline([
    ("fill", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
prepare = ColumnTransformer([
    ("numbers", number_steps, ["age", "km"]),
    ("categories", OneHotEncoder(handle_unknown="ignore"),
     ["fuel", "gearbox"]),
])
model = Pipeline([
    ("prepare", prepare),
    ("regress", LinearRegression()),
])
model.fit(X_train, y_train)

from sklearn.metrics import (mean_absolute_error,
                             root_mean_squared_error, r2_score)

predicted = model.predict(X_val)
print(round(mean_absolute_error(y_val, predicted)))  # 1236
print(round(root_mean_squared_error(y_val, predicted)))  # 1562
print(round(r2_score(y_val, predicted), 3))  # 0.945


# Reading the Coefficients

names = model.named_steps["prepare"].get_feature_names_out()
weights = model.named_steps["regress"].coef_
print(pd.Series(weights, index=names).round(0))


# When a Straight Line Is Not Enough

stopping = pd.DataFrame({"mph": [20, 30, 40, 50, 60, 70],
                         "metres": [12, 23, 36, 53, 73, 96]})
straight = LinearRegression().fit(stopping[["mph"]], stopping["metres"])
gaps = stopping["metres"] - straight.predict(stopping[["mph"]])
print(gaps.round(1).tolist())  # [5.1, -0.7, -4.4, -4.2, -1.0, 5.2]


# Practice and Review

print(line.predict(pd.DataFrame({"age": [6]})).round(2))  # [20.96]

for w, b in [(-1.6, 30.5), (-1.5, 30), (-1.7, 31)]:
    score = ((six["price"] - (w * six["age"] + b)) ** 2).mean()
    print(w, b, round(score, 3))
