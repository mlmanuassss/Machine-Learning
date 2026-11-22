"""Chapter 5: Linear Regression -- code from the book, run top to bottom."""


import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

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
missing = rng.choice(n, size=24, replace=False)
cars.loc[missing, "km"] = np.nan

from sklearn.model_selection import train_test_split

X = cars[["age", "km", "fuel", "gearbox"]]
y = cars["price"]
X_rest, X_test, y_rest, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(
    X_rest, y_rest, test_size=0.25, random_state=42)

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression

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


# Finding the Best Line Through the Data

import pandas as pd

six = pd.DataFrame({"age": [2, 4, 5, 7, 9, 12],
                    "price": [27, 24, 23, 19, 17, 11]})

# The Equation Behind the Line

# Measuring Error

guess = -1.5 * six["age"] + 30
errors = six["price"] - guess
print(errors.tolist())
print((errors ** 2).mean())

# Training a Linear Regression Model

from sklearn.linear_model import LinearRegression

line = LinearRegression()
line.fit(six[["age"]], six["price"])
print(line.coef_.round(2), round(line.intercept_, 2))

errors = six["price"] - line.predict(six[["age"]])
print(round((errors ** 2).mean(), 3))

from sklearn.metrics import (mean_absolute_error,
                             root_mean_squared_error, r2_score)

predicted = model.predict(X_val)
print(round(mean_absolute_error(y_val, predicted)))
print(round(root_mean_squared_error(y_val, predicted)))
print(round(r2_score(y_val, predicted), 3))

# Reading the Coefficients

names = model.named_steps["prepare"].get_feature_names_out()
weights = model.named_steps["regress"].coef_
print(pd.Series(weights, index=names).round(0))

# When a Straight Line Is Not Enough

stopping = pd.DataFrame({"mph": [20, 30, 40, 50, 60, 70],
                         "metres": [12, 23, 36, 53, 73, 96]})
straight = LinearRegression().fit(stopping[["mph"]], stopping["metres"])
print((stopping["metres"] - straight.predict(stopping[["mph"]])).round(1).tolist())

# Practice and Review

# What Comes Next
