"""Chapter 13: Evaluating Models the Right Way -- code from the book, run top to bottom."""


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
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression

car_X = cars[["age", "km", "fuel", "gearbox"]]
car_rest, car_test, price_rest, price_test = train_test_split(
    car_X, cars["price"], test_size=0.2, random_state=42)
car_train, car_val, price_train, price_val = train_test_split(
    car_rest, price_rest, test_size=0.25, random_state=42)

car_prepare = ColumnTransformer([
    ("numbers", Pipeline([("fill", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), ["age", "km"]),
    ("categories", OneHotEncoder(handle_unknown="ignore"), ["fuel", "gearbox"]),
])
line = Pipeline([("prepare", car_prepare), ("regress", LinearRegression())])
line.fit(car_train, price_train)


# Why Accuracy Can Mislead You

# The Confusion Matrix

from sklearn.metrics import confusion_matrix

predicted = classifier.predict(X_val)
print(confusion_matrix(y_val, predicted))

# Precision, Recall and the F1 Score

from sklearn.metrics import precision_score, recall_score, f1_score

chance = classifier.predict_proba(X_val)[:, 1]
for threshold in [0.5, 0.3]:
    flagged = (chance >= threshold).astype(int)
    print(threshold, round(precision_score(y_val, flagged), 3),
          round(recall_score(y_val, flagged), 3),
          round(f1_score(y_val, flagged), 3))

from sklearn.metrics import classification_report

print(classification_report(y_val, predicted,
                            target_names=["stayed", "cancelled"]))

# The ROC Curve and AUC

from sklearn.metrics import roc_curve, roc_auc_score

false_rate, true_rate, thresholds = roc_curve(y_val, chance)
print(round(roc_auc_score(y_val, chance), 3))

# Cross Validation

scores = []
for seed in range(10):
    a_train, a_val, b_train, b_val = train_test_split(
        X_rest, y_rest, test_size=0.25, random_state=seed, stratify=y_rest)
    scores.append(round(classifier.fit(a_train, b_train).score(a_val, b_val), 3))
print(scores)

from sklearn.model_selection import StratifiedKFold, cross_val_score

folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
fold_scores = cross_val_score(classifier, X_rest, y_rest, cv=folds)
print(fold_scores.round(3), round(fold_scores.mean(), 3))

# Metrics for Predicting Numbers

from sklearn.model_selection import KFold, cross_validate

car_folds = KFold(n_splits=5, shuffle=True, random_state=0)
measures = ["neg_mean_absolute_error", "neg_root_mean_squared_error",
            "r2", "neg_mean_absolute_percentage_error"]
result = cross_validate(line, car_rest, price_rest, cv=car_folds,
                        scoring=measures)
for name in measures:
    print(name, abs(result["test_" + name].mean()).round(3))

# Practice and Review

# What Comes Next
