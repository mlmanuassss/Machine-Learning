"""Chapter 9: Naive Bayes -- code from the book, run top to bottom."""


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


# Learning from Probability

# Why It Is Called Naive

# A Worked Example by Hand

# Training a Naive Bayes Model

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.naive_bayes import GaussianNB

prepare = ColumnTransformer([
    ("numbers", "passthrough", ["months", "visits", "distance"]),
    ("categories", OneHotEncoder(drop="if_binary"), ["contract"]),
])
bayes = Pipeline([("prepare", prepare), ("classify", GaussianNB())])
bayes.fit(X_train, y_train)
print(round(bayes.score(X_val, y_val), 3))

pair = pd.DataFrame({"months": [24, 2], "visits": [10, 1],
                     "distance": [2.0, 12.0],
                     "contract": ["yearly", "monthly"]})
print(bayes.predict_proba(pair)[:, 1].round(2))

# Classifying Text Messages

spam = [
    "Congratulations you have won a free prize, claim it now",
    "Win cash now, reply with your bank details to claim",
    "Free entry to win a holiday, text WIN to enter",
    "You have been selected for a cash reward, call now",
    "Claim your free gift card today, offer ends soon",
    "Urgent, your account will close, click this link now",
]

spam += [
    "Exclusive offer just for you, win a new phone free",
    "Final notice, claim your prize money before midnight",
    "Get cheap loans now, no checks, reply YES",
    "Your number won our weekly draw, call to claim cash",
    "Limited offer, buy one get one free, click now",
    "You are a winner, collect your reward today",
]

normal = [
    "Are we still meeting for lunch tomorrow",
    "Can you send me the notes from the class",
    "I will be home late tonight, start dinner without me",
    "Happy birthday, hope you have a lovely day",
    "The meeting has moved to three in the afternoon",
    "Did you remember to buy milk on the way home",
    "Thanks for your help today, it really made a difference",
    "Call me when you get this, it is about the trip",
    "See you at the gym at seven",
    "Your parcel was left with the neighbour",
    "Mum says dinner is ready, come down",
    "Can we move our call to tomorrow morning",
    "I am free on Saturday if you want to meet",
    "Good luck with the exam today, you will do great",
]
texts = spam + normal
labels = [1] * len(spam) + [0] * len(normal)

from sklearn.feature_extraction.text import CountVectorizer

counter = CountVectorizer()
counts = counter.fit_transform(texts[:3])
print(counter.get_feature_names_out())
print(counts.toarray())

from sklearn.naive_bayes import MultinomialNB

spam_filter = Pipeline([("count", CountVectorizer()),
                        ("classify", MultinomialNB())])
spam_filter.fit(texts, labels)

new = ["Claim your free cash prize now",
       "Are you free for lunch tomorrow",
       "Call me about the trip, it is urgent"]
print(spam_filter.predict(new))
print(spam_filter.predict_proba(new)[:, 1].round(2))

# Practice and Review

# What Comes Next
