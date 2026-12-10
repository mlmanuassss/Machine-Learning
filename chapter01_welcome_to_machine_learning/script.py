"""Chapter 1: Welcome to Machine Learning -- the code from the book, run top to bottom."""


# What Machine Learning Really Means

bananas = [[2, 1], [6, 2], [3, 3], [5, 8], [8, 9], [7, 7]]
ripe = [0, 0, 0, 1, 1, 1]

from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier()
model.fit(bananas, ripe)

print(model.predict([[8, 8], [2, 3]]))  # [1 0]

from sklearn.tree import export_text

print(export_text(model, feature_names=["softness", "colour"]))


# From Writing Rules to Learning Them

def is_spam(message):
    for word in ["free", "winner", "prize"]:
        if word in message.lower():
            return True
    return False

print(is_spam("You are a WINNER, claim your prize now"))  # True
print(is_spam("Are you free for lunch tomorrow?"))  # True
print(is_spam("Congratulations, you have been selected for a reward"))  # False


# Practice and Review

bananas.append([9, 4])
ripe.append(0)
model = DecisionTreeClassifier()
model.fit(bananas, ripe)
print(export_text(model, feature_names=["softness", "colour"]))

print(is_spam("Is the freezer still broken?"))  # True
print(is_spam("You have won a cash reward, reply now"))  # False
