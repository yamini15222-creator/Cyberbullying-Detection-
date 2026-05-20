# Classification Module

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Sample training data
X_train = [[1,2,3], [2,3,4], [3,4,5], [4,5,6]]
y_train = [0, 1, 0, 1]

# Sample test data
X_test = [[2,3,4]]

# -------------------------------
# Naive Bayes
# -------------------------------
nb = MultinomialNB()
nb.fit(X_train, y_train)
nb_pred = nb.predict(X_test)

print("Naive Bayes Prediction:", nb_pred)

# -------------------------------
# Logistic Regression
# -------------------------------
lr = LogisticRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

print("Logistic Regression Prediction:", lr_pred)

# -------------------------------
# Random Forest
# -------------------------------
rf = RandomForestClassifier()
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

print("Random Forest Prediction:", rf_pred)