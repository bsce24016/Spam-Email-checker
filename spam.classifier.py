import pandas as pd
import numpy as np
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# Load dataset
df = pd.read_csv("spam.csv", encoding='latin-1')

df = df[['v1', 'v2']]

df.columns = ['label', 'text']

print("\nFirst 5 Rows:")
print(df.head())
df['label'] = df['label'].map({
    'ham': 0,
    'spam': 1
})

# Text cleaning function
def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    text = text.strip()

    return text

# Apply cleaning
df['text'] = df['text'].apply(clean_text)

# Features and labels
X = df['text']
y = df['label']

# Convert text into vectors
vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
model = MultinomialNB()

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:")
print(accuracy)

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Test custom email
sample = ["Congratulations! You won a free iPhone"]

# Convert sample
sample_vector = vectorizer.transform(sample)

# Predict
prediction = model.predict(sample_vector)

print("\nCustom Email Prediction:")

if prediction[0] == 1:
    print("Spam Email")
else:
    print("Not Spam")