import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import os

# Data load karo
df = pd.read_csv('data/raw/train.csv')

# Features (X) and Target (y)
X = df['text'].fillna('')  # Text column
y = df['label']

# TF-IDF Vectorizer
vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
X_vec = vectorizer.fit_transform(X)

# Model train
model = LogisticRegression()
model.fit(X_vec, y)

# Artifacts folder banayein
os.makedirs('artifacts', exist_ok=True)

# Save model and vectorizer
joblib.dump(model, 'artifacts/model.joblib')
joblib.dump(vectorizer, 'artifacts/vectorizer.joblib')

print("✅ Model trained and saved successfully!")
print(f"Accuracy: {model.score(X_vec, y):.4f}")