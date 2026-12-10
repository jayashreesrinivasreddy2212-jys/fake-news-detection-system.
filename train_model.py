import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# Load the datasets
fake = pd.read_csv('dataset/Fake.csv')
real = pd.read_csv('dataset/True.csv')

# Add labels
fake['label'] = 0
real['label'] = 1

# Combine both datasets
data = pd.concat([fake, real], ignore_index=True)

# Prepare news text
data['text'] = data['title'].fillna('') + ' ' + data['text'].fillna('')
data = data.dropna(subset=['label'])

X = data['text']
y = data['label']

# Split data for training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create the machine learning pipeline
model = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', max_df=0.7)),
    ('classifier', LogisticRegression(max_iter=1000))
])

# Train the model
print('Training the model...')
model.fit(X_train, y_train)

# Test the model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print('Model Accuracy:', round(accuracy * 100, 2), '%')
print(classification_report(y_test, predictions, target_names=['Fake', 'Real']))

# Save the trained model
os.makedirs('model', exist_ok=True)
joblib.dump(model, 'model/fake_news_model.joblib')

print('Model saved successfully!')