import pandas as pd
import pickle
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.utils import resample

# Load dataset
data = pd.read_csv('dataset.csv')

# Clean text
def clean_text(text):
    text = re.sub(r'[^a-zA-Z]', ' ', str(text))
    text = text.lower()
    return text

data['text'] = data['text'].apply(clean_text)

# Separate classes
fake = data[data['label'] == 0]
real = data[data['label'] == 1]

# Balance dataset (upsample minority class)
if len(fake) > len(real):
    real_balanced = resample(real, replace=True, n_samples=len(fake), random_state=42)
    data_balanced = pd.concat([fake, real_balanced])
else:
    fake_balanced = resample(fake, replace=True, n_samples=len(real), random_state=42)
    data_balanced = pd.concat([fake_balanced, real])

# Shuffle again
data_balanced = data_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

# Features and labels
X = data_balanced['text']
y = data_balanced['label']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Vectorization
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Model
model = LogisticRegression(max_iter=200)
model.fit(X_train_vec, y_train)

# Evaluate
print("Test Accuracy:", model.score(X_test_vec, y_test))

# Save model and vectorizer
pickle.dump(model, open('fake_news_model.pkl', 'wb'))
pickle.dump(vectorizer, open('vectorizer.pkl', 'wb'))

print("✅ Model trained and saved successfully")
