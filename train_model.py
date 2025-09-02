import pandas as pd
import re
import os
import pickle
# Convert text to numerical form based on importance.
from sklearn.feature_extraction.text import TfidfVectorizer 
# to measure how close two text vectors are.
from sklearn.metrics.pairwise import cosine_similarity

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\W', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

# Load dataset
df = pd.read_csv('train_data_chatbot.csv')

# Use only Question and Answer columns
df = df[['short_question', 'short_answer']].dropna()
df['cleaned_question'] = df['short_question'].apply(clean_text)

# Vectorize
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['cleaned_question'])

# Save model
os.makedirs('model', exist_ok=True)
with open('model/medicbot_model.pkl', 'wb') as f:
    pickle.dump((X, df['short_answer'].tolist(), vectorizer, df['cleaned_question'].tolist()), f)

print("Model trained and saved.")
