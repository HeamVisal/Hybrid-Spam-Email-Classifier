#!/usr/bin/env python3
import joblib
import os
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from scipy.sparse import hstack

# Download NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'best_hybrid_model.pkl')

model_info = joblib.load(MODEL_PATH)

stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    """Clean and preprocess email text"""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)
    tokens = [stemmer.stem(word) for word in tokens if word not in stop_words and len(word) > 2]
    return ' '.join(tokens)

def predict_spam(email_text):
    """Predict if an email is spam or ham"""
    try:
        processed = preprocess_text(email_text)
        print(f"Processed text: {processed}")
        
        # Handle case where processed text is empty
        if not processed.strip():
            return {
                'prediction': 'HAM',
                'confidence': 50.0,
                'spam_probability': 50.0,
                'ham_probability': 50.0
            }
        
        bow = model_info['bow_vectorizer'].transform([processed])
        tfidf = model_info['tfidf_vectorizer'].transform([processed])
        
        print(f"BOW shape: {bow.shape}, TFIDF shape: {tfidf.shape}")
        
        features = hstack([bow, tfidf])
        
        print(f"Combined features shape: {features.shape}")
        
        prediction = model_info['model'].predict(features)[0]
        probability = model_info['model'].predict_proba(features)[0]
        
        return {
            'prediction': 'SPAM' if prediction == 1 else 'HAM',
            'confidence': float(max(probability) * 100),
            'spam_probability': float(probability[1] * 100),
            'ham_probability': float(probability[0] * 100)
        }
    except Exception as e:
        print(f"Error in predict_spam: {str(e)}")
        import traceback
        traceback.print_exc()
        raise

# Test
try:
    result = predict_spam("test email")
    print(f"Result: {result}")
except Exception as e:
    print(f"Failed: {e}")
