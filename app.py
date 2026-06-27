"""
Spam Email Classifier Web App
Flask backend for the spam classifier demo website
"""

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import re
import nltk
import os
import logging
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from scipy.sparse import hstack

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes
logging.basicConfig(level=logging.INFO)

# Get the directory where app.py is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'best_hybrid_model.pkl')

def ensure_nltk_data():
    """Download required NLTK data only when it is missing."""
    resources = {
        'tokenizers/punkt': 'punkt',
        'corpora/stopwords': 'stopwords',
        'tokenizers/punkt_tab': 'punkt_tab',
    }
    for resource_path, package_name in resources.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)


ensure_nltk_data()

# Load the trained model
model_info = joblib.load(MODEL_PATH)

# Initialize preprocessing tools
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
        
        # Handle case where processed text is empty
        if not processed.strip():
            # Return neutral prediction for empty text
            return {
                'prediction': 'HAM',
                'confidence': 50.0,
                'spam_probability': 50.0,
                'ham_probability': 50.0
            }
        
        bow = model_info['bow_vectorizer'].transform([processed])
        tfidf = model_info['tfidf_vectorizer'].transform([processed])

        features = hstack([bow, tfidf])

        prediction = model_info['model'].predict(features)[0]
        probability = model_info['model'].predict_proba(features)[0]
        
        return {
            'prediction': 'SPAM' if prediction == 1 else 'HAM',
            'confidence': float(max(probability) * 100),
            'spam_probability': float(probability[1] * 100),
            'ham_probability': float(probability[0] * 100)
        }
    except Exception as e:
        app.logger.exception("Error in predict_spam")
        raise

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint to verify model is loaded"""
    try:
        return jsonify({
            'status': 'ok',
            'model_loaded': model_info is not None,
            'model_name': model_info.get('model_name', 'unknown')
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        email_text = data.get('email', '')
        
        if not email_text.strip():
            return jsonify({'error': 'Please enter an email text'})
        
        result = predict_spam(email_text)
        return jsonify(result)
    except Exception as e:
        app.logger.exception("Error during prediction")
        return jsonify({'error': f'Error analyzing email: {str(e)}'}), 500

@app.route('/test', methods=['GET'])
def test():
    """Test endpoint"""
    return jsonify({
        'status': 'ok',
        'message': 'Flask app is working'
    })

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5500))
    debug = os.environ.get('FLASK_DEBUG', '').lower() in {'1', 'true', 'yes'}
    app.run(debug=debug, port=port, host='0.0.0.0')

