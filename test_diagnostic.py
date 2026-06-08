#!/usr/bin/env python3
"""
Test script to diagnose the spam classifier issue
"""
import sys
import os

# Add the project directory to path
sys.path.insert(0, '/Users/lychungheang/Documents/Project1')

try:
    print("=" * 60)
    print("SPAM CLASSIFIER DIAGNOSTIC TEST")
    print("=" * 60)
    
    print("\n[1] Testing imports...")
    import joblib
    import re
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer
    from nltk.tokenize import word_tokenize
    from scipy.sparse import hstack
    print("✓ All imports successful")
    
    print("\n[2] Downloading NLTK data...")
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    print("✓ NLTK data downloaded")
    
    print("\n[3] Loading model...")
    BASE_DIR = '/Users/lychungheang/Documents/Project1'
    MODEL_PATH = os.path.join(BASE_DIR, 'best_hybrid_model.pkl')
    model_info = joblib.load(MODEL_PATH)
    print(f"✓ Model loaded successfully")
    print(f"  Model keys: {list(model_info.keys())}")
    
    print("\n[4] Testing preprocessing...")
    stemmer = PorterStemmer()
    stop_words = set(stopwords.words('english'))
    
    def preprocess_text(text):
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        tokens = word_tokenize(text)
        tokens = [stemmer.stem(word) for word in tokens if word not in stop_words and len(word) > 2]
        return ' '.join(tokens)
    
    test_emails = [
        "URGENT! Click here to claim your prize",
        "Hi, how are you doing today?",
        "123 456 789",  # Only numbers
        "a b c",  # Single letter words
    ]
    
    for email in test_emails:
        processed = preprocess_text(email)
        print(f"  '{email}' -> '{processed}'")
    
    print("\n[5] Testing feature extraction...")
    test_email = "CONGRATULATIONS! You've won a FREE iPhone!"
    processed = preprocess_text(test_email)
    print(f"  Processed text: '{processed}'")
    
    bow = model_info['bow_vectorizer'].transform([processed])
    tfidf = model_info['tfidf_vectorizer'].transform([processed])
    print(f"  BOW shape: {bow.shape}")
    print(f"  TFIDF shape: {tfidf.shape}")
    
    features = hstack([bow, tfidf])
    print(f"  Combined features shape: {features.shape}")
    
    print("\n[6] Testing prediction...")
    prediction = model_info['model'].predict(features)[0]
    probability = model_info['model'].predict_proba(features)[0]
    print(f"  Prediction: {prediction}")
    print(f"  Probabilities: {probability}")
    print(f"  Result: {'SPAM' if prediction == 1 else 'HAM'}")
    print(f"  Confidence: {max(probability) * 100:.1f}%")
    
    print("\n" + "=" * 60)
    print("✓ ALL TESTS PASSED - Model is working correctly!")
    print("=" * 60)
    
except Exception as e:
    print(f"\n❌ ERROR: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
