#!/usr/bin/env python3
"""Test the Flask app"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from app import app, predict_spam
    print("✓ Flask app imported successfully")
    
    # Test the predict function
    result = predict_spam("Buy cheap viagra now")
    print(f"✓ Prediction works: {result}")
    
    # Test the health endpoint
    with app.test_client() as client:
        response = client.get('/health')
        print(f"✓ Health check: {response.get_json()}")
        
        # Test predict endpoint
        response = client.post('/predict', json={'email': 'test email'})
        print(f"✓ Predict endpoint: {response.get_json()}")
        
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
