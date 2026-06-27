import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'best_hybrid_model.pkl')

try:
    model_info = joblib.load(MODEL_PATH)
    print("Model loaded successfully!")
    print("Keys:", list(model_info.keys()))
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
