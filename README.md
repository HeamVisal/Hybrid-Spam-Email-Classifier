# Hybrid Spam Email Classifier

A Flask web application for classifying email text as spam or legitimate mail using a trained hybrid machine learning model. The project combines Bag of Words and TF-IDF features, then serves predictions from a saved soft-voting ensemble model.

## Features

- Local web interface for pasting email content and viewing results
- `/predict` JSON API endpoint for programmatic spam checks
- Confidence, spam probability, and ham probability returned for each prediction
- Sample spam and ham messages built into the UI
- Training script that compares multiple classifiers and saves the best model
- Model performance visualization in `hybrid_model_results.png`

## Model Performance

The saved model is documented as a soft voting ensemble with the following scores:

| Metric | Score |
| --- | ---: |
| Accuracy | 98.56% |
| Precision | 98.83% |
| Recall | 90.37% |
| F1 Score | 94.41% |

## Project Structure

```text
Project1/
├── app.py                         # Flask app and prediction API
├── hybrid_spam_classifier.py      # Training and model comparison script
├── best_hybrid_model.pkl          # Saved model and vectorizers used by app.py
├── spam.csv.xls                   # Email dataset
├── hybrid_model_results.png       # Model evaluation charts
├── requirements.txt               # Python dependencies
├── templates/
│   ├── index.html                 # Main web interface
│   └── about.html                 # Standalone project information page
├── test_app.py                    # Flask import and endpoint smoke test
├── test_fix.py                    # Local prediction smoke test
├── test_diagnostic.py             # Detailed model diagnostic script
└── test_prediction.py             # Model loading check
```

## Requirements

- Python 3.10 or newer recommended
- A local copy of `best_hybrid_model.pkl`
- NLTK data packages downloaded at runtime by `app.py` and the test scripts

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

## Run the Web App

From the project root:

```bash
python3 app.py
```

Open the app at:

```text
http://127.0.0.1:5500
```

The app loads `best_hybrid_model.pkl` from the same directory as `app.py`, so keep the model file in the project root.

## API Usage

Health check:

```bash
curl http://127.0.0.1:5500/health
```

Classify an email:

```bash
curl -X POST http://127.0.0.1:5500/predict \
  -H "Content-Type: application/json" \
  -d '{"email":"Congratulations! You won a free prize. Click now!"}'
```

Example response:

```json
{
  "prediction": "SPAM",
  "confidence": 99.1,
  "spam_probability": 99.1,
  "ham_probability": 0.9
}
```

## Training Workflow

`hybrid_spam_classifier.py` loads the email dataset, preprocesses text with NLTK, builds Bag of Words and TF-IDF features, evaluates several classifiers, trains ensemble models, writes `hybrid_model_results.png`, and saves the best model as `best_hybrid_model.pkl`.

Models evaluated include:

- Multinomial Naive Bayes
- Bernoulli Naive Bayes
- Logistic Regression
- Random Forest
- Support Vector Machine
- MLP Classifier
- Gradient Boosting
- AdaBoost
- Soft Voting Ensemble
- Hard Voting Ensemble
- Stacking Ensemble

Note: the current training script still contains absolute paths from the original development machine. Before retraining on another machine, update the dataset, image output, and model output paths to use this project directory.

## Testing

Run the available smoke tests from the project root:

```bash
python3 test_fix.py
python3 test_app.py
```

Some older diagnostic scripts also contain absolute paths from the original development machine. If they fail to find the model, update their `BASE_DIR` values or use `test_fix.py`, which already resolves paths relative to the script location.

## Implementation Notes

- Text preprocessing lowercases input, removes non-letter characters, removes English stopwords, and applies Porter stemming.
- Feature extraction uses 5,000 Bag of Words features plus 5,000 TF-IDF features.
- Empty or fully filtered input returns a neutral `HAM` prediction with 50/50 probabilities.
- The Flask server binds to `127.0.0.1` on port `5500` in debug mode.

## License

This project is for educational and research use.
