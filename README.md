# Hybrid Spam Email Classifier

A Flask web application for classifying email text as spam or legitimate mail using a trained hybrid machine learning model. The project combines Bag of Words and TF-IDF features, then serves predictions from a saved soft-voting ensemble model.

## Features

- Local web interface for pasting email content and viewing results
- Static GitHub Pages demo in `docs/index.html`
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
├── Procfile                       # Process command for Python hosts
├── render.yaml                    # Render deployment config
├── docs/
│   └── index.html                 # Static GitHub Pages demo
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
- NLTK data packages available locally or downloadable at runtime by `app.py` and the test scripts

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

## Host on GitHub Pages

GitHub Pages can host only static files, so it cannot run `app.py` or load the Python model. This repository includes a browser-only demo at `docs/index.html` for GitHub Pages.

To publish it:

1. Push this project to a GitHub repository.
2. Open the repository on GitHub.
3. Go to **Settings** > **Pages**.
4. Set **Source** to **Deploy from a branch**.
5. Select your branch, usually `main`, and choose the `/docs` folder.
6. Save. GitHub will provide a public Pages URL after deployment.

The GitHub Pages version uses lightweight JavaScript scoring for demonstration. For real model-backed predictions, deploy the Flask app with the instructions below.

## Deploy the Full Flask App

This project includes `Procfile` and `render.yaml` for Python web hosting. On Render, create a new Web Service from your GitHub repo. Render can detect `render.yaml`, install `requirements.txt`, and start the app with `gunicorn app:app`.

Make sure `best_hybrid_model.pkl` is committed or otherwise available to the deployment environment.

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

Note: the training script now resolves the dataset, image output, and model output paths from the project directory.

## Testing

Run the available smoke tests from the project root:

```bash
python3 test_fix.py
python3 test_app.py
```

The test scripts resolve paths relative to the project directory. Install dependencies before running them.

## Implementation Notes

- Text preprocessing lowercases input, removes non-letter characters, removes English stopwords, and applies Porter stemming.
- Feature extraction uses 5,000 Bag of Words features plus 5,000 TF-IDF features.
- Empty or fully filtered input returns a neutral `HAM` prediction with 50/50 probabilities.
- The Flask server binds to `127.0.0.1` on port `5500` in debug mode.

## License

This project is for educational and research use.
