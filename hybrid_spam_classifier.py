"""
Hybrid Spam Email Classifier
=============================
This script implements a hybrid model combining multiple feature extraction methods
and classifiers for improved spam detection performance.

Author: Spam Classifier Project
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.naive_bayes import MultinomialNB, BernoulliNB, GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack
import warnings
warnings.filterwarnings('ignore')

# Download NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)

print("=" * 60)
print("HYBRID SPAM EMAIL CLASSIFIER")
print("=" * 60)

# ============================================================================
# STEP 1: DATA LOADING
# ============================================================================
print("\n[1] Loading Data...")

# Load data
data_path = '/Users/lychungheang/Downloads/Project1/spam.csv.xls'
df = pd.read_csv(data_path, encoding='latin-1')

# Keep only relevant columns
df = df[['v1', 'v2']]
df.columns = ['Category', 'Text']

print(f"Dataset loaded: {len(df)} emails")
print(f"Columns: {list(df.columns)}")

# ============================================================================
# STEP 2: DATA PREPROCESSING
# ============================================================================
print("\n[2] Preprocessing Data...")

# Initialize stemmer and stopwords
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    """Clean and preprocess email text"""
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove stopwords and apply stemming
    tokens = [stemmer.stem(word) for word in tokens if word not in stop_words and len(word) > 2]
    
    # Join tokens back to string
    return ' '.join(tokens)

# Apply preprocessing
df['Processed_Text'] = df['Text'].apply(preprocess_text)

# Remove empty processed texts
df = df[df['Processed_Text'].str.len() > 0]

# Convert labels to binary
df['Label'] = df['Category'].map({'ham': 0, 'spam': 1})

print(f"After preprocessing: {len(df)} emails")
print(f"Spam: {df['Label'].sum()} | Ham: {len(df) - df['Label'].sum()}")

# ============================================================================
# STEP 3: FEATURE EXTRACTION
# ============================================================================
print("\n[3] Extracting Features...")

# Bag of Words
bow_vectorizer = CountVectorizer(max_features=5000, ngram_range=(1, 2))
bow_features = bow_vectorizer.fit_transform(df['Processed_Text'])

# TF-IDF
tfidf_vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
tfidf_features = tfidf_vectorizer.fit_transform(df['Processed_Text'])

# Combine BOW and TF-IDF features
hybrid_features = hstack([bow_features, tfidf_features])

print(f"Bag of Words features shape: {bow_features.shape}")
print(f"TF-IDF features shape: {tfidf_features.shape}")
print(f"Hybrid features shape: {hybrid_features.shape}")

# ============================================================================
# STEP 4: TRAIN-TEST SPLIT
# ============================================================================
print("\n[4] Splitting Data...")

X_train, X_test, y_train, y_test = train_test_split(
    hybrid_features, df['Label'], test_size=0.25, random_state=42, stratify=df['Label']
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")
print(f"Training set spam ratio: {y_train.mean():.2%}")
print(f"Test set spam ratio: {y_test.mean():.2%}")

# ============================================================================
# STEP 5: DEFINE BASE CLASSIFIERS
# ============================================================================
print("\n[5] Defining Classifiers...")

classifiers = {
    'Multinomial NB': MultinomialNB(alpha=0.1),
    'Bernoulli NB': BernoulliNB(alpha=0.1),
    'Logistic Regression': LogisticRegression(max_iter=1000, C=1.0, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'SVM': SVC(kernel='linear', C=1.0, random_state=42, probability=True),
    'MLP Classifier': MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'AdaBoost': AdaBoostClassifier(n_estimators=100, random_state=42)
}

print(f"{len(classifiers)} classifiers loaded for evaluation")

# ============================================================================
# STEP 6: TRAIN AND EVALUATE INDIVIDUAL CLASSIFIERS
# ============================================================================
print("\n[6] Training and Evaluating Individual Classifiers...")

results = {}

for name, clf in classifiers.items():
    print(f"\n  Training {name}...")
    
    # Train
    clf.fit(X_train, y_train)
    
    # Predict
    y_pred = clf.predict(X_test)
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    results[name] = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1 Score': f1,
        'Model': clf
    }
    
    print(f"  {name}: Accuracy={accuracy:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}")

# ============================================================================
# STEP 7: CREATE HYBRID ENSEMBLE MODELS
# ============================================================================
print("\n[7] Building Hybrid Ensemble Models...")

# Hybrid 1: Voting Classifier (Soft Voting)
print("\n  Building Soft Voting Ensemble...")
voting_clf_soft = VotingClassifier(
    estimators=[
        ('mnb', MultinomialNB(alpha=0.1)),
        ('lr', LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
        ('rf', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
        ('svm', SVC(kernel='linear', C=1.0, random_state=42, probability=True))
    ],
    voting='soft'
)
voting_clf_soft.fit(X_train, y_train)
y_pred_vsoft = voting_clf_soft.predict(X_test)

results['Voting Ensemble (Soft)'] = {
    'Accuracy': accuracy_score(y_test, y_pred_vsoft),
    'Precision': precision_score(y_test, y_pred_vsoft),
    'Recall': recall_score(y_test, y_pred_vsoft),
    'F1 Score': f1_score(y_test, y_pred_vsoft),
    'Model': voting_clf_soft
}
print(f"  Voting Ensemble (Soft): Accuracy={results['Voting Ensemble (Soft)']['Accuracy']:.4f}")

# Hybrid 2: Voting Classifier (Hard Voting)
print("\n  Building Hard Voting Ensemble...")
voting_clf_hard = VotingClassifier(
    estimators=[
        ('mnb', MultinomialNB(alpha=0.1)),
        ('lr', LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
        ('rf', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
    ],
    voting='hard'
)
voting_clf_hard.fit(X_train, y_train)
y_pred_vhard = voting_clf_hard.predict(X_test)

results['Voting Ensemble (Hard)'] = {
    'Accuracy': accuracy_score(y_test, y_pred_vhard),
    'Precision': precision_score(y_test, y_pred_vhard),
    'Recall': recall_score(y_test, y_pred_vhard),
    'F1 Score': f1_score(y_test, y_pred_vhard),
    'Model': voting_clf_hard
}
print(f"  Voting Ensemble (Hard): Accuracy={results['Voting Ensemble (Hard)']['Accuracy']:.4f}")

# Hybrid 3: Stacking Classifier
print("\n  Building Stacking Ensemble...")
from sklearn.ensemble import StackingClassifier

stacking_clf = StackingClassifier(
    estimators=[
        ('mnb', MultinomialNB(alpha=0.1)),
        ('lr', LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
        ('rf', RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1))
    ],
    final_estimator=LogisticRegression(max_iter=1000),
    cv=5
)
stacking_clf.fit(X_train, y_train)
y_pred_stack = stacking_clf.predict(X_test)

results['Stacking Ensemble'] = {
    'Accuracy': accuracy_score(y_test, y_pred_stack),
    'Precision': precision_score(y_test, y_pred_stack),
    'Recall': recall_score(y_test, y_pred_stack),
    'F1 Score': f1_score(y_test, y_pred_stack),
    'Model': stacking_clf
}
print(f"  Stacking Ensemble: Accuracy={results['Stacking Ensemble']['Accuracy']:.4f}")

# ============================================================================
# STEP 8: RESULTS COMPARISON
# ============================================================================
print("\n[8] Results Comparison...")

# Create results DataFrame
results_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Accuracy': [r['Accuracy'] for r in results.values()],
    'Precision': [r['Precision'] for r in results.values()],
    'Recall': [r['Recall'] for r in results.values()],
    'F1 Score': [r['F1 Score'] for r in results.values()]
})

results_df = results_df.sort_values('Accuracy', ascending=False).reset_index(drop=True)
print("\n" + "=" * 80)
print("MODEL PERFORMANCE COMPARISON (Sorted by Accuracy)")
print("=" * 80)
print(results_df.to_string(index=False))

# Find best model
best_model_name = results_df.iloc[0]['Model']
best_accuracy = results_df.iloc[0]['Accuracy']
print(f"\n🏆 Best Model: {best_model_name} with Accuracy: {best_accuracy:.4f}")

# ============================================================================
# STEP 9: VISUALIZATIONS
# ============================================================================
print("\n[9] Generating Visualizations...")

# Set style
plt.style.use('default')
sns.set_style("whitegrid")

fig, axes = plt.subplots(2, 2, figsize=(16, 14))

# Plot 1: Accuracy Comparison
ax1 = axes[0, 0]
colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(results_df)))
bars = ax1.barh(results_df['Model'], results_df['Accuracy'], color=colors)
ax1.set_xlabel('Accuracy', fontsize=12)
ax1.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
ax1.set_xlim(0.9, 1.0)
for bar, acc in zip(bars, results_df['Accuracy']):
    ax1.text(acc + 0.002, bar.get_y() + bar.get_height()/2, f'{acc:.4f}', 
             va='center', fontsize=10)

# Plot 2: Metrics Comparison (Grouped Bar)
ax2 = axes[0, 1]
x = np.arange(len(results_df))
width = 0.2
metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
colors_metrics = ['#2ecc71', '#3498db', '#e74c3c', '#9b59b6']

for i, (metric, color) in enumerate(zip(metrics, colors_metrics)):
    ax2.bar(x + i*width, results_df[metric], width, label=metric, color=color, alpha=0.8)

ax2.set_xlabel('Model', fontsize=12)
ax2.set_ylabel('Score', fontsize=12)
ax2.set_title('All Metrics Comparison', fontsize=14, fontweight='bold')
ax2.set_xticks(x + width * 1.5)
ax2.set_xticklabels(results_df['Model'], rotation=45, ha='right', fontsize=9)
ax2.legend(loc='lower right', fontsize=9)
ax2.set_ylim(0.85, 1.02)

# Plot 3: Confusion Matrix for Best Model
ax3 = axes[1, 0]
best_model = results[best_model_name]['Model']
y_pred_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax3, 
            xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
ax3.set_xlabel('Predicted', fontsize=12)
ax3.set_ylabel('Actual', fontsize=12)
ax3.set_title(f'Confusion Matrix - Best Model\n({best_model_name})', fontsize=14, fontweight='bold')

# Plot 4: Metrics Radar Chart for Top 3 Models
ax4 = axes[1, 1]
top_3 = results_df.head(3)
angles = np.linspace(0, 2*np.pi, 5, endpoint=True)
metrics_labels = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'Accuracy']
colors_radar = ['#e74c3c', '#3498db', '#2ecc71']

for idx, (_, row) in enumerate(top_3.iterrows()):
    values = [row['Accuracy'], row['Precision'], row['Recall'], row['F1 Score'], row['Accuracy']]
    ax4.plot(angles, values, 'o-', linewidth=2, label=row['Model'], color=colors_radar[idx])
    ax4.fill(angles, values, alpha=0.1, color=colors_radar[idx])

ax4.set_xticks(angles[:-1])
ax4.set_xticklabels(metrics_labels[:-1], fontsize=11)
ax4.set_ylim(0.85, 1.0)
ax4.set_title('Top 3 Models - Metrics Radar', fontsize=14, fontweight='bold')
ax4.legend(loc='lower right', fontsize=9)

plt.tight_layout()
plt.savefig('/Users/lychungheang/Downloads/Project1/hybrid_model_results.png', dpi=150, bbox_inches='tight')
plt.close()

print("  Visualizations saved to: hybrid_model_results.png")

# ============================================================================
# STEP 10: SAVE BEST MODEL
# ============================================================================
print("\n[10] Saving Best Model...")

import joblib

# Save the best model and vectorizers
model_info = {
    'model': best_model,
    'bow_vectorizer': bow_vectorizer,
    'tfidf_vectorizer': tfidf_vectorizer,
    'stemmer': stemmer,
    'stop_words': stop_words,
    'model_name': best_model_name,
    'accuracy': best_accuracy
}

joblib.dump(model_info, '/Users/lychungheang/Downloads/Project1/best_hybrid_model.pkl')
print(f"  Best model saved: {best_model_name}")

# ============================================================================
# STEP 11: DEMONSTRATION
# ============================================================================
print("\n[11] Model Demonstration...")

def predict_spam(email_text, model_info):
    """Predict if an email is spam or ham"""
    # Preprocess
    processed = preprocess_text(email_text)
    
    # Extract features
    bow = model_info['bow_vectorizer'].transform([processed])
    tfidf = model_info['tfidf_vectorizer'].transform([processed])
    features = hstack([bow, tfidf])
    
    # Predict
    prediction = model_info['model'].predict(features)[0]
    probability = model_info['model'].predict_proba(features)[0]
    
    return {
        'prediction': 'SPAM' if prediction == 1 else 'HAM',
        'confidence': max(probability) * 100,
        'spam_probability': probability[1] * 100,
        'ham_probability': probability[0] * 100
    }

# Test with sample emails
test_emails = [
    "Congratulations! You've won a free iPhone! Click here to claim your prize now!",
    "Hey, are we still meeting for lunch tomorrow?",
    "URGENT: Your account has been compromised. Please verify your password immediately.",
    "Thanks for your order. Your package will be delivered in 2-3 business days."
]

print("\n  Testing with sample emails:")
print("-" * 60)
for email in test_emails:
    result = predict_spam(email, model_info)
    print(f"\nEmail: {email[:50]}...")
    print(f"  Prediction: {result['prediction']} (Confidence: {result['confidence']:.1f}%)")
    print(f"  Spam Probability: {result['spam_probability']:.1f}%")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "=" * 60)
print("HYBRID MODEL TRAINING COMPLETE!")
print("=" * 60)
print(f"\nBest Performing Model: {best_model_name}")
print(f"Best Accuracy: {best_accuracy:.4f}")
print(f"\nKey Achievements:")
print(f"  - Combined Bag of Words and TF-IDF features")
print(f"  - Evaluated {len(classifiers)} base classifiers")
print(f"  - Built 3 hybrid ensemble models")
print(f"  - Total models evaluated: {len(results)}")
print(f"\nFiles Generated:")
print(f"  - hybrid_spam_classifier.py (this script)")
print(f"  - hybrid_model_results.png (visualizations)")
print(f"  - best_hybrid_model.pkl (saved model)")
print("=" * 60)

