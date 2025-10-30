"""
Simple Sentiment Analysis
"""

import pandas as pd
import pickle
import os
import base64
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load reviews from CSV
def load_data():
    print("=" * 50)
    print("TASK 1: Loading Data")
    print("=" * 50)
    
    data_path = os.path.join(os.path.dirname(__file__), "../data/reviews.csv")
    df = pd.read_csv(data_path)
    
    print(f"✓ Loaded {len(df)} reviews")
    print(f"✓ Positive: {(df['sentiment']=='positive').sum()}")
    print(f"✓ Negative: {(df['sentiment']=='negative').sum()}")
    print("\nSample:")
    print(df.head(3))
    print("=" * 50)
    
    # Encode for XCom
    serialized = pickle.dumps(df)
    return base64.b64encode(serialized).decode("ascii")

# Clean Text
def clean_text(data_b64: str):
    print("=" * 50)
    print("TASK 2: Cleaning Text")
    print("=" * 50)
    
    # Decode data
    data_bytes = base64.b64decode(data_b64)
    df = pickle.loads(data_bytes)
    
    print(f"Cleaning {len(df)} reviews...")
    
    # Simple cleaning: lowercase and remove punctuation
    df['review_clean'] = df['review'].str.lower()
    df['review_clean'] = df['review_clean'].str.replace('[^\w\s]', '', regex=True)
    
    print("✓ Text cleaned")
    print("\nExample:")
    print(f"Before: {df.iloc[0]['review']}")
    print(f"After:  {df.iloc[0]['review_clean']}")
    print("=" * 50)
    
    # Encode for XCom
    serialized = pickle.dumps(df)
    return base64.b64encode(serialized).decode("ascii")

# Train sentiment classifier
def train_model(data_b64: str, model_name: str):
    print("=" * 50)
    print("TASK 3: Training Model")
    print("=" * 50)
    
    # Decode data
    data_bytes = base64.b64decode(data_b64)
    df = pickle.loads(data_bytes)
    
    # Prepare data
    X = df['review_clean']
    y = df['sentiment']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"Train size: {len(X_train)}")
    print(f"Test size:  {len(X_test)}")
    
    # Vectorize text (convert to numbers)
    print("\nVectorizing text...")
    vectorizer = CountVectorizer(max_features=100)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    print(f"✓ Created {X_train_vec.shape[1]} features")
    
    # Train model
    print("\nTraining Naive Bayes classifier...")
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)
    
    # Evaluate
    train_acc = accuracy_score(y_train, model.predict(X_train_vec))
    test_acc = accuracy_score(y_test, model.predict(X_test_vec))
    
    print(f"\n✓ Training complete!")
    print(f"  Train Accuracy: {train_acc:.2%}")
    print(f"  Test Accuracy:  {test_acc:.2%}")
    
    # Save model
    model_dir = os.path.join(os.path.dirname(__file__), "../model")
    os.makedirs(model_dir, exist_ok=True)
    
    model_path = os.path.join(model_dir, model_name)
    vectorizer_path = os.path.join(model_dir, "vectorizer.pkl")
    
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
    
    print(f"\n✓ Model saved: {model_path}")
    print("=" * 50)
    
    return {
        'train_accuracy': float(train_acc),
        'test_accuracy': float(test_acc)
    }


# Predict on new reviews
def predict_sentiment(model_name: str, metrics: dict):
    print("=" * 50)
    print("TASK 4: Making Predictions")
    print("=" * 50)
    
    # Load model
    model_path = os.path.join(os.path.dirname(__file__), "../model", model_name)
    vectorizer_path = os.path.join(os.path.dirname(__file__), "../model", "vectorizer.pkl")
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(vectorizer_path, 'rb') as f:
        vectorizer = pickle.load(f)
    
    print("✓ Model loaded")
    
    # New reviews to classify
    new_reviews = [
        "This is wonderful! I really enjoy it.",
        "Not good at all. Very bad experience.",
        "Amazing quality and great price!",
        "Terrible. Would not recommend."
    ]
    
    print(f"\nPredicting sentiment for {len(new_reviews)} new reviews...\n")
    
    predictions = []
    for review in new_reviews:
        # Clean text
        clean = review.lower().replace('[^\w\s]', '')
        
        # Vectorize
        vec = vectorizer.transform([clean])
        
        # Predict
        pred = model.predict(vec)[0]
        
        print(f"Review: {review}")
        print(f"→ Sentiment: {pred.upper()}\n")
        
        predictions.append(pred)
    
    print("=" * 50)
    print("PIPELINE COMPLETE!")
    print("=" * 50)
    print(f"Model Accuracy: {metrics['test_accuracy']:.2%}")
    print(f"Predictions: {len(predictions)} reviews classified")
    print("=" * 50)
    
    return {
        'predictions': predictions,
        'num_predictions': len(predictions)
    }