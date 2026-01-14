"""
Model Pipeline Module for Fake News Detection

This module provides the NewsClassifier class for training, evaluating,
and deploying a machine learning model for news classification.

Classes:
    NewsClassifier: End-to-end ML pipeline for fake news detection.
"""

import os
import pickle
from typing import Tuple, Optional, Dict, Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from .preprocessing import NewsPreprocessor


class NewsClassifier:
    """
    A production-ready classifier for fake news detection.
    
    This class provides:
    - TF-IDF vectorization for text features
    - LogisticRegression model (supports predict_proba for confidence scores)
    - 80/20 train-test split with fixed random state
    - Comprehensive evaluation metrics
    - Crash-safe model persistence
    
    Attributes:
        vectorizer (TfidfVectorizer): Fitted TF-IDF vectorizer.
        model (LogisticRegression): Trained classification model.
        preprocessor (NewsPreprocessor): Text preprocessing instance.
        is_trained (bool): Whether the model has been trained.
    
    Example:
        >>> classifier = NewsClassifier()
        >>> classifier.train()
        >>> prediction, confidence = classifier.predict("Some news article text")
        >>> print(f"Prediction: {'REAL' if prediction == 1 else 'FAKE'} ({confidence:.2%})")
    """
    
    def __init__(
        self,
        data_dir: str = 'data',
        max_features: int = 10000,
        random_state: int = 42
    ):
        """
        Initialize the NewsClassifier.
        
        Args:
            data_dir: Path to directory containing training data.
                     Defaults to 'data'.
            max_features: Maximum number of TF-IDF features.
                         Defaults to 10000.
            random_state: Random seed for reproducibility.
                         Defaults to 42.
        """
        self.data_dir = data_dir
        self.max_features = max_features
        self.random_state = random_state
        
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words='english',
            ngram_range=(1, 2),  # Unigrams and bigrams
            min_df=2,  # Ignore very rare terms
            max_df=0.95  # Ignore very common terms
        )
        
        self.model = LogisticRegression(
            max_iter=1000,
            random_state=random_state,
            solver='lbfgs',
            n_jobs=-1,  # Use all CPU cores
            class_weight='balanced'  # Handle any class imbalance
        )
        
        self.preprocessor = NewsPreprocessor(data_dir=data_dir)
        self.is_trained = False
        self._metrics: Dict[str, Any] = {}
    
    def train(
        self,
        test_size: float = 0.2,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Train the classifier on the news dataset.
        
        Performs:
        1. Data loading and preprocessing
        2. TF-IDF vectorization
        3. 80/20 train-test split
        4. Model training
        5. Evaluation and metric reporting
        
        Args:
            test_size: Fraction of data for testing. Defaults to 0.2.
            verbose: Whether to print training progress. Defaults to True.
        
        Returns:
            Dictionary containing training metrics.
        
        Raises:
            FileNotFoundError: If training data is missing.
        """
        if verbose:
            print("=" * 60)
            print("FAKE NEWS CLASSIFIER - TRAINING PIPELINE")
            print("=" * 60)
        
        # Step 1: Load and preprocess data
        if verbose:
            print("\n[1/4] Loading and preprocessing data...")
        X_text, y = self.preprocessor.load_and_preprocess()
        
        # Step 2: TF-IDF Vectorization
        if verbose:
            print("\n[2/4] Applying TF-IDF vectorization...")
        X = self.vectorizer.fit_transform(X_text)
        if verbose:
            print(f"  Feature matrix shape: {X.shape}")
        
        # Step 3: Train-test split
        if verbose:
            print(f"\n[3/4] Splitting data ({int((1-test_size)*100)}/{int(test_size*100)})...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=y
        )
        if verbose:
            print(f"  Training samples: {X_train.shape[0]}")
            print(f"  Testing samples: {X_test.shape[0]}")
        
        # Step 4: Train model
        if verbose:
            print("\n[4/4] Training LogisticRegression model...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Evaluate
        if verbose:
            print("\n" + "=" * 60)
            print("EVALUATION RESULTS")
            print("=" * 60)
        
        y_pred = self.model.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        conf_matrix = confusion_matrix(y_test, y_pred)
        class_report = classification_report(y_test, y_pred, target_names=['FAKE', 'REAL'])
        
        self._metrics = {
            'accuracy': accuracy,
            'confusion_matrix': conf_matrix,
            'classification_report': class_report,
            'train_samples': X_train.shape[0],
            'test_samples': X_test.shape[0],
            'features': X.shape[1]
        }
        
        if verbose:
            print(f"\nAccuracy: {accuracy:.4f} ({accuracy:.2%})")
            print(f"\nConfusion Matrix:")
            print(f"                 Predicted")
            print(f"                 FAKE    REAL")
            print(f"  Actual FAKE   {conf_matrix[0][0]:5d}   {conf_matrix[0][1]:5d}")
            print(f"  Actual REAL   {conf_matrix[1][0]:5d}   {conf_matrix[1][1]:5d}")
            print(f"\nClassification Report:")
            print(class_report)
        
        return self._metrics
    
    def predict(self, text: str) -> Tuple[int, float]:
        """
        Predict whether a news article is fake or real.
        
        Args:
            text: The news article text to classify.
        
        Returns:
            Tuple of (prediction, confidence) where:
                prediction: 0 for FAKE, 1 for REAL
                confidence: Probability of the predicted class (0.0 to 1.0)
        
        Raises:
            RuntimeError: If model hasn't been trained or loaded.
            ValueError: If input text is empty.
        """
        if not self.is_trained:
            raise RuntimeError(
                "Model has not been trained. "
                "Call train() or load_model() first."
            )
        
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty.")
        
        # Preprocess
        cleaned_text = self.preprocessor.clean_text(text)
        
        if not cleaned_text:
            raise ValueError(
                "Text is empty after preprocessing. "
                "Please provide more meaningful content."
            )
        
        # Vectorize
        X = self.vectorizer.transform([cleaned_text])
        
        # Predict with probabilities
        prediction = self.model.predict(X)[0]
        probabilities = self.model.predict_proba(X)[0]
        confidence = probabilities[prediction]
        
        return int(prediction), float(confidence)
    
    def predict_batch(self, texts: list) -> list:
        """
        Predict labels for multiple texts.
        
        Args:
            texts: List of news article texts.
        
        Returns:
            List of (prediction, confidence) tuples.
        """
        results = []
        for text in texts:
            try:
                pred, conf = self.predict(text)
                results.append((pred, conf))
            except ValueError:
                results.append((None, 0.0))
        return results
    
    def save_model(self, models_dir: str = 'src/models') -> Tuple[str, str]:
        """
        Save trained model and vectorizer to disk.
        
        Creates the models directory if it doesn't exist (crash-safe).
        Uses OS-independent paths for cross-platform compatibility.
        
        Args:
            models_dir: Directory to save model files.
                       Defaults to 'src/models'.
        
        Returns:
            Tuple of (model_path, vectorizer_path) as absolute paths.
        
        Raises:
            RuntimeError: If model hasn't been trained.
            IOError: If files cannot be written.
        """
        if not self.is_trained:
            raise RuntimeError(
                "Cannot save untrained model. "
                "Call train() first."
            )
        
        # Create directory if it doesn't exist (crash-safe)
        os.makedirs(models_dir, exist_ok=True)
        
        # Define paths using OS-independent joins
        model_path = os.path.join(models_dir, 'model.pkl')
        vectorizer_path = os.path.join(models_dir, 'vectorizer.pkl')
        
        # Save model
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)
        
        # Save vectorizer
        with open(vectorizer_path, 'wb') as f:
            pickle.dump(self.vectorizer, f)
        
        print(f"Model saved to: {os.path.abspath(model_path)}")
        print(f"Vectorizer saved to: {os.path.abspath(vectorizer_path)}")
        
        return os.path.abspath(model_path), os.path.abspath(vectorizer_path)
    
    def load_model(self, models_dir: str = 'src/models') -> None:
        """
        Load trained model and vectorizer from disk.
        
        Args:
            models_dir: Directory containing model files.
                       Defaults to 'src/models'.
        
        Raises:
            FileNotFoundError: If model files don't exist.
            pickle.UnpicklingError: If files are corrupted.
        """
        model_path = os.path.join(models_dir, 'model.pkl')
        vectorizer_path = os.path.join(models_dir, 'vectorizer.pkl')
        
        # Check files exist
        missing = []
        if not os.path.exists(model_path):
            missing.append(f"model.pkl not found at: {os.path.abspath(model_path)}")
        if not os.path.exists(vectorizer_path):
            missing.append(f"vectorizer.pkl not found at: {os.path.abspath(vectorizer_path)}")
        
        if missing:
            raise FileNotFoundError(
                "Model files not found:\n" +
                "\n".join(f"  - {msg}" for msg in missing) +
                "\n\nPlease train the model first using: classifier.train()"
            )
        
        # Load model
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        
        # Load vectorizer
        with open(vectorizer_path, 'rb') as f:
            self.vectorizer = pickle.load(f)
        
        self.is_trained = True
        print(f"Model loaded from: {os.path.abspath(model_path)}")
        print(f"Vectorizer loaded from: {os.path.abspath(vectorizer_path)}")
    
    def get_metrics(self) -> Dict[str, Any]:
        """
        Get training metrics from the last training run.
        
        Returns:
            Dictionary containing accuracy, confusion matrix, and other metrics.
            Empty dict if model hasn't been trained.
        """
        return self._metrics.copy()


def train_and_save(data_dir: str = 'data', models_dir: str = 'src/models') -> NewsClassifier:
    """
    Convenience function to train and save a new model.
    
    Args:
        data_dir: Path to data directory.
        models_dir: Path to save models.
    
    Returns:
        Trained NewsClassifier instance.
    """
    classifier = NewsClassifier(data_dir=data_dir)
    classifier.train()
    classifier.save_model(models_dir=models_dir)
    return classifier


if __name__ == "__main__":
    # Train and save model when run directly
    print("Training Fake News Classifier...")
    print()
    
    classifier = train_and_save()
    
    print("\n" + "=" * 60)
    print("TESTING PREDICTIONS")
    print("=" * 60)
    
    # Test with sample texts
    test_texts = [
        "BREAKING: Scientists discover cure for all diseases using simple household items!",
        "The Federal Reserve announced a 0.25% interest rate increase following their quarterly meeting."
    ]
    
    for text in test_texts:
        pred, conf = classifier.predict(text)
        label = "REAL" if pred == 1 else "FAKE"
        print(f"\nText: {text[:60]}...")
        print(f"Prediction: {label} (Confidence: {conf:.2%})")
