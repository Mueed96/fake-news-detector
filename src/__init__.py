"""
Fake News Detection System - Source Package

This package contains the core ML components:
- preprocessing: Text cleaning and data loading
- model_pipeline: Model training and prediction
"""

from .preprocessing import NewsPreprocessor
from .model_pipeline import NewsClassifier

__version__ = "1.0.0"
__all__ = ["NewsPreprocessor", "NewsClassifier"]
