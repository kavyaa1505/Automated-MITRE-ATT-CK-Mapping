"""
MITRE ATT&CK Classifier - Model Trainer Module
===============================================
Trains and compares Random Forest and XGBoost models for MITRE ATT&CK
tactic classification. Provides comprehensive training pipeline with
performance comparison and model persistence.

Author: Cybersecurity Intelligence Layer
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
from pathlib import Path
import time
from typing import Dict, Any, Tuple
import warnings
warnings.filterwarnings('ignore')

# Configuration
CONFIG = {
    # Random Forest model parameters
    "rf_params": {
        "n_estimators": 200,
        "max_depth": 20,
        "class_weight": "balanced",
        "random_state": 42,
        "n_jobs": -1
    },
    
    # XGBoost model parameters (PRIMARY model)
    "xgb_params": {
        "n_estimators": 300,
        "max_depth": 8,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "use_label_encoder": False,
        "eval_metric": "mlogloss",
        "random_state": 42,
        "n_jobs": -1
    },
    
    # Model file paths
    "models_dir": Path("../models"),
    "rf_model_file": "random_forest_mitre_classifier.pkl",
    "xgb_model_file": "xgboost_mitre_classifier.pkl",
    "training_results_file": "training_results.pkl"
}

class MITREModelTrainer:
    """
    Trains Random Forest and XGBoost models for MITRE ATT&CK tactic classification.
    Provides comprehensive training pipeline with performance comparison.
    """
    
    def __init__(self):
        """Initialize the model trainer with configuration."""
        self.rf_model = None
        self.xgb_model = None
        self.training_results = {}
        self.feature_names = None
        
        print("MITREModelTrainer initialized")
        print("Ready to train Random Forest and XGBoost models")
    
    def train_random_forest(self, X_train: pd.DataFrame, y_train: np.ndarray, 
                           X_test: pd.DataFrame, y_test: np.ndarray) -> Dict[str, Any]:
        """
        Train Random Forest classifier for MITRE ATT&CK classification.
        
        Args:
            X_train: Training features
            y_train: Training targets (encoded)
            X_test: Test features
            y_test: Test targets (encoded)
            
        Returns:
            Dict: Training results and metrics
        """
        print("Training Random Forest model...")
        print("-" * 40)
        
        # Store feature names
        self.feature_names = X_train.columns.tolist()
        
        # Initialize model
        self.rf_model = RandomForestClassifier(**CONFIG["rf_params"])
        
        # Train model with timing
        start_time = time.time()
        self.rf_model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        # Make predictions
        y_train_pred = self.rf_model.predict(X_train)
        y_test_pred = self.rf_model.predict(X_test)
        
        # Calculate metrics
        train_accuracy = accuracy_score(y_train, y_train_pred)
        test_accuracy = accuracy_score(y_test, y_test_pred)
        
        # Store results
        rf_results = {
            'model_name': 'Random Forest',
            'model': self.rf_model,
            'training_time': training_time,
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'train_predictions': y_train_pred,
            'test_predictions': y_test_pred,
            'feature_importances': self.rf_model.feature_importances_,
            'overfitting_gap': train_accuracy - test_accuracy
        }
        
        # Print results
        print(f"Random Forest Training Results:")
        print(f"  Training time: {training_time:.2f} seconds")
        print(f"  Train accuracy: {train_accuracy:.4f}")
        print(f"  Test accuracy: {test_accuracy:.4f}")
        print(f"  Overfitting gap: {rf_results['overfitting_gap']:.4f}")
        
        return rf_results
    
    def train_xgboost(self, X_train: pd.DataFrame, y_train: np.ndarray,
                     X_test: pd.DataFrame, y_test: np.ndarray) -> Dict[str, Any]:
        """
        Train XGBoost classifier for MITRE ATT&CK classification (PRIMARY model).
        
        Args:
            X_train: Training features
            y_train: Training targets (encoded)
            X_test: Test features
            y_test: Test targets (encoded)
            
        Returns:
            Dict: Training results and metrics
        """
        print("\nTraining XGBoost model (PRIMARY)...")
        print("-" * 40)
        
        # Initialize model
        self.xgb_model = XGBClassifier(**CONFIG["xgb_params"])
        
        # Train model with timing
        start_time = time.time()
        self.xgb_model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        # Make predictions
        y_train_pred = self.xgb_model.predict(X_train)
        y_test_pred = self.xgb_model.predict(X_test)
        
        # Get prediction probabilities for confidence scores
        y_train_proba = self.xgb_model.predict_proba(X_train)
        y_test_proba = self.xgb_model.predict_proba(X_test)
        
        # Calculate metrics
        train_accuracy = accuracy_score(y_train, y_train_pred)
        test_accuracy = accuracy_score(y_test, y_test_pred)
        
        # Store results
        xgb_results = {
            'model_name': 'XGBoost',
            'model': self.xgb_model,
            'training_time': training_time,
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'train_predictions': y_train_pred,
            'test_predictions': y_test_pred,
            'train_probabilities': y_train_proba,
            'test_probabilities': y_test_proba,
            'feature_importances': self.xgb_model.feature_importances_,
            'overfitting_gap': train_accuracy - test_accuracy
        }
        
        # Print results
        print(f"XGBoost Training Results:")
        print(f"  Training time: {training_time:.2f} seconds")
        print(f"  Train accuracy: {train_accuracy:.4f}")
        print(f"  Test accuracy: {test_accuracy:.4f}")
        print(f"  Overfitting gap: {xgb_results['overfitting_gap']:.4f}")
        
        return xgb_results
    
    def compare_models(self, rf_results: Dict, xgb_results: Dict) -> Dict[str, Any]:
        """
        Compare performance between Random Forest and XGBoost models.
        
        Args:
            rf_results: Random Forest training results
            xgb_results: XGBoost training results
            
        Returns:
            Dict: Model comparison results
        """
        print("\nModel Performance Comparison")
        print("=" * 50)
        
        comparison = {
            'random_forest': {
                'test_accuracy': rf_results['test_accuracy'],
                'training_time': rf_results['training_time'],
                'overfitting_gap': rf_results['overfitting_gap']
            },
            'xgboost': {
                'test_accuracy': xgb_results['test_accuracy'],
                'training_time': xgb_results['training_time'],
                'overfitting_gap': xgb_results['overfitting_gap']
            },
            'winner': 'xgboost' if xgb_results['test_accuracy'] > rf_results['test_accuracy'] else 'random_forest'
        }
        
        # Print comparison table
        print(f"{'Metric':<20} {'Random Forest':<15} {'XGBoost':<15} {'Winner':<10}")
        print("-" * 60)
        print(f"{'Test Accuracy':<20} {rf_results['test_accuracy']:<15.4f} {xgb_results['test_accuracy']:<15.4f} {comparison['winner']:<10}")
        print(f"{'Training Time (s)':<20} {rf_results['training_time']:<15.2f} {xgb_results['training_time']:<15.2f} {'RF' if rf_results['training_time'] < xgb_results['training_time'] else 'XGB':<10}")
        print(f"{'Overfitting Gap':<20} {rf_results['overfitting_gap']:<15.4f} {xgb_results['overfitting_gap']:<15.4f} {'RF' if rf_results['overfitting_gap'] < xgb_results['overfitting_gap'] else 'XGB':<10}")
        
        return comparison
    
    def save_models(self, rf_results: Dict, xgb_results: Dict) -> None:
        """
        Save trained models and training results to disk.
        
        Args:
            rf_results: Random Forest training results
            xgb_results: XGBoost training results
        """
        print("\nSaving models and results...")
        
        # Create models directory
        CONFIG["models_dir"].mkdir(exist_ok=True)
        
        # Save Random Forest model
        rf_model_path = CONFIG["models_dir"] / CONFIG["rf_model_file"]
        joblib.dump(rf_results['model'], rf_model_path)
        print(f"  Random Forest model saved to: {rf_model_path}")
        
        # Save XGBoost model
        xgb_model_path = CONFIG["models_dir"] / CONFIG["xgb_model_file"]
        joblib.dump(xgb_results['model'], xgb_model_path)
        print(f"  XGBoost model saved to: {xgb_model_path}")
        
        # Save training results
        training_results_path = CONFIG["models_dir"] / CONFIG["training_results_file"]
        training_data = {
            'random_forest': rf_results,
            'xgboost': xgb_results,
            'feature_names': self.feature_names,
            'comparison': self.compare_models(rf_results, xgb_results)
        }
        joblib.dump(training_data, training_results_path)
        print(f"  Training results saved to: {training_results_path}")
    
    def get_feature_importance(self, model_results: Dict, top_n: int = 20) -> pd.DataFrame:
        """
        Get top feature importances from a trained model.
        
        Args:
            model_results: Training results containing feature importances
            top_n: Number of top features to return
            
        Returns:
            pd.DataFrame: Top features with their importance scores
        """
        if self.feature_names is None:
            return pd.DataFrame()
        
        # Create feature importance DataFrame
        feature_importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': model_results['feature_importances']
        })
        
        # Sort by importance and get top features
        top_features = feature_importance_df.sort_values('importance', ascending=False).head(top_n)
        
        return top_features
    
    def train_and_compare(self, X_train: pd.DataFrame, y_train: np.ndarray,
                         X_test: pd.DataFrame, y_test: np.ndarray) -> Dict[str, Any]:
        """
        Complete training pipeline for both models.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_test: Test features
            y_test: Test targets
            
        Returns:
            Dict: Complete training results and comparison
        """
        print("MITRE ATT&CK Model Training Pipeline")
        print("=" * 50)
        print(f"Training data shape: {X_train.shape}")
        print(f"Test data shape: {X_test.shape}")
        print(f"Number of features: {X_train.shape[1]}")
        
        # Train Random Forest
        rf_results = self.train_random_forest(X_train, y_train, X_test, y_test)
        
        # Train XGBoost
        xgb_results = self.train_xgboost(X_train, y_train, X_test, y_test)
        
        # Compare models
        comparison = self.compare_models(rf_results, xgb_results)
        
        # Get feature importances
        rf_top_features = self.get_feature_importance(rf_results)
        xgb_top_features = self.get_feature_importance(xgb_results)
        
        # Store all results
        self.training_results = {
            'random_forest': rf_results,
            'xgboost': xgb_results,
            'comparison': comparison,
            'rf_top_features': rf_top_features,
            'xgb_top_features': xgb_top_features
        }
        
        # Save models
        self.save_models(rf_results, xgb_results)
        
        print(f"\nTraining pipeline completed!")
        print(f"Best model: {comparison['winner'].upper()}")
        print(f"Best accuracy: {max(rf_results['test_accuracy'], xgb_results['test_accuracy']):.4f}")
        
        return self.training_results
    
    def load_models(self) -> Dict[str, Any]:
        """
        Load previously trained models from disk.
        
        Returns:
            Dict: Loaded models and training results
        """
        print("Loading saved models...")
        
        models_dir = CONFIG["models_dir"]
        
        # Load training results
        training_results_path = models_dir / CONFIG["training_results_file"]
        if training_results_path.exists():
            training_data = joblib.load(training_results_path)
            self.training_results = training_data
            self.feature_names = training_data['feature_names']
            self.rf_model = training_data['random_forest']['model']
            self.xgb_model = training_data['xgboost']['model']
            
            print(f"  Models loaded successfully from {models_dir}")
            return training_data
        else:
            print(f"  No saved models found at {training_results_path}")
            return {}

def main():
    """
    Main function to demonstrate model training functionality.
    """
    print("MITRE ATT&CK Classifier - Model Trainer")
    print("=" * 50)
    
    # Load preprocessed data (would normally use preprocessor output)
    try:
        from preprocessor import NetworkDataPreprocessor
        from data_loader import download_and_load_datasets
        
        # Load and preprocess data
        train_df, test_df = download_and_load_datasets()
        if train_df is not None and test_df is not None:
            preprocessor = NetworkDataPreprocessor()
            processed_data = preprocessor.preprocess_pipeline(train_df, test_df)
            
            # Extract processed data
            X_train = processed_data['X_train']
            X_test = processed_data['X_test']
            y_train = processed_data['y_train']
            y_test = processed_data['y_test']
            
            # Initialize trainer
            trainer = MITREModelTrainer()
            
            # Train and compare models
            results = trainer.train_and_compare(X_train, y_train, X_test, y_test)
            
            return results
        else:
            print("Failed to load datasets for training")
            return None
            
    except ImportError as e:
        print(f"Error importing required modules: {e}")
        print("Please ensure data_loader.py and preprocessor.py are available")
        return None

if __name__ == "__main__":
    main()
