"""
MITRE ATT&CK Classifier - Model Evaluator Module
=================================================
Comprehensive evaluation pipeline for MITRE ATT&CK tactic classification models.
Generates classification reports, confusion matrices, ROC curves, and
feature importance analysis for both Random Forest and XGBoost models.

Author: Cybersecurity Intelligence Layer
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    f1_score, roc_auc_score, roc_curve, precision_recall_curve
)
from sklearn.preprocessing import label_binarize
import joblib
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# Configuration
CONFIG = {
    # Output directory for evaluation results
    "outputs_dir": Path("../outputs"),
    "evaluation_report_file": "evaluation_report.txt",
    "confusion_matrix_rf_file": "confusion_matrix_rf.png",
    "confusion_matrix_xgb_file": "confusion_matrix_xgboost.png",
    "feature_importance_file": "feature_importance.png",
    "roc_curves_file": "roc_curves.png",
    
    # Visualization settings
    "figure_dpi": 150,
    "figure_size": (12, 8),
    "color_palette": "Set2",
    
    # Model files
    "models_dir": Path("../models"),
    "training_results_file": "training_results.pkl"
}

class MITREModelEvaluator:
    """
    Comprehensive evaluator for MITRE ATT&CK classification models.
    Generates detailed performance reports and visualizations.
    """
    
    def __init__(self):
        """Initialize the model evaluator."""
        self.training_results = {}
        self.target_encoder = None
        self.evaluation_results = {}
        
        print("MITREModelEvaluator initialized")
        print("Ready to evaluate model performance")
    
    def load_training_results(self) -> bool:
        """
        Load training results and models from disk.
        
        Returns:
            bool: True if loading successful, False otherwise
        """
        print("Loading training results...")
        
        training_results_path = CONFIG["models_dir"] / CONFIG["training_results_file"]
        
        if not training_results_path.exists():
            print(f"  Error: Training results not found at {training_results_path}")
            print("  Please run trainer.py first to generate models")
            return False
        
        try:
            self.training_results = joblib.load(training_results_path)
            self.target_encoder = self.training_results.get('target_encoder')
            
            print(f"  Training results loaded successfully")
            print(f"  Models available: {list(self.training_results.keys())}")
            return True
            
        except Exception as e:
            print(f"  Error loading training results: {e}")
            return False
    
    def calculate_comprehensive_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                      y_proba: np.ndarray = None) -> Dict[str, Any]:
        """
        Calculate comprehensive classification metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Prediction probabilities (optional)
            
        Returns:
            Dict: Comprehensive metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'macro_f1': f1_score(y_true, y_pred, average='macro'),
            'weighted_f1': f1_score(y_true, y_pred, average='weighted'),
            'classification_report': classification_report(y_true, y_pred, output_dict=True),
            'confusion_matrix': confusion_matrix(y_true, y_pred)
        }
        
        # Calculate ROC-AUC if probabilities are available
        if y_proba is not None and self.target_encoder is not None:
            try:
                # Binarize labels for multi-class ROC
                classes = self.target_encoder.classes_
                y_true_bin = label_binarize(y_true, classes=range(len(classes)))
                
                # Calculate ROC-AUC for each class (one-vs-rest)
                roc_auc_scores = {}
                for i, class_name in enumerate(classes):
                    if y_true_bin.shape[1] > 1:  # Multi-class case
                        roc_auc_scores[class_name] = roc_auc_score(y_true_bin[:, i], y_proba[:, i])
                    else:  # Binary case
                        roc_auc_scores[class_name] = roc_auc_score(y_true_bin, y_proba[:, 1])
                
                metrics['roc_auc_per_class'] = roc_auc_scores
                metrics['macro_roc_auc'] = np.mean(list(roc_auc_scores.values()))
                
            except Exception as e:
                print(f"  Warning: Could not calculate ROC-AUC: {e}")
                metrics['roc_auc_per_class'] = {}
                metrics['macro_roc_auc'] = 0.0
        
        return metrics
    
    def evaluate_model(self, model_name: str) -> Dict[str, Any]:
        """
        Evaluate a single model comprehensively.
        
        Args:
            model_name: Name of the model ('random_forest' or 'xgboost')
            
        Returns:
            Dict: Evaluation results
        """
        print(f"Evaluating {model_name.replace('_', ' ').title()} model...")
        
        if model_name not in self.training_results:
            print(f"  Error: Model '{model_name}' not found in training results")
            return {}
        
        model_data = self.training_results[model_name]
        
        # Get predictions and probabilities
        y_test = self.training_results.get('y_test')
        y_pred = model_data.get('test_predictions')
        y_proba = model_data.get('test_probabilities')
        
        if y_test is None or y_pred is None:
            print(f"  Error: Missing test data or predictions for {model_name}")
            return {}
        
        # Calculate comprehensive metrics
        metrics = self.calculate_comprehensive_metrics(y_test, y_pred, y_proba)
        
        # Add model-specific information
        metrics.update({
            'model_name': model_data.get('model_name', model_name),
            'training_time': model_data.get('training_time', 0),
            'train_accuracy': model_data.get('train_accuracy', 0),
            'test_accuracy': model_data.get('test_accuracy', 0),
            'overfitting_gap': model_data.get('overfitting_gap', 0)
        })
        
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  Macro F1: {metrics['macro_f1']:.4f}")
        print(f"  Weighted F1: {metrics['weighted_f1']:.4f}")
        if metrics['macro_roc_auc'] > 0:
            print(f"  Macro ROC-AUC: {metrics['macro_roc_auc']:.4f}")
        
        return metrics
    
    def generate_confusion_matrix_plot(self, model_name: str, save_path: Path) -> None:
        """
        Generate and save confusion matrix heatmap.
        
        Args:
            model_name: Name of the model
            save_path: Path to save the plot
        """
        if model_name not in self.evaluation_results:
            print(f"  No evaluation results for {model_name}")
            return
        
        metrics = self.evaluation_results[model_name]
        cm = metrics['confusion_matrix']
        
        # Normalize confusion matrix
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # Create plot
        plt.figure(figsize=CONFIG["figure_size"])
        
        # Get class names
        if self.target_encoder:
            class_names = self.target_encoder.classes_
        else:
            class_names = [f'Class {i}' for i in range(cm.shape[0])]
        
        # Create heatmap
        sns.heatmap(cm_normalized, 
                   annot=True, 
                   fmt='.2f', 
                   cmap='Blues',
                   xticklabels=class_names,
                   yticklabels=class_names,
                   cbar_kws={'label': 'Normalized Count'})
        
        plt.title(f'{metrics["model_name"]} - MITRE Tactic Confusion Matrix', 
                 fontsize=14, fontweight='bold')
        plt.xlabel('Predicted Tactic', fontsize=12)
        plt.ylabel('True Tactic', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        # Save plot
        plt.savefig(save_path, dpi=CONFIG["figure_dpi"], bbox_inches='tight')
        plt.close()
        
        print(f"  Confusion matrix saved to: {save_path}")
    
    def generate_feature_importance_plot(self, save_path: Path) -> None:
        """
        Generate and save feature importance plot for XGBoost model.
        
        Args:
            save_path: Path to save the plot
        """
        if 'xgboost' not in self.training_results:
            print("  No XGBoost model found for feature importance")
            return
        
        xgb_data = self.training_results['xgboost']
        feature_importances = xgb_data.get('feature_importances')
        feature_names = self.training_results.get('feature_names', [])
        
        if feature_importances is None or len(feature_names) == 0:
            print("  No feature importance data available")
            return
        
        # Create DataFrame for plotting
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': feature_importances
        }).sort_values('importance', ascending=False).head(20)
        
        # Create plot
        plt.figure(figsize=CONFIG["figure_size"])
        
        # Create horizontal bar chart with gradient colors
        colors = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(importance_df)))
        bars = plt.barh(range(len(importance_df)), importance_df['importance'], color=colors)
        
        plt.yticks(range(len(importance_df)), importance_df['feature'])
        plt.xlabel('Feature Importance', fontsize=12)
        plt.title('Top 20 Features - XGBoost MITRE Classifier', 
                 fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()  # Highest importance at top
        
        # Add importance values on bars
        for i, (bar, importance) in enumerate(zip(bars, importance_df['importance'])):
            plt.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2, 
                    f'{importance:.3f}', ha='left', va='center', fontsize=10)
        
        plt.tight_layout()
        
        # Save plot
        plt.savefig(save_path, dpi=CONFIG["figure_dpi"], bbox_inches='tight')
        plt.close()
        
        print(f"  Feature importance plot saved to: {save_path}")
    
    def generate_roc_curves_plot(self, save_path: Path) -> None:
        """
        Generate and save ROC curves for each MITRE tactic class.
        
        Args:
            save_path: Path to save the plot
        """
        if 'xgboost' not in self.evaluation_results:
            print("  No XGBoost evaluation results for ROC curves")
            return
        
        xgb_metrics = self.evaluation_results['xgboost']
        if 'roc_auc_per_class' not in xgb_metrics:
            print("  No ROC-AUC data available")
            return
        
        # Get test data and probabilities
        y_test = self.training_results.get('y_test')
        xgb_data = self.training_results['xgboost']
        y_proba = xgb_data.get('test_probabilities')
        
        if y_test is None or y_proba is None:
            print("  Missing test data or probabilities for ROC curves")
            return
        
        # Get class names
        if self.target_encoder:
            class_names = self.target_encoder.classes_
        else:
            class_names = [f'Class {i}' for i in range(y_proba.shape[1])]
        
        # Binarize labels
        y_test_bin = label_binarize(y_test, classes=range(len(class_names)))
        
        # Create plot
        plt.figure(figsize=CONFIG["figure_size"])
        
        # Plot ROC curve for each class
        for i, class_name in enumerate(class_names):
            if y_test_bin.shape[1] > 1:  # Multi-class case
                fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
            else:  # Binary case
                fpr, tpr, _ = roc_curve(y_test_bin, y_proba[:, 1])
            
            roc_auc = xgb_metrics['roc_auc_per_class'].get(class_name, 0)
            
            plt.plot(fpr, tpr, linewidth=2, 
                    label=f'{class_name} (AUC = {roc_auc:.3f})')
        
        # Plot diagonal line
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.7)
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves by MITRE ATT&CK Tactic', fontsize=14, fontweight='bold')
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save plot
        plt.savefig(save_path, dpi=CONFIG["figure_dpi"], bbox_inches='tight')
        plt.close()
        
        print(f"  ROC curves plot saved to: {save_path}")
    
    def generate_evaluation_report(self) -> str:
        """
        Generate comprehensive evaluation report.
        
        Returns:
            str: Evaluation report text
        """
        report = []
        report.append("MITRE ATT&CK Classifier - Evaluation Report")
        report.append("=" * 60)
        report.append(f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Model comparison
        report.append("MODEL PERFORMANCE COMPARISON")
        report.append("-" * 40)
        
        comparison_data = []
        for model_name, metrics in self.evaluation_results.items():
            comparison_data.append({
                'Model': metrics['model_name'],
                'Accuracy': f"{metrics['accuracy']:.4f}",
                'Macro F1': f"{metrics['macro_f1']:.4f}",
                'Weighted F1': f"{metrics['weighted_f1']:.4f}",
                'Macro ROC-AUC': f"{metrics['macro_roc_auc']:.4f}" if metrics['macro_roc_auc'] > 0 else "N/A",
                'Training Time (s)': f"{metrics['training_time']:.2f}",
                'Overfitting Gap': f"{metrics['overfitting_gap']:.4f}"
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        report.append(comparison_df.to_string(index=False))
        report.append("")
        
        # Detailed metrics for each model
        for model_name, metrics in self.evaluation_results.items():
            report.append(f"DETAILED METRICS - {metrics['model_name'].upper()}")
            report.append("-" * 50)
            
            # Overall metrics
            report.append(f"Accuracy: {metrics['accuracy']:.4f}")
            report.append(f"Macro F1 Score: {metrics['macro_f1']:.4f}")
            report.append(f"Weighted F1 Score: {metrics['weighted_f1']:.4f}")
            if metrics['macro_roc_auc'] > 0:
                report.append(f"Macro ROC-AUC: {metrics['macro_roc_auc']:.4f}")
            report.append(f"Training Time: {metrics['training_time']:.2f} seconds")
            report.append(f"Train Accuracy: {metrics['train_accuracy']:.4f}")
            report.append(f"Test Accuracy: {metrics['test_accuracy']:.4f}")
            report.append(f"Overfitting Gap: {metrics['overfitting_gap']:.4f}")
            report.append("")
            
            # Per-class metrics
            if 'classification_report' in metrics:
                class_report = metrics['classification_report']
                report.append("Per-Class Performance:")
                report.append("-" * 30)
                
                for class_name in class_report.keys():
                    if class_name not in ['accuracy', 'macro avg', 'weighted avg']:
                        class_metrics = class_report[class_name]
                        report.append(f"{class_name}:")
                        report.append(f"  Precision: {class_metrics['precision']:.3f}")
                        report.append(f"  Recall: {class_metrics['recall']:.3f}")
                        report.append(f"  F1-Score: {class_metrics['f1-score']:.3f}")
                        report.append(f"  Support: {class_metrics['support']}")
                        report.append("")
                
                # Average metrics
                report.append("Average Metrics:")
                report.append("-" * 20)
                for avg_type in ['macro avg', 'weighted avg']:
                    avg_metrics = class_report[avg_type]
                    report.append(f"{avg_type}:")
                    report.append(f"  Precision: {avg_metrics['precision']:.3f}")
                    report.append(f"  Recall: {avg_metrics['recall']:.3f}")
                    report.append(f"  F1-Score: {avg_metrics['f1-score']:.3f}")
                    report.append("")
            
            report.append("\n")
        
        # ROC-AUC scores
        if 'xgboost' in self.evaluation_results:
            xgb_metrics = self.evaluation_results['xgboost']
            if 'roc_auc_per_class' in xgb_metrics and xgb_metrics['roc_auc_per_class']:
                report.append("ROC-AUC SCORES BY CLASS (XGBoost)")
                report.append("-" * 40)
                for class_name, auc_score in xgb_metrics['roc_auc_per_class'].items():
                    report.append(f"{class_name}: {auc_score:.4f}")
                report.append("")
        
        return "\n".join(report)
    
    def save_evaluation_report(self, report_text: str) -> None:
        """
        Save evaluation report to file.
        
        Args:
            report_text: Report text to save
        """
        CONFIG["outputs_dir"].mkdir(exist_ok=True)
        report_path = CONFIG["outputs_dir"] / CONFIG["evaluation_report_file"]
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(f"Evaluation report saved to: {report_path}")
    
    def run_complete_evaluation(self) -> Dict[str, Any]:
        """
        Run complete evaluation pipeline for all models.
        
        Returns:
            Dict: Complete evaluation results
        """
        print("MITRE ATT&CK Model Evaluation Pipeline")
        print("=" * 50)
        
        # Load training results
        if not self.load_training_results():
            return {}
        
        # Create outputs directory
        CONFIG["outputs_dir"].mkdir(exist_ok=True)
        
        # Evaluate each model
        for model_name in ['random_forest', 'xgboost']:
            if model_name in self.training_results:
                self.evaluation_results[model_name] = self.evaluate_model(model_name)
        
        # Generate visualizations
        print("\nGenerating evaluation visualizations...")
        
        # Confusion matrices
        for model_name in ['random_forest', 'xgboost']:
            if model_name in self.evaluation_results:
                cm_file = CONFIG["confusion_matrix_rf_file"] if model_name == 'random_forest' else CONFIG["confusion_matrix_xgb_file"]
                cm_path = CONFIG["outputs_dir"] / cm_file
                self.generate_confusion_matrix_plot(model_name, cm_path)
        
        # Feature importance (XGBoost only)
        importance_path = CONFIG["outputs_dir"] / CONFIG["feature_importance_file"]
        self.generate_feature_importance_plot(importance_path)
        
        # ROC curves (XGBoost only)
        roc_path = CONFIG["outputs_dir"] / CONFIG["roc_curves_file"]
        self.generate_roc_curves_plot(roc_path)
        
        # Generate and save evaluation report
        report_text = self.generate_evaluation_report()
        self.save_evaluation_report(report_text)
        
        print("\nEvaluation pipeline completed!")
        print(f"Evaluation results saved to: {CONFIG['outputs_dir']}")
        
        return self.evaluation_results

def main():
    """
    Main function to demonstrate evaluation functionality.
    """
    print("MITRE ATT&CK Classifier - Model Evaluator")
    print("=" * 50)
    
    # Initialize evaluator
    evaluator = MITREModelEvaluator()
    
    # Run complete evaluation
    results = evaluator.run_complete_evaluation()
    
    if results:
        print("\nEvaluation Summary:")
        for model_name, metrics in results.items():
            print(f"  {metrics['model_name']}:")
            print(f"    Accuracy: {metrics['accuracy']:.4f}")
            print(f"    Macro F1: {metrics['macro_f1']:.4f}")
            print(f"    Weighted F1: {metrics['weighted_f1']:.4f}")
        
        return results
    else:
        print("Evaluation failed. Please check error messages above.")
        return None

if __name__ == "__main__":
    main()
