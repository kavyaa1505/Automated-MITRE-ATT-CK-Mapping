"""
MITRE ATT&CK Classifier - CLI Inference Tool
==============================================
Command-line interface for predicting MITRE ATT&CK tactics from network
intrusion log entries using the trained XGBoost model. Supports CSV file
input and demo mode with synthetic test samples.

Author: Cybersecurity Intelligence Layer
"""

import pandas as pd
import numpy as np
import argparse
import sys
from pathlib import Path
import joblib
import pickle
from typing import Dict, Any, List, Optional
import warnings
warnings.filterwarnings('ignore')

# Configuration
CONFIG = {
    # Model and preprocessing file paths
    "models_dir": Path("models"),
    "xgb_model_file": "xgboost_mitre_classifier.pkl",
    "preprocessing_encoders_file": "preprocessing_encoders.pkl",
    "feature_scaler_file": "feature_scaler.pkl",
    
    # Output paths
    "outputs_dir": Path("outputs"),
    "predictions_file": "predictions.csv",
    
    # NSL-KDD column names
    "column_names": [
        "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
        "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
        "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
        "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
        "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
        "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
        "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
        "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
        "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
        "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
        "dst_host_srv_rerror_rate"
    ],
    
    # MITRE ATT&CK tactics mapping
    "tactic_classes": ["Benign", "Discovery", "Initial Access", "Privilege Escalation", "Impact", "Other"]
}

class MITREClassifierCLI:
    """
    Command-line interface for MITRE ATT&CK tactic classification.
    """
    
    def __init__(self):
        """Initialize the CLI with loaded model and preprocessing artifacts."""
        self.model = None
        self.label_encoders = {}
        self.target_encoder = None
        self.feature_scaler = None
        self.feature_columns = None
        
        print("MITRE ATT&CK Classifier CLI")
        print("=" * 40)
        
        # Load model and preprocessing artifacts
        if not self.load_model():
            print("Error: Failed to load model. Please run training first.")
            sys.exit(1)
    
    def load_model(self) -> bool:
        """
        Load the trained XGBoost model and preprocessing artifacts.
        
        Returns:
            bool: True if loading successful, False otherwise
        """
        print("Loading model and preprocessing artifacts...")
        
        try:
            # Load XGBoost model
            model_path = CONFIG["models_dir"] / CONFIG["xgb_model_file"]
            if not model_path.exists():
                print(f"  Error: Model file not found at {model_path}")
                return False
            
            self.model = joblib.load(model_path)
            print(f"  XGBoost model loaded from {model_path}")
            
            # Load preprocessing encoders
            encoders_path = CONFIG["models_dir"] / CONFIG["preprocessing_encoders_file"]
            if encoders_path.exists():
                with open(encoders_path, 'rb') as f:
                    encoders_data = pickle.load(f)
                    self.label_encoders = encoders_data['label_encoders']
                    self.target_encoder = encoders_data['target_encoder']
                    self.feature_columns = encoders_data['feature_columns']
                print(f"  Preprocessing encoders loaded from {encoders_path}")
            else:
                print(f"  Warning: Encoders file not found at {encoders_path}")
            
            # Load feature scaler
            scaler_path = CONFIG["models_dir"] / CONFIG["feature_scaler_file"]
            if scaler_path.exists():
                self.feature_scaler = joblib.load(scaler_path)
                print(f"  Feature scaler loaded from {scaler_path}")
            else:
                print(f"  Warning: Scaler file not found at {scaler_path}")
            
            print("  Model and artifacts loaded successfully!")
            return True
            
        except Exception as e:
            print(f"  Error loading model: {e}")
            return False
    
    def preprocess_input_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess input data using the same pipeline as training.
        
        Args:
            df: Input DataFrame with raw features
            
        Returns:
            pd.DataFrame: Preprocessed DataFrame ready for prediction
        """
        print("Preprocessing input data...")
        
        df_processed = df.copy()
        
        # Encode categorical features
        categorical_features = ["protocol_type", "service", "flag"]
        for feature in categorical_features:
            if feature in df.columns and feature in self.label_encoders:
                encoder = self.label_encoders[feature]
                
                # Handle unknown categories
                unique_values = set(df[feature].astype(str))
                known_values = set(encoder.classes_)
                unknown_values = unique_values - known_values
                
                if unknown_values:
                    print(f"    Warning: {len(unknown_values)} unknown values in '{feature}'")
                    # Map unknown values to most common class
                    most_common = encoder.classes_[0]
                    df_processed[feature] = df[feature].astype(str).map(
                        lambda x: x if x in known_values else most_common
                    )
                
                df_processed[feature] = encoder.transform(df_processed[feature].astype(str))
        
        # Scale numerical features
        if self.feature_scaler is not None:
            # Get numerical columns (exclude encoded categorical)
            numerical_columns = [col for col in df_processed.columns if col not in categorical_features]
            
            if numerical_columns:
                df_processed[numerical_columns] = self.feature_scaler.transform(df_processed[numerical_columns])
        
        # Ensure correct feature order and columns
        if self.feature_columns is not None:
            # Add missing columns with zeros
            for col in self.feature_columns:
                if col not in df_processed.columns:
                    df_processed[col] = 0
            
            # Reorder columns to match training
            df_processed = df_processed[self.feature_columns]
        
        print(f"  Preprocessed {len(df_processed)} samples with {df_processed.shape[1]} features")
        return df_processed
    
    def predict_mitre_tactics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict MITRE ATT&CK tactics for input data.
        
        Args:
            df: Input DataFrame with network features
            
        Returns:
            pd.DataFrame: Original data with predictions and confidence scores
        """
        print(f"Predicting MITRE ATT&CK tactics for {len(df)} samples...")
        
        # Preprocess data
        df_processed = self.preprocess_input_data(df)
        
        # Make predictions
        predictions = self.model.predict(df_processed)
        probabilities = self.model.predict_proba(df_processed)
        
        # Convert predictions back to tactic names
        if self.target_encoder is not None:
            predicted_tactics = self.target_encoder.inverse_transform(predictions)
        else:
            # Fallback to numeric classes
            tactic_classes = CONFIG["tactic_classes"]
            predicted_tactics = [tactic_classes[i] if i < len(tactic_classes) else "Other" 
                                for i in predictions]
        
        # Get confidence scores (maximum probability)
        confidence_scores = np.max(probabilities, axis=1)
        
        # Add predictions to original DataFrame
        result_df = df.copy()
        result_df['predicted_tactic'] = predicted_tactics
        result_df['confidence_score'] = confidence_scores
        
        print(f"  Predictions completed!")
        
        return result_df
    
    def generate_summary_statistics(self, results_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate summary statistics of predictions.
        
        Args:
            results_df: DataFrame with predictions
            
        Returns:
            Dict: Summary statistics
        """
        print("Generating summary statistics...")
        
        # Tactic distribution
        tactic_counts = results_df['predicted_tactic'].value_counts()
        tactic_percentages = (tactic_counts / len(results_df) * 100).round(2)
        
        # Confidence statistics
        confidence_stats = {
            'mean_confidence': results_df['confidence_score'].mean(),
            'min_confidence': results_df['confidence_score'].min(),
            'max_confidence': results_df['confidence_score'].max(),
            'std_confidence': results_df['confidence_score'].std()
        }
        
        summary = {
            'total_samples': len(results_df),
            'tactic_distribution': tactic_counts.to_dict(),
            'tactic_percentages': tactic_percentages.to_dict(),
            'confidence_statistics': confidence_stats
        }
        
        return summary
    
    def print_summary_table(self, summary: Dict[str, Any]) -> None:
        """
        Print formatted summary table to terminal.
        
        Args:
            summary: Summary statistics dictionary
        """
        print("\n" + "=" * 60)
        print("PREDICTION SUMMARY")
        print("=" * 60)
        
        print(f"Total Samples: {summary['total_samples']:,}")
        print()
        
        print("MITRE ATT&CK Tactic Distribution:")
        print("-" * 40)
        for tactic, count in summary['tactic_distribution'].items():
            percentage = summary['tactic_percentages'][tactic]
            print(f"{tactic:20s}: {count:6,} ({percentage:5.1f}%)")
        
        print()
        print("Confidence Score Statistics:")
        print("-" * 30)
        conf_stats = summary['confidence_statistics']
        print(f"Mean:     {conf_stats['mean_confidence']:.3f}")
        print(f"Min:      {conf_stats['min_confidence']:.3f}")
        print(f"Max:      {conf_stats['max_confidence']:.3f}")
        print(f"Std Dev:  {conf_stats['std_confidence']:.3f}")
        
        print("=" * 60)
    
    def save_predictions(self, results_df: pd.DataFrame, output_path: Path) -> None:
        """
        Save prediction results to CSV file.
        
        Args:
            results_df: DataFrame with predictions
            output_path: Path to save the CSV file
        """
        print(f"Saving predictions to {output_path}...")
        
        # Create outputs directory if it doesn't exist
        output_path.parent.mkdir(exist_ok=True)
        
        # Save to CSV
        results_df.to_csv(output_path, index=False)
        print(f"  Predictions saved successfully!")
    
    def generate_demo_samples(self, num_samples: int = 5) -> pd.DataFrame:
        """
        Generate synthetic demo samples for testing.
        
        Args:
            num_samples: Number of demo samples to generate
            
        Returns:
            pd.DataFrame: Synthetic demo samples
        """
        print(f"Generating {num_samples} synthetic demo samples...")
        
        # Define realistic sample patterns for different attack types
        demo_patterns = [
            # Normal traffic
            {
                "duration": 0, "protocol_type": "tcp", "service": "http", "flag": "SF",
                "src_bytes": 500, "dst_bytes": 1000, "land": 0, "wrong_fragment": 0,
                "urgent": 0, "hot": 0, "num_failed_logins": 0, "logged_in": 1,
                "num_compromised": 0, "root_shell": 0, "su_attempted": 0,
                "num_root": 0, "num_file_creations": 0, "num_shells": 0,
                "num_access_files": 0, "num_outbound_cmds": 0, "is_host_login": 0,
                "is_guest_login": 0, "count": 5, "srv_count": 5, "serror_rate": 0.0,
                "srv_serror_rate": 0.0, "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
                "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0,
                "dst_host_count": 10, "dst_host_srv_count": 10, "dst_host_same_srv_rate": 1.0,
                "dst_host_diff_srv_rate": 0.0, "dst_host_same_src_port_rate": 0.0,
                "dst_host_srv_diff_host_rate": 0.0, "dst_host_serror_rate": 0.0,
                "dst_host_srv_serror_rate": 0.0, "dst_host_rerror_rate": 0.0,
                "dst_host_srv_rerror_rate": 0.0
            },
            # Port scan (Discovery)
            {
                "duration": 0, "protocol_type": "tcp", "service": "private", "flag": "REJ",
                "src_bytes": 0, "dst_bytes": 0, "land": 0, "wrong_fragment": 0,
                "urgent": 0, "hot": 10, "num_failed_logins": 0, "logged_in": 0,
                "num_compromised": 0, "root_shell": 0, "su_attempted": 0,
                "num_root": 0, "num_file_creations": 0, "num_shells": 0,
                "num_access_files": 0, "num_outbound_cmds": 0, "is_host_login": 0,
                "is_guest_login": 0, "count": 255, "srv_count": 255, "serror_rate": 0.0,
                "srv_serror_rate": 0.0, "rerror_rate": 1.0, "srv_rerror_rate": 1.0,
                "same_srv_rate": 0.0, "diff_srv_rate": 1.0, "srv_diff_host_rate": 1.0,
                "dst_host_count": 255, "dst_host_srv_count": 255, "dst_host_same_srv_rate": 0.0,
                "dst_host_diff_srv_rate": 1.0, "dst_host_same_src_port_rate": 0.0,
                "dst_host_srv_diff_host_rate": 1.0, "dst_host_serror_rate": 0.0,
                "dst_host_srv_serror_rate": 0.0, "dst_host_rerror_rate": 1.0,
                "dst_host_srv_rerror_rate": 1.0
            },
            # DoS attack (Impact)
            {
                "duration": 0, "protocol_type": "tcp", "service": "http", "flag": "SF",
                "src_bytes": 10000, "dst_bytes": 0, "land": 0, "wrong_fragment": 0,
                "urgent": 0, "hot": 0, "num_failed_logins": 0, "logged_in": 0,
                "num_compromised": 0, "root_shell": 0, "su_attempted": 0,
                "num_root": 0, "num_file_creations": 0, "num_shells": 0,
                "num_access_files": 0, "num_outbound_cmds": 0, "is_host_login": 0,
                "is_guest_login": 0, "count": 511, "srv_count": 511, "serror_rate": 0.0,
                "srv_serror_rate": 0.0, "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
                "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0,
                "dst_host_count": 511, "dst_host_srv_count": 511, "dst_host_same_srv_rate": 1.0,
                "dst_host_diff_srv_rate": 0.0, "dst_host_same_src_port_rate": 0.0,
                "dst_host_srv_diff_host_rate": 0.0, "dst_host_serror_rate": 0.0,
                "dst_host_srv_serror_rate": 0.0, "dst_host_rerror_rate": 0.0,
                "dst_host_srv_rerror_rate": 0.0
            },
            # Password guessing (Initial Access)
            {
                "duration": 10, "protocol_type": "tcp", "service": "telnet", "flag": "SF",
                "src_bytes": 100, "dst_bytes": 200, "land": 0, "wrong_fragment": 0,
                "urgent": 0, "hot": 5, "num_failed_logins": 5, "logged_in": 0,
                "num_compromised": 0, "root_shell": 0, "su_attempted": 0,
                "num_root": 0, "num_file_creations": 0, "num_shells": 0,
                "num_access_files": 0, "num_outbound_cmds": 0, "is_host_login": 0,
                "is_guest_login": 1, "count": 2, "srv_count": 2, "serror_rate": 0.0,
                "srv_serror_rate": 0.0, "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
                "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0,
                "dst_host_count": 20, "dst_host_srv_count": 20, "dst_host_same_srv_rate": 1.0,
                "dst_host_diff_srv_rate": 0.0, "dst_host_same_src_port_rate": 0.0,
                "dst_host_srv_diff_host_rate": 0.0, "dst_host_serror_rate": 0.0,
                "dst_host_srv_serror_rate": 0.0, "dst_host_rerror_rate": 0.0,
                "dst_host_srv_rerror_rate": 0.0
            },
            # Privilege escalation attempt
            {
                "duration": 100, "protocol_type": "tcp", "service": "ftp", "flag": "SF",
                "src_bytes": 5000, "dst_bytes": 3000, "land": 0, "wrong_fragment": 0,
                "urgent": 0, "hot": 20, "num_failed_logins": 0, "logged_in": 1,
                "num_compromised": 1, "root_shell": 1, "su_attempted": 1,
                "num_root": 1, "num_file_creations": 5, "num_shells": 1,
                "num_access_files": 10, "num_outbound_cmds": 0, "is_host_login": 0,
                "is_guest_login": 0, "count": 10, "srv_count": 10, "serror_rate": 0.0,
                "srv_serror_rate": 0.0, "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
                "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0,
                "dst_host_count": 25, "dst_host_srv_count": 25, "dst_host_same_srv_rate": 1.0,
                "dst_host_diff_srv_rate": 0.0, "dst_host_same_src_port_rate": 0.0,
                "dst_host_srv_diff_host_rate": 0.0, "dst_host_serror_rate": 0.0,
                "dst_host_srv_serror_rate": 0.0, "dst_host_rerror_rate": 0.0,
                "dst_host_srv_rerror_rate": 0.0
            }
        ]
        
        # Create DataFrame with demo patterns
        demo_samples = []
        for i in range(min(num_samples, len(demo_patterns))):
            sample = demo_patterns[i].copy()
            demo_samples.append(sample)
        
        # Add more samples if needed (with variations)
        while len(demo_samples) < num_samples:
            base_sample = demo_patterns[len(demo_samples) % len(demo_patterns)].copy()
            # Add some random variations
            base_sample['src_bytes'] = int(base_sample['src_bytes'] * np.random.uniform(0.5, 2.0))
            base_sample['dst_bytes'] = int(base_sample['dst_bytes'] * np.random.uniform(0.5, 2.0))
            base_sample['count'] = int(base_sample['count'] * np.random.uniform(0.8, 1.2))
            demo_samples.append(base_sample)
        
        return pd.DataFrame(demo_samples)
    
    def run_demo(self, num_samples: int = 5) -> None:
        """
        Run demo mode with synthetic samples.
        
        Args:
            num_samples: Number of demo samples to generate and predict
        """
        print(f"\nDEMO MODE - Generating {num_samples} synthetic samples")
        print("=" * 60)
        
        # Generate demo samples
        demo_df = self.generate_demo_samples(num_samples)
        
        print("\nGenerated Demo Samples:")
        print("-" * 40)
        print(demo_df[['protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes', 'count']].to_string(index=False))
        
        # Make predictions
        results_df = self.predict_mitre_tactics(demo_df)
        
        # Display predictions
        print(f"\nPredictions:")
        print("-" * 40)
        for i, row in results_df.iterrows():
            print(f"Sample {i+1}: {row['predicted_tactic']} (confidence: {row['confidence_score']:.3f})")
        
        # Generate and display summary
        summary = self.generate_summary_statistics(results_df)
        self.print_summary_table(summary)
        
        # Save results
        output_path = CONFIG["outputs_dir"] / "demo_predictions.csv"
        self.save_predictions(results_df, output_path)
    
    def run_file_prediction(self, input_file: Path) -> None:
        """
        Run prediction on input CSV file.
        
        Args:
            input_file: Path to input CSV file
        """
        print(f"\nFILE MODE - Processing {input_file}")
        print("=" * 60)
        
        # Load input file
        try:
            if input_file.suffix.lower() == '.csv':
                df = pd.read_csv(input_file)
            else:
                print(f"  Error: Unsupported file format {input_file.suffix}")
                return
            
            print(f"  Loaded {len(df)} samples from {input_file}")
            
        except Exception as e:
            print(f"  Error loading file {input_file}: {e}")
            return
        
        # Make predictions
        results_df = self.predict_mitre_tactics(df)
        
        # Generate and display summary
        summary = self.generate_summary_statistics(results_df)
        self.print_summary_table(summary)
        
        # Save results
        output_path = CONFIG["outputs_dir"] / CONFIG["predictions_file"]
        self.save_predictions(results_df, output_path)
        
        # Display first few predictions
        print(f"\nFirst 10 Predictions:")
        print("-" * 40)
        display_cols = ['protocol_type', 'service', 'flag', 'predicted_tactic', 'confidence_score']
        available_cols = [col for col in display_cols if col in results_df.columns]
        print(results_df[available_cols].head(10).to_string(index=False))

def main():
    """
    Main function to handle CLI arguments and run appropriate mode.
    """
    parser = argparse.ArgumentParser(
        description="MITRE ATT&CK Classifier - Predict network intrusion tactics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python app.py --demo                    # Run demo with 5 synthetic samples
  python app.py --demo --samples 10       # Run demo with 10 synthetic samples
  python app.py --input data.csv          # Predict on CSV file
  python app.py --input logs.csv --output results.csv  # Custom output path
        """
    )
    
    parser.add_argument('--input', type=Path, 
                       help='Input CSV file with network intrusion data')
    parser.add_argument('--output', type=Path, 
                       help='Output CSV file for predictions (default: outputs/predictions.csv)')
    parser.add_argument('--demo', action='store_true',
                       help='Run demo mode with synthetic samples')
    parser.add_argument('--samples', type=int, default=5,
                       help='Number of demo samples to generate (default: 5)')
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.demo and args.input is None:
        parser.error("Either --demo or --input must be specified")
    
    if args.demo and args.input is not None:
        parser.error("Cannot use both --demo and --input simultaneously")
    
    # Override output path if specified
    if args.output:
        CONFIG["predictions_file"] = args.output.name
        CONFIG["outputs_dir"] = args.output.parent
    
    # Initialize CLI and run appropriate mode
    try:
        cli = MITREClassifierCLI()
        
        if args.demo:
            cli.run_demo(args.samples)
        else:
            cli.run_file_prediction(args.input)
            
    except KeyboardInterrupt:
        print("\nOperation cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
