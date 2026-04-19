"""
MITRE ATT&CK Classifier - Preprocessor Module
==============================================
Comprehensive data preprocessing pipeline for network intrusion detection.
Handles categorical encoding, feature scaling, class imbalance with SMOTE,
and data splitting for MITRE ATT&CK tactic classification.

Author: Cybersecurity Intelligence Layer
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from pathlib import Path
import pickle
from typing import Tuple, Dict, Any
import warnings
warnings.filterwarnings('ignore')

# Import our attack mapper
from attack_mapper import AttackMapper

# Configuration
CONFIG = {
    # Data processing parameters
    "test_size": 0.2,
    "random_state": 42,
    "stratify": True,
    
    # SMOTE parameters for handling class imbalance
    "smote_random_state": 42,
    "smote_k_neighbors": 5,
    
    # Feature columns (excluding target and metadata)
    "categorical_features": ["protocol_type", "service", "flag"],
    "drop_columns": ["attack_type", "difficulty_level"],
    "target_column": "mitre_tactic",
    
    # File paths for saving processed data and encoders
    "output_dir": Path("../data"),
    "processed_train_file": "train_processed.pkl",
    "processed_test_file": "test_processed.pkl",
    "encoders_file": "preprocessing_encoders.pkl",
    "scaler_file": "feature_scaler.pkl"
}

class NetworkDataPreprocessor:
    """
    Comprehensive preprocessor for network intrusion data.
    Handles the complete pipeline from raw data to ML-ready features.
    """
    
    def __init__(self):
        """Initialize the preprocessor with encoders and scalers."""
        self.attack_mapper = AttackMapper()
        self.label_encoders = {}
        self.target_encoder = LabelEncoder()
        self.feature_scaler = StandardScaler()
        self.feature_columns = None
        self.processing_stats = {}
        
        print("NetworkDataPreprocessor initialized")
        print("Ready to process NSL-KDD dataset for MITRE ATT&CK classification")
    
    def apply_mitre_mapping(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply MITRE ATT&CK tactic mapping to the dataset.
        
        Args:
            df: Raw DataFrame with attack types
            
        Returns:
            pd.DataFrame: DataFrame with MITRE tactics mapped
        """
        print("Step 1: Applying MITRE ATT&CK tactic mapping...")
        
        # Apply attack mapping
        df_mapped = self.attack_mapper.apply_mapping(df)
        
        # Drop original attack columns
        df_mapped = df_mapped.drop(columns=CONFIG["drop_columns"], errors='ignore')
        
        print(f"  Mapped {df.shape[0]} records to MITRE tactics")
        print(f"  Dropped columns: {CONFIG['drop_columns']}")
        
        return df_mapped
    
    def encode_categorical_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Encode categorical features using LabelEncoder.
        
        Args:
            df: DataFrame to encode
            fit: Whether to fit encoders (True for training, False for testing)
            
        Returns:
            pd.DataFrame: DataFrame with encoded categorical features
        """
        print("Step 2: Encoding categorical features...")
        
        df_encoded = df.copy()
        
        for feature in CONFIG["categorical_features"]:
            if feature not in df.columns:
                print(f"  Warning: Feature '{feature}' not found in DataFrame")
                continue
            
            if fit:
                # Fit and transform for training data
                encoder = LabelEncoder()
                df_encoded[feature] = encoder.fit_transform(df[feature].astype(str))
                self.label_encoders[feature] = encoder
                print(f"  Fitted encoder for '{feature}': {len(encoder.classes_)} unique values")
            else:
                # Transform only for test data
                if feature in self.label_encoders:
                    encoder = self.label_encoders[feature]
                    # Handle unseen categories
                    unique_values = set(df[feature].astype(str))
                    known_values = set(encoder.classes_)
                    unknown_values = unique_values - known_values
                    
                    if unknown_values:
                        print(f"  Warning: {len(unknown_values)} unknown values in '{feature}'")
                        # Map unknown values to most common class
                        most_common = encoder.classes_[0]
                        df_encoded[feature] = df[feature].astype(str).map(
                            lambda x: x if x in known_values else most_common
                        )
                    
                    df_encoded[feature] = encoder.transform(df_encoded[feature].astype(str))
                else:
                    print(f"  Error: No encoder found for feature '{feature}'")
        
        return df_encoded
    
    def scale_features(self, X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Scale numerical features using StandardScaler.
        
        Args:
            X_train: Training features
            X_test: Test features
            
        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: Scaled features
        """
        print("Step 3: Scaling numerical features...")
        
        # Get numerical columns (exclude encoded categorical)
        categorical_encoded = CONFIG["categorical_features"]
        numerical_columns = [col for col in X_train.columns if col not in categorical_encoded]
        
        print(f"  Scaling {len(numerical_columns)} numerical features")
        
        # Fit scaler on training data
        X_train_scaled = X_train.copy()
        X_test_scaled = X_test.copy()
        
        X_train_scaled[numerical_columns] = self.feature_scaler.fit_transform(X_train[numerical_columns])
        X_test_scaled[numerical_columns] = self.feature_scaler.transform(X_test[numerical_columns])
        
        print(f"  Features scaled: mean=0, std=1")
        
        return X_train_scaled, X_test_scaled
    
    def encode_target(self, y_train: pd.Series, y_test: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
        """
        Encode target variable (MITRE tactics) using LabelEncoder.
        
        Args:
            y_train: Training target
            y_test: Test target
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Encoded targets
        """
        print("Step 4: Encoding target variable (MITRE tactics)...")
        
        # Fit encoder on training data
        y_train_encoded = self.target_encoder.fit_transform(y_train)
        y_test_encoded = self.target_encoder.transform(y_test)
        
        print(f"  Encoded {len(self.target_encoder.classes_)} MITRE tactics:")
        for i, tactic in enumerate(self.target_encoder.classes_):
            print(f"    {i}: {tactic}")
        
        return y_train_encoded, y_test_encoded
    
    def apply_smote(self, X_train: pd.DataFrame, y_train: np.ndarray) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Apply SMOTE to handle class imbalance in training data.
        
        Args:
            X_train: Training features
            y_train: Training targets
            
        Returns:
            Tuple[pd.DataFrame, np.ndarray]: Resampled training data
        """
        print("Step 5: Applying SMOTE for class balance...")
        
        # Display class distribution before SMOTE
        unique, counts = np.unique(y_train, return_counts=True)
        print("  Class distribution before SMOTE:")
        for i, (class_id, count) in enumerate(zip(unique, counts)):
            tactic_name = self.target_encoder.inverse_transform([class_id])[0]
            percentage = (count / len(y_train)) * 100
            print(f"    {tactic_name}: {count} ({percentage:.1f}%)")
        
        # Apply SMOTE
        smote = SMOTE(
            random_state=CONFIG["smote_random_state"],
            k_neighbors=CONFIG["smote_k_neighbors"]
        )
        
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
        
        # Display class distribution after SMOTE
        unique_resampled, counts_resampled = np.unique(y_train_resampled, return_counts=True)
        print("  Class distribution after SMOTE:")
        for i, (class_id, count) in enumerate(zip(unique_resampled, counts_resampled)):
            tactic_name = self.target_encoder.inverse_transform([class_id])[0]
            percentage = (count / len(y_train_resampled)) * 100
            print(f"    {tactic_name}: {count} ({percentage:.1f}%)")
        
        print(f"  Training samples increased from {len(y_train)} to {len(y_train_resampled)}")
        
        return X_train_resampled, y_train_resampled
    
    def split_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split data into training and testing sets.
        
        Args:
            df: Processed DataFrame
            
        Returns:
            Tuple: (X_train, X_test, y_train, y_test)
        """
        print("Step 6: Splitting data into train/test sets...")
        
        # Separate features and target
        X = df.drop(columns=[CONFIG["target_column"]])
        y = df[CONFIG["target_column"]]
        
        # Store feature columns for inference
        self.feature_columns = X.columns.tolist()
        
        # Split with stratification
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=CONFIG["test_size"],
            random_state=CONFIG["random_state"],
            stratify=y if CONFIG["stratify"] else None
        )
        
        print(f"  Training set: {X_train.shape[0]} samples")
        print(f"  Test set: {X_test.shape[0]} samples")
        print(f"  Features: {X_train.shape[1]}")
        
        return X_train, X_test, y_train, y_test
    
    def save_preprocessing_artifacts(self, output_dir: Path) -> None:
        """
        Save preprocessing artifacts (encoders, scalers) for inference.
        
        Args:
            output_dir: Directory to save artifacts
        """
        print("Saving preprocessing artifacts...")
        
        output_dir.mkdir(exist_ok=True)
        
        # Save label encoders
        encoders_path = output_dir / CONFIG["encoders_file"]
        with open(encoders_path, 'wb') as f:
            pickle.dump({
                'label_encoders': self.label_encoders,
                'target_encoder': self.target_encoder,
                'feature_columns': self.feature_columns
            }, f)
        
        # Save feature scaler
        scaler_path = output_dir / CONFIG["scaler_file"]
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.feature_scaler, f)
        
        print(f"  Encoders saved to: {encoders_path}")
        print(f"  Scaler saved to: {scaler_path}")
    
    def preprocess_pipeline(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Complete preprocessing pipeline for training and testing data.
        
        Args:
            train_df: Raw training DataFrame
            test_df: Raw test DataFrame
            
        Returns:
            Dict: Processed data and preprocessing artifacts
        """
        print("Starting complete preprocessing pipeline...")
        print("=" * 60)
        
        # Step 1: Apply MITRE mapping
        train_mapped = self.apply_mitre_mapping(train_df)
        test_mapped = self.apply_mitre_mapping(test_df)
        
        # Step 2: Encode categorical features
        train_encoded = self.encode_categorical_features(train_mapped, fit=True)
        test_encoded = self.encode_categorical_features(test_mapped, fit=False)
        
        # Step 6: Split data (before SMOTE to avoid data leakage)
        X_train, X_test, y_train, y_test = self.split_data(train_encoded)
        
        # Step 4: Encode target variable
        y_train_encoded, y_test_encoded = self.encode_target(y_train, y_test)
        
        # Step 3: Scale features
        X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)
        
        # Step 5: Apply SMOTE to training data only
        X_train_final, y_train_final = self.apply_smote(X_train_scaled, y_train_encoded)
        
        # Convert to DataFrames for consistency
        X_train_final = pd.DataFrame(X_train_final, columns=self.feature_columns)
        X_test_final = pd.DataFrame(X_test_scaled, columns=self.feature_columns)
        
        # Save preprocessing artifacts
        self.save_preprocessing_artifacts(CONFIG["output_dir"])
        
        # Store processing statistics
        self.processing_stats = {
            'original_train_shape': train_df.shape,
            'original_test_shape': test_df.shape,
            'final_train_shape': X_train_final.shape,
            'final_test_shape': X_test_final.shape,
            'feature_count': len(self.feature_columns),
            'tactic_classes': list(self.target_encoder.classes_),
            'smote_applied': True,
            'categorical_features_encoded': len(CONFIG["categorical_features"])
        }
        
        print("\nPreprocessing pipeline completed successfully!")
        print("=" * 60)
        
        return {
            'X_train': X_train_final,
            'X_test': X_test_final,
            'y_train': y_train_final,
            'y_test': y_test_encoded,
            'feature_columns': self.feature_columns,
            'target_encoder': self.target_encoder,
            'processing_stats': self.processing_stats
        }
    
    def get_preprocessing_summary(self) -> Dict[str, Any]:
        """
        Get summary of preprocessing operations.
        
        Returns:
            Dict: Preprocessing summary statistics
        """
        if not self.processing_stats:
            return {"status": "No preprocessing performed yet"}
        
        summary = self.processing_stats.copy()
        summary['label_encoders_count'] = len(self.label_encoders)
        summary['target_classes'] = list(self.target_encoder.classes_)
        
        return summary

def main():
    """
    Main function to demonstrate preprocessing functionality.
    """
    print("MITRE ATT&CK Classifier - Data Preprocessor")
    print("=" * 50)
    
    # Load sample data (would normally use data_loader)
    from data_loader import download_and_load_datasets
    
    # Download and load datasets
    train_df, test_df = download_and_load_datasets()
    
    if train_df is not None and test_df is not None:
        # Initialize preprocessor
        preprocessor = NetworkDataPreprocessor()
        
        # Run preprocessing pipeline
        processed_data = preprocessor.preprocess_pipeline(train_df, test_df)
        
        # Display summary
        print("\nPreprocessing Summary:")
        summary = preprocessor.get_preprocessing_summary()
        for key, value in summary.items():
            print(f"  {key}: {value}")
        
        return processed_data
    else:
        print("Failed to load datasets for preprocessing")
        return None

if __name__ == "__main__":
    main()
