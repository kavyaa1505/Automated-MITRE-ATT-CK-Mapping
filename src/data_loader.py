"""
MITRE ATT&CK Classifier - Data Loader Module
=============================================
Downloads and loads the NSL-KDD dataset for network intrusion detection.
The NSL-KDD dataset is a refined version of the KDD'99 dataset used for
evaluating network intrusion detection systems.

Author: Cybersecurity Intelligence Layer
"""

import pandas as pd
import requests
from pathlib import Path
from typing import Tuple, Optional
import time

# Configuration
CONFIG = {
    # NSL-KDD dataset URLs from GitHub repository
    "train_url": "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTrain%2B.txt",
    "test_url": "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTest%2B.txt",
    
    # Local file paths
    "data_dir": Path("../data"),
    "train_file": "KDDTrain+.txt",
    "test_file": "KDDTest+.txt",
    
    # Column names for NSL-KDD dataset (43 columns total)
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
        "dst_host_srv_rerror_rate", "attack_type", "difficulty_level"
    ],
    
    # Request timeout in seconds
    "timeout": 30
}

def download_file(url: str, file_path: Path, timeout: int = 30) -> bool:
    """
    Download a file from URL with error handling and progress indication.
    
    Args:
        url: URL to download from
        file_path: Local path to save the file
        timeout: Request timeout in seconds
        
    Returns:
        bool: True if download successful, False otherwise
    """
    try:
        print(f"Downloading {file_path.name} from {url}...")
        response = requests.get(url, timeout=timeout, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        downloaded = 0
        
        with open(file_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        progress = (downloaded / total_size) * 100
                        print(f"\rProgress: {progress:.1f}%", end='', flush=True)
        
        print(f"\nSuccessfully downloaded {file_path.name}")
        return True
        
    except requests.exceptions.RequestException as e:
        print(f"\nError downloading {file_path.name}: {e}")
        return False
    except Exception as e:
        print(f"\nUnexpected error downloading {file_path.name}: {e}")
        return False

def load_dataset(file_path: Path, column_names: list) -> Optional[pd.DataFrame]:
    """
    Load NSL-KDD dataset from file with proper column assignment.
    
    Args:
        file_path: Path to the dataset file
        column_names: List of column names to assign
        
    Returns:
        pd.DataFrame: Loaded dataset or None if failed
    """
    try:
        print(f"Loading dataset from {file_path}...")
        
        # NSL-KDD files are space-separated, not comma-separated
        df = pd.read_csv(file_path, names=column_names, sep=',')
        
        print(f"Dataset loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
        print(f"Attack types found: {df['attack_type'].nunique()} unique values")
        
        return df
        
    except FileNotFoundError:
        print(f"Error: Dataset file {file_path} not found")
        return None
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None

def download_and_load_datasets() -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """
    Download NSL-KDD datasets (train and test) and load them into DataFrames.
    Attempts to download if files don't exist locally.
    
    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: (train_df, test_df) or (None, None) if failed
    """
    # Create data directory if it doesn't exist
    CONFIG["data_dir"].mkdir(exist_ok=True)
    
    # File paths
    train_path = CONFIG["data_dir"] / CONFIG["train_file"]
    test_path = CONFIG["data_dir"] / CONFIG["test_file"]
    
    # Download train dataset if not exists
    if not train_path.exists():
        if not download_file(CONFIG["train_url"], train_path, CONFIG["timeout"]):
            print("\nFailed to download training dataset.")
            print(f"Please manually download from: {CONFIG['train_url']}")
            return None, None
    
    # Download test dataset if not exists
    if not test_path.exists():
        if not download_file(CONFIG["test_url"], test_path, CONFIG["timeout"]):
            print("\nFailed to download test dataset.")
            print(f"Please manually download from: {CONFIG['test_url']}")
            return None, None
    
    # Load datasets
    train_df = load_dataset(train_path, CONFIG["column_names"])
    test_df = load_dataset(test_path, CONFIG["column_names"])
    
    return train_df, test_df

def get_dataset_info(df: pd.DataFrame, dataset_name: str = "Dataset") -> None:
    """
    Print comprehensive information about the dataset.
    
    Args:
        df: DataFrame to analyze
        dataset_name: Name of the dataset for display
    """
    if df is None:
        print(f"{dataset_name}: None")
        return
    
    print(f"\n{'='*50}")
    print(f"{dataset_name} Information")
    print(f"{'='*50}")
    print(f"Shape: {df.shape}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    print(f"\nAttack type distribution:")
    attack_counts = df['attack_type'].value_counts()
    for attack, count in attack_counts.head(10).items():
        percentage = (count / len(df)) * 100
        print(f"  {attack:15s}: {count:6d} ({percentage:5.1f}%)")
    
    if len(attack_counts) > 10:
        print(f"  ... and {len(attack_counts) - 10} more attack types")
    
    print(f"\nProtocol types: {df['protocol_type'].unique()}")
    print(f"Services: {df['service'].nunique()} unique values")
    print(f"Flags: {df['flag'].unique()}")

def main():
    """
    Main function to demonstrate data loading functionality.
    """
    print("MITRE ATT&CK Classifier - Data Loader")
    print("=" * 50)
    
    # Download and load datasets
    train_df, test_df = download_and_load_datasets()
    
    if train_df is not None and test_df is not None:
        # Display dataset information
        get_dataset_info(train_df, "Training Dataset")
        get_dataset_info(test_df, "Test Dataset")
        
        print(f"\nDatasets ready for preprocessing!")
        print(f"Training set: {train_df.shape}")
        print(f"Test set: {test_df.shape}")
        
        return train_df, test_df
    else:
        print("\nFailed to load datasets. Please check the error messages above.")
        return None, None

if __name__ == "__main__":
    main()
