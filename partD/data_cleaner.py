import pandas as pd
import numpy as np
from datetime import datetime
from typing import Tuple, Dict, Any, Union


def clean_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Perform automated data cleaning on a Pandas DataFrame.
    
    Args:
        df: Input DataFrame to clean
        
    Returns:
        Tuple containing:
        - cleaned_df: The cleaned DataFrame
        - summary_report: Dictionary documenting cleaning operations
    """
    
    # Initialize summary report
    summary_report = {
        'missing_values_handled': 0,
        'columns_converted': {},
        'duplicate_rows_removed': 0,
        'original_shape': df.shape,
        'final_shape': None,
        'operations_performed': []
    }
    
    # Create a copy to avoid modifying original DataFrame
    cleaned_df = df.copy()
    
    # 1. Missing Value Standardization
    missing_patterns = ['N/A', '', 'null', 'None']
    original_missing_count = cleaned_df.isnull().sum().sum()
    
    # Replace missing patterns with np.nan
    for pattern in missing_patterns:
        cleaned_df = cleaned_df.replace(pattern, np.nan)
    
    new_missing_count = cleaned_df.isnull().sum().sum()
    missing_values_added = new_missing_count - original_missing_count
    summary_report['missing_values_handled'] = int(missing_values_added)
    summary_report['operations_performed'].append('Missing value standardization')
    
    # 2. Type Inference & Conversion
    object_columns = cleaned_df.select_dtypes(include=['object', 'string']).columns
    
    for col in object_columns:
        original_type = str(cleaned_df[col].dtype)
        
        # Skip if column is all null
        if cleaned_df[col].isnull().all():
            continue
            
        # Try numeric conversion first
        numeric_converted = False
        try:
            # Remove common numeric formatting characters
            temp_series = cleaned_df[col].astype(str).str.replace(r'[,$%]', '', regex=True).str.strip()
            numeric_series = pd.to_numeric(temp_series, errors='coerce')
            
            # Check if conversion was successful (not all NaN)
            if not numeric_series.isnull().all():
                cleaned_df[col] = numeric_series
                summary_report['columns_converted'][col] = {
                    'from_type': original_type,
                    'to_type': str(numeric_series.dtype),
                    'conversion_type': 'numeric'
                }
                numeric_converted = True
        except Exception:
            pass
        
        # If not numeric, try datetime conversion
        if not numeric_converted:
            try:
                # Sample non-null values to check for datetime patterns
                sample_values = cleaned_df[col].dropna().head(10).astype(str)
                
                # Check for common datetime patterns
                datetime_patterns = [
                    r'\d{4}-\d{2}-\d{2}',  # YYYY-MM-DD
                    r'\d{2}/\d{2}/\d{4}',  # MM/DD/YYYY
                    r'\d{2}-\d{2}-\d{4}',  # MM-DD-YYYY
                    r'\d{4}/\d{2}/\d{2}',  # YYYY/MM/DD
                ]
                
                is_datetime = any(sample_values.str.match(pattern, na=False).any() 
                                for pattern in datetime_patterns)
                
                if is_datetime:
                    datetime_series = pd.to_datetime(cleaned_df[col], errors='coerce')
                    
                    # Check if conversion was successful (not all NaN)
                    if not datetime_series.isnull().all():
                        cleaned_df[col] = datetime_series
                        summary_report['columns_converted'][col] = {
                            'from_type': original_type,
                            'to_type': str(datetime_series.dtype),
                            'conversion_type': 'datetime'
                        }
            except Exception:
                pass
    
    summary_report['operations_performed'].append('Type inference and conversion')
    
    # 3. Text Normalization for remaining string columns
    remaining_object_columns = cleaned_df.select_dtypes(include=['object', 'string']).columns
    
    for col in remaining_object_columns:
        # Strip whitespace and convert to lowercase
        cleaned_df[col] = cleaned_df[col].astype(str).str.strip().str.lower()
        
        # Replace empty strings created by stripping with NaN
        cleaned_df[col] = cleaned_df[col].replace('', np.nan)
    
    if len(remaining_object_columns) > 0:
        summary_report['operations_performed'].append('Text normalization')
    
    # 4. Deduplication
    original_row_count = len(cleaned_df)
    cleaned_df = cleaned_df.drop_duplicates()
    duplicate_rows_removed = original_row_count - len(cleaned_df)
    summary_report['duplicate_rows_removed'] = int(duplicate_rows_removed)
    summary_report['operations_performed'].append('Deduplication')
    
    # Final shape
    summary_report['final_shape'] = cleaned_df.shape
    
    # Add summary statistics
    summary_report['summary_statistics'] = {
        'total_rows_processed': int(original_row_count),
        'total_columns': len(cleaned_df.columns),
        'missing_values_final': int(cleaned_df.isnull().sum().sum()),
        'data_quality_score': _calculate_quality_score(df, cleaned_df)
    }
    
    return cleaned_df, summary_report


def _calculate_quality_score(original_df: pd.DataFrame, cleaned_df: pd.DataFrame) -> float:
    """
    Calculate a simple data quality score based on improvements made.
    
    Args:
        original_df: Original DataFrame
        cleaned_df: Cleaned DataFrame
        
    Returns:
        Quality score between 0 and 1
    """
    # Handle edge case of empty DataFrames
    if original_df.shape[0] == 0 or original_df.shape[1] == 0:
        return 0.0
    
    original_missing_pct = original_df.isnull().sum().sum() / (original_df.shape[0] * original_df.shape[1])
    cleaned_missing_pct = cleaned_df.isnull().sum().sum() / (cleaned_df.shape[0] * cleaned_df.shape[1])
    
    original_duplicates = original_df.duplicated().sum()
    cleaned_duplicates = cleaned_df.duplicated().sum()
    
    # Score based on reduction in missing values and duplicates
    missing_improvement = max(0, original_missing_pct - cleaned_missing_pct)
    duplicate_improvement = (original_duplicates - cleaned_duplicates) / max(1, original_duplicates)
    
    # Normalize to 0-1 scale
    score = min(1.0, (missing_improvement * 10 + duplicate_improvement * 0.5))
    
    return round(score, 3)


def print_cleaning_summary(summary_report: Dict[str, Any]) -> None:
    """
    Print a formatted summary of the cleaning operations.
    
    Args:
        summary_report: Summary report from clean_dataframe function
    """
    print("=" * 50)
    print("DATA CLEANING SUMMARY REPORT")
    print("=" * 50)
    
    print(f"\nOriginal Shape: {summary_report['original_shape']}")
    print(f"Final Shape: {summary_report['final_shape']}")
    
    print(f"\nMissing Values Handled: {summary_report['missing_values_handled']}")
    print(f"Duplicate Rows Removed: {summary_report['duplicate_rows_removed']}")
    
    if summary_report['columns_converted']:
        print(f"\nColumns Converted:")
        for col, conversion in summary_report['columns_converted'].items():
            print(f"  - {col}: {conversion['from_type']} → {conversion['to_type']} ({conversion['conversion_type']})")
    
    print(f"\nOperations Performed:")
    for i, op in enumerate(summary_report['operations_performed'], 1):
        print(f"  {i}. {op}")
    
    stats = summary_report['summary_statistics']
    print(f"\nQuality Metrics:")
    print(f"  - Data Quality Score: {stats['data_quality_score']}")
    print(f"  - Final Missing Values: {stats['missing_values_final']}")
    
    print("=" * 50)
