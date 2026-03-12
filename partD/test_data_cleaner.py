import pandas as pd
import numpy as np
from data_cleaner import clean_dataframe, print_cleaning_summary


def create_test_data():
    """Create a test DataFrame with various data quality issues."""
    
    data = {
        'id': [1, 2, 3, 4, 5, 5, 6],  # Duplicate row (id=5)
        'name': ['  John  ', 'Mary', 'N/A', '', 'None', '  Mary  ', 'Bob'],
        'age': ['25', '30', 'null', '35', '28', '30', '40'],  # Strings that should be numeric
        'salary': ['$50,000', '60,000', 'N/A', '75,000', '55,000', '60,000', '80,000'],  # Currency format
        'join_date': ['2020-01-15', '2019/03/20', 'null', '2021-06-10', '2020-12-01', '2019/03/20', '2018-08-15'],
        'score': ['85.5', '92.0', 'N/A', '78.5', '88.0', '92.0', '95.5'],
        'active': ['TRUE', 'False', 'null', 'True', 'TRUE', 'False', 'True'],
        'notes': ['  Good employee  ', '  Excellent performance  ', 'None', '  Needs training  ', '  Reliable  ', '  Excellent performance  ', '  Team player  ']
    }
    
    return pd.DataFrame(data)


def test_clean_dataframe():
    """Test the clean_dataframe function with sample data."""
    
    print("Testing clean_dataframe function...")
    print("=" * 60)
    
    # Create test data
    original_df = create_test_data()
    print("Original DataFrame:")
    print(original_df)
    print(f"\nOriginal DataFrame Info:")
    print(original_df.info())
    print(f"\nOriginal Data Types:\n{original_df.dtypes}")
    
    # Clean the data
    cleaned_df, summary_report = clean_dataframe(original_df)
    
    print("\n" + "=" * 60)
    print("Cleaned DataFrame:")
    print(cleaned_df)
    print(f"\nCleaned DataFrame Info:")
    print(cleaned_df.info())
    print(f"\nCleaned Data Types:\n{cleaned_df.dtypes}")
    
    # Print detailed summary
    print_cleaning_summary(summary_report)
    
    # Validation tests
    print("\n" + "=" * 60)
    print("VALIDATION TESTS:")
    print("=" * 60)
    
    # Test 1: Missing value standardization
    print("\n1. Missing Value Standardization:")
    missing_patterns = ['N/A', '', 'null', 'None']
    for pattern in missing_patterns:
        count = (original_df.astype(str) == pattern).sum().sum()
        print(f"   - Found {count} instances of '{pattern}' in original data")
    
    # Test 2: Type conversions
    print("\n2. Type Conversions:")
    for col, conversion in summary_report['columns_converted'].items():
        print(f"   - {col}: {conversion['from_type']} → {conversion['to_type']} ({conversion['conversion_type']})")
    
    # Test 3: Text normalization
    print("\n3. Text Normalization:")
    text_cols = cleaned_df.select_dtypes(include=['object', 'string']).columns
    for col in text_cols:
        if col in original_df.columns:
            # Check if values are lowercase and stripped
            sample_original = original_df[col].dropna().iloc[0] if not original_df[col].dropna().empty else None
            sample_cleaned = cleaned_df[col].dropna().iloc[0] if not cleaned_df[col].dropna().empty else None
            if sample_original is not None and sample_cleaned is not None:
                print(f"   - {col}: '{sample_original}' → '{sample_cleaned}'")
    
    # Test 4: Deduplication
    print(f"\n4. Deduplication:")
    print(f"   - Original rows: {len(original_df)}")
    print(f"   - Cleaned rows: {len(cleaned_df)}")
    print(f"   - Duplicates removed: {summary_report['duplicate_rows_removed']}")
    
    return cleaned_df, summary_report


def test_edge_cases():
    """Test edge cases and error handling."""
    
    print("\n" + "=" * 60)
    print("TESTING EDGE CASES:")
    print("=" * 60)
    
    # Test 1: Empty DataFrame
    print("\n1. Empty DataFrame:")
    empty_df = pd.DataFrame()
    try:
        cleaned, summary = clean_dataframe(empty_df)
        print(f"   ✓ Handled empty DataFrame: {summary['original_shape']} → {summary['final_shape']}")
    except Exception as e:
        print(f"   ✗ Error with empty DataFrame: {e}")
    
    # Test 2: DataFrame with all null values
    print("\n2. All Null DataFrame:")
    all_null_df = pd.DataFrame({
        'col1': [None, np.nan, 'N/A', ''],
        'col2': ['null', None, 'None', 'N/A']
    })
    try:
        cleaned, summary = clean_dataframe(all_null_df)
        print(f"   ✓ Handled all-null DataFrame: {summary['missing_values_handled']} missing values standardized")
    except Exception as e:
        print(f"   ✗ Error with all-null DataFrame: {e}")
    
    # Test 3: DataFrame with numeric columns only
    print("\n3. Numeric Only DataFrame:")
    numeric_df = pd.DataFrame({
        'int_col': [1, 2, 3, 4, 5],
        'float_col': [1.1, 2.2, 3.3, 4.4, 5.5]
    })
    try:
        cleaned, summary = clean_dataframe(numeric_df)
        print(f"   ✓ Handled numeric-only DataFrame: {summary['final_shape']}")
    except Exception as e:
        print(f"   ✗ Error with numeric-only DataFrame: {e}")


if __name__ == "__main__":
    # Run main test
    cleaned_df, summary = test_clean_dataframe()
    
    # Run edge case tests
    test_edge_cases()
    
    print("\n" + "=" * 60)
    print("TESTING COMPLETED")
    print("=" * 60)
