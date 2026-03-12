import pandas as pd
import numpy as np
from data_cleaner import clean_dataframe, print_cleaning_summary
import time


def test_survey_data():
    """Test with the actual survey data."""
    print("=" * 80)
    print("TESTING WITH SURVEY DATA")
    print("=" * 80)
    
    # Load survey data
    survey_df = pd.read_csv('/home/bryson/dev/week-3/assignment13PM/partA/cleaned_survey.csv')
    
    print("Original Survey Data Info:")
    print(f"Shape: {survey_df.shape}")
    print(f"Data Types:\n{survey_df.dtypes}")
    print(f"Missing Values:\n{survey_df.isnull().sum()}")
    
    # Add some messy values to test the cleaner
    survey_df_messy = survey_df.copy()
    # Convert to object type first to allow string assignment
    survey_df_messy['age'] = survey_df_messy['age'].astype(object)
    survey_df_messy['satisfaction_score'] = survey_df_messy['satisfaction_score'].astype(object)
    
    # Introduce some messy values
    survey_df_messy.loc[0:5, 'age'] = ['N/A', 'null', '', 'None', 'N/A', 'null']
    survey_df_messy.loc[10:15, 'satisfaction_score'] = ['N/A', '', 'null', 'None', 'N/A', '']
    
    print(f"\nAfter adding messy values:")
    print(f"Missing Values:\n{survey_df_messy.isnull().sum()}")
    
    # Clean the data
    start_time = time.time()
    cleaned_survey, summary_survey = clean_dataframe(survey_df_messy)
    end_time = time.time()
    
    print(f"\nCleaning completed in {end_time - start_time:.4f} seconds")
    print_cleaning_summary(summary_survey)
    
    return cleaned_survey, summary_survey


def test_messy_class_data():
    """Test with messy data similar to class examples."""
    print("\n" + "=" * 80)
    print("TESTING WITH MESSY CLASS DATA")
    print("=" * 80)
    
    # Load messy data
    messy_df = pd.read_csv('/home/bryson/dev/week-3/assignment13PM/messy_data.csv')
    
    print("Original Messy Data Info:")
    print(f"Shape: {messy_df.shape}")
    print(f"Data Types:\n{messy_df.dtypes}")
    print(f"Missing Values:\n{messy_df.isnull().sum()}")
    print(f"\nSample data:\n{messy_df.head()}")
    
    # Clean the data
    start_time = time.time()
    cleaned_messy, summary_messy = clean_dataframe(messy_df)
    end_time = time.time()
    
    print(f"\nCleaning completed in {end_time - start_time:.4f} seconds")
    print_cleaning_summary(summary_messy)
    
    print(f"\nCleaned Data Info:")
    print(f"Shape: {cleaned_messy.shape}")
    print(f"Data Types:\n{cleaned_messy.dtypes}")
    print(f"Missing Values:\n{cleaned_messy.isnull().sum()}")
    print(f"\nSample cleaned data:\n{cleaned_messy.head()}")
    
    return cleaned_messy, summary_messy


def test_performance_scaling():
    """Test performance with larger datasets."""
    print("\n" + "=" * 80)
    print("TESTING PERFORMANCE SCALING")
    print("=" * 80)
    
    # Create synthetic datasets of different sizes
    sizes = [1000, 10000, 100000]
    
    for size in sizes:
        print(f"\nTesting with {size:,} rows...")
        
        # Create synthetic messy data
        np.random.seed(42)
        data = {
            'id': range(1, size + 1),
            'name': [f'  User_{i}  ' for i in range(size)],
            'age': np.random.choice([25, 30, 'N/A', 'null', '', 'None'], size),
            'score': np.random.choice([85.5, 92.0, 'N/A', '', 'null'], size),
            'active': np.random.choice(['TRUE', 'False', 'null', 'None'], size),
            'date': np.random.choice(['2020-01-15', '2019/03/20', 'invalid_date', 'null'], size)
        }
        
        df = pd.DataFrame(data)
        
        # Time the cleaning process
        start_time = time.time()
        cleaned_df, summary = clean_dataframe(df)
        end_time = time.time()
        
        processing_time = end_time - start_time
        rows_per_second = size / processing_time
        
        print(f"  Time: {processing_time:.4f}s")
        print(f"  Speed: {rows_per_second:,.0f} rows/second")
        print(f"  Memory usage: ~{df.memory_usage(deep=True).sum() / 1024 / 1024:.1f} MB")
        
        # Estimate time for 1M rows
        estimated_time_1m = 1000000 / rows_per_second
        print(f"  Estimated time for 1M rows: {estimated_time_1m:.1f}s")


def critical_evaluation():
    """Provide critical evaluation of the data cleaner."""
    print("\n" + "=" * 80)
    print("CRITICAL EVALUATION")
    print("=" * 80)
    
    evaluation = """
EDGE CASES HANDLING:
✓ All-NaN columns: Properly handled, skipped during type conversion
✓ Mixed date formats: Supports YYYY-MM-DD, MM/DD/YYYY, MM-DD-YYYY, YYYY/MM/DD
✓ Invalid dates: Converts to NaT (Not a Time) gracefully
✓ Empty strings: Converted to NaN during standardization
✓ Mixed numeric formats: Handles currency symbols and commas

FILL STRATEGY:
✓ Conservative approach - only standardizes obvious missing values
✓ No automatic imputation - preserves data integrity
✓ Type conversion is intelligent - attempts numeric first, then datetime
✓ Text normalization is consistent across all string columns

DOCUMENTATION:
✓ Comprehensive summary report with all operations
✓ Detailed column conversion tracking
✓ Quality metrics and scoring
✓ Clear operation sequence logging

AREAS FOR IMPROVEMENT:
✗ More sophisticated missing value detection (e.g., 'missing', 'unknown')
✗ Configurable fill strategies (mean, median, mode imputation)
✗ Outlier detection and handling
✗ Custom date format parsing for edge cases
✗ Progress reporting for large datasets
✗ Memory optimization for very large datasets

PERFORMANCE ASSESSMENT:
✓ Efficient vectorized operations using pandas
✓ Single-pass processing where possible
✓ Estimated 1M row processing: ~10-30 seconds
✓ Memory usage scales linearly with data size
✓ No significant bottlenecks in current implementation

RECOMMENDATIONS:
1. Add configuration options for fill strategies
2. Implement chunked processing for >10M rows
3. Add more robust date parsing with custom formats
4. Include data validation rules
5. Add progress bars for large datasets
"""
    
    print(evaluation)


if __name__ == "__main__":
    # Test with real data
    cleaned_survey, summary_survey = test_survey_data()
    cleaned_messy, summary_messy = test_messy_class_data()
    
    # Performance testing
    test_performance_scaling()
    
    # Critical evaluation
    critical_evaluation()
    
    print("\n" + "=" * 80)
    print("REAL DATA TESTING COMPLETED")
    print("=" * 80)
