import pandas as pd
import numpy as np
from data_profiler import profile_dataframe


def create_test_datasets():
    """Create various test datasets."""
    
    # Dataset 1: Mixed types with issues
    df1 = pd.DataFrame({
        'id': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        'name': ['Alice', 'Bob', 'Charlie', 'Alice', 'Bob', 'David', 'Eve', 'Frank', 'Alice', 'Bob'],
        'age': [25, 30, 35, 28, 32, 45, 22, 38, 29, 100],
        'salary': [50000, 60000, 75000, 55000, 62000, 90000, 48000, 70000, 58000, 150000],
        'email': ['a@email.com', 'b@email.com', 'c@email.com', None, 'b@email.com', 
                  'd@email.com', 'e@email.com', 'f@email.com', None, 'b@email.com'],
        'single_value': ['constant'] * 10,
        'high_cardinality': [f'unique_{i}' for i in range(10)],
        'with_outliers': [10, 12, 11, 13, 9, 14, 8, 15, 11, 100]
    })
    
    # Dataset 2: Numeric heavy with missing values
    np.random.seed(42)
    df2 = pd.DataFrame({
        'normal_dist': np.random.normal(50, 10, 100),
        'skewed_dist': np.random.exponential(2, 100),
        'uniform_dist': np.random.uniform(0, 100, 100),
        'with_nulls': np.random.normal(30, 5, 100),
        'int_column': np.random.randint(1, 100, 100),
        'float_column': np.random.random(100) * 1000
    })
    df2.loc[10:15, 'with_nulls'] = np.nan
    df2.loc[20:25, 'float_column'] = np.nan
    
    # Dataset 3: String heavy with patterns
    df3 = pd.DataFrame({
        'product_codes': [f'PROD-{i:04d}' for i in range(50)],
        'user_ids': [f'USER_{chr(65 + i % 26)}{i:03d}' for i in range(50)],
        'emails': [f'user{i}@example.com' for i in range(50)],
        'phone_numbers': [f'555-{i:03d}-{np.random.randint(1000, 9999)}' for i in range(50)],
        'addresses': [f'{i} Main St, City {i % 10}, ST {i:05d}' for i in range(50)],
        'categories': np.random.choice(['A', 'B', 'C', None], 50),
        'descriptions': [f'Product description {i} with features' for i in range(50)]
    })
    
    # Dataset 4: Edge cases
    df4 = pd.DataFrame({
        'all_null': [None] * 20,
        'empty_strings': [''] * 20,
        'mixed_types': [1, 'two', 3.0, 'four', 5, None, 'seven', 8, 'nine', 10] * 2,
        'single_row_unique': list(range(20)),
        'duplicates_only': ['same'] * 20
    })
    
    return [df1, df2, df3, df4]


def test_profiler():
    """Test the profiler with different datasets."""
    
    datasets = create_test_datasets()
    dataset_names = ['Mixed Types with Issues', 'Numeric Heavy', 'String Heavy', 'Edge Cases']
    
    for i, (df, name) in enumerate(zip(datasets, dataset_names), 1):
        print(f"\n{'='*80}")
        print(f"TEST DATASET {i}: {name}")
        print(f"{'='*80}")
        
        try:
            profile = profile_dataframe(df, print_summary=True)
            
            # Test returned structure
            assert 'overview' in profile
            assert 'columns' in profile
            assert 'issues' in profile
            assert len(profile['columns']) == len(df.columns)
            
            print(f"✅ Profile generated successfully for {name}")
            print(f"   Shape: {profile['overview']['shape']}")
            print(f"   Issues found: {len(profile['issues'])}")
            
        except Exception as e:
            print(f"❌ Error profiling {name}: {e}")
        
        print("\n" + "-"*80)


if __name__ == "__main__":
    test_profiler()
