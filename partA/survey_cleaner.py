import pandas as pd
import numpy as np
import json
from typing import Dict, Any
import warnings
warnings.filterwarnings('ignore')


def generate_synthetic_survey_data() -> pd.DataFrame:
    """Generate synthetic survey data with quality issues."""
    np.random.seed(42)
    
    n_rows = 50
    data = {
        'customer_id': range(1, n_rows + 1),
        'age': np.random.randint(18, 80, n_rows),
        'satisfaction_score': np.random.randint(1, 6, n_rows),
        'would_recommend': np.random.choice(['Yes', 'No'], n_rows),
        'service_quality': np.random.choice(['Excellent', 'Good', 'Fair', 'Poor'], n_rows),
        'response_time_days': np.random.uniform(0.5, 10.0, n_rows).round(1),
        'monthly_spend': np.random.uniform(50, 500, n_rows).round(2),
        'feedback_comments': ['Good service'] * n_rows
    }
    
    df = pd.DataFrame(data)
    
    # Add nulls
    null_indices = np.random.choice(df.index, 15, replace=False)
    for i in null_indices[:5]:
        df.loc[i, 'age'] = np.nan
    for i in null_indices[5:10]:
        df.loc[i, 'satisfaction_score'] = None
    for i in null_indices[10:]:
        df.loc[i, 'feedback_comments'] = ""
    
    # Add duplicates
    duplicate_rows = df.sample(5).copy()
    df = pd.concat([df, duplicate_rows], ignore_index=True)
    
    # Add dtype mismatches (convert to object type first)
    df['age'] = df['age'].astype(object)
    df['response_time_days'] = df['response_time_days'].astype(object)
    
    valid_age_indices = [i for i in df.index if pd.notna(df.loc[i, 'age'])]
    str_indices = np.random.choice(valid_age_indices, min(4, len(valid_age_indices)), replace=False)
    for i in str_indices:
        df.at[i, 'age'] = str(int(df.at[i, 'age']))
    
    valid_time_indices = [i for i in df.index if pd.notna(df.loc[i, 'response_time_days'])]
    str_indices_2 = np.random.choice(valid_time_indices, min(4, len(valid_time_indices)), replace=False)
    for i in str_indices_2:
        df.at[i, 'response_time_days'] = str(df.at[i, 'response_time_days'])
    
    # Add inconsistent casing
    case_indices = np.random.choice(df.index, 10, replace=False)
    for i in case_indices[:5]:
        df.loc[i, 'would_recommend'] = df.loc[i, 'would_recommend'].upper()
    for i in case_indices[5:]:
        df.loc[i, 'would_recommend'] = df.loc[i, 'would_recommend'].lower()
    
    # Add whitespace
    space_indices = np.random.choice(df.index, 8, replace=False)
    for i in space_indices[:4]:
        df.loc[i, 'service_quality'] = "  " + df.loc[i, 'service_quality']
    for i in space_indices[4:]:
        df.loc[i, 'feedback_comments'] = df.loc[i, 'feedback_comments'] + "  "
    
    # Add invalid outliers
    df.loc[0, 'age'] = -5
    df.loc[1, 'age'] = 200
    df.loc[2, 'satisfaction_score'] = 10
    df.loc[3, 'satisfaction_score'] = 0
    
    # Add hidden markers (convert to object type first)
    df['monthly_spend'] = df['monthly_spend'].astype(object)
    marker_indices = np.random.choice(df.index, 6, replace=False)
    for i in marker_indices[:3]:
        df.loc[i, 'monthly_spend'] = "N/A"
    for i in marker_indices[3:]:
        df.loc[i, 'feedback_comments'] = "unknown"
    
    return df

def detect_issues(df: pd.DataFrame) -> Dict[str, Any]:
    """Diagnose data quality issues."""
    report = {
        'total_rows': len(df),
        'total_missing': 0,
        'missing_per_column': {},
        'duplicate_count': 0,
        'wrong_types': {},
        'invalid_values': {}
    }
    
    # Missing values analysis
    hidden_markers = ['N/A', 'unknown', 'n/a', 'NULL', 'null', 'None']
    missing_mask = df.isnull()
    
    # Check for hidden markers
    for col in df.columns:
        if df[col].dtype == 'object':
            for marker in hidden_markers:
                missing_mask[col] = missing_mask[col] | df[col].astype(str).str.strip().str.lower().eq(marker.lower())
    
    report['missing_per_column'] = missing_mask.sum().to_dict()
    report['total_missing'] = missing_mask.sum().sum()
    report['duplicate_count'] = df.duplicated().sum()
    
    # Wrong types analysis
    expected_types = {
        'customer_id': 'int64',
        'age': 'int64',
        'satisfaction_score': 'int64',
        'would_recommend': 'object',
        'service_quality': 'object',
        'response_time_days': 'float64',
        'monthly_spend': 'float64',
        'feedback_comments': 'object'
    }
    
    for col, expected_type in expected_types.items():
        if col in df.columns:
            actual_type = str(df[col].dtype)
            if actual_type != expected_type:
                report['wrong_types'][col] = {'actual': actual_type, 'expected': expected_type}
    
    # Invalid values for numerical columns
    numerical_bounds = {
        'age': {'min': 0, 'max': 120},
        'satisfaction_score': {'min': 1, 'max': 5},
        'response_time_days': {'min': 0, 'max': 365},
        'monthly_spend': {'min': 0, 'max': 10000}
    }
    
    for col, bounds in numerical_bounds.items():
        if col in df.columns:
            try:
                numeric_col = pd.to_numeric(df[col], errors='coerce')
                invalid_low = (numeric_col < bounds['min']).sum()
                invalid_high = (numeric_col > bounds['max']).sum()
                if invalid_low > 0 or invalid_high > 0:
                    report['invalid_values'][col] = {
                        'below_min': int(invalid_low),
                        'above_max': int(invalid_high)
                    }
            except:
                pass
    
    return report

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the survey data."""
    df_clean = df.copy()
    
    # Replace hidden NaN markers
    hidden_markers = ['N/A', 'unknown', 'n/a', 'NULL', 'null', 'None', '']
    for col in df_clean.columns:
        if df_clean[col].dtype == 'object':
            df_clean[col] = df_clean[col].astype(str).replace(hidden_markers, np.nan)
    
    # Type casting
    numerical_cols = ['age', 'satisfaction_score', 'response_time_days', 'monthly_spend']
    for col in numerical_cols:
        if col in df_clean.columns:
            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
    
    # Text normalization
    text_cols = ['would_recommend', 'service_quality', 'feedback_comments']
    for col in text_cols:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].astype(str).str.strip()
            if col == 'would_recommend':
                df_clean[col] = df_clean[col].str.title()
    
    # Imputation with justified strategies
    # Age: median (robust to outliers)
    if 'age' in df_clean.columns:
        df_clean['age'].fillna(df_clean['age'].median(), inplace=True)
    
    # Satisfaction score: mode (most common rating)
    if 'satisfaction_score' in df_clean.columns:
        mode_score = df_clean['satisfaction_score'].mode()
        if len(mode_score) > 0:
            df_clean['satisfaction_score'].fillna(mode_score[0], inplace=True)
    
    # Response time: median (skewed data)
    if 'response_time_days' in df_clean.columns:
        df_clean['response_time_days'].fillna(df_clean['response_time_days'].median(), inplace=True)
    
    # Monthly spend: median (skewed financial data)
    if 'monthly_spend' in df_clean.columns:
        df_clean['monthly_spend'].fillna(df_clean['monthly_spend'].median(), inplace=True)
    
    # Categorical columns: mode
    for col in ['would_recommend', 'service_quality']:
        if col in df_clean.columns:
            mode_val = df_clean[col].mode()
            if len(mode_val) > 0 and mode_val[0] != 'nan':
                df_clean[col].fillna(mode_val[0], inplace=True)
    
    # Feedback comments: generic placeholder
    if 'feedback_comments' in df_clean.columns:
        df_clean['feedback_comments'].fillna('No comment provided', inplace=True)
    
    # Fix invalid outliers
    if 'age' in df_clean.columns:
        df_clean['age'] = df_clean['age'].clip(0, 120)
    
    if 'satisfaction_score' in df_clean.columns:
        df_clean['satisfaction_score'] = df_clean['satisfaction_score'].clip(1, 5)
    
    if 'response_time_days' in df_clean.columns:
        df_clean['response_time_days'] = df_clean['response_time_days'].clip(0, 365)
    
    if 'monthly_spend' in df_clean.columns:
        df_clean['monthly_spend'] = df_clean['monthly_spend'].clip(0, 10000)
    
    # Remove duplicates and unfixable rows
    df_clean.drop_duplicates(inplace=True)
    if 'customer_id' in df_clean.columns:
        df_clean = df_clean.dropna(how='all', subset=[col for col in df_clean.columns if col != 'customer_id'])
    
    return df_clean

def generate_comparison_report(original_df: pd.DataFrame, cleaned_df: pd.DataFrame,
                             original_report: Dict[str, Any]) -> None:
    """Generate comparison report."""
    print("\n" + "=" * 60)
    print("DATA CLEANING COMPARISON REPORT")
    print("=" * 60)
    
    print(f"\n{'Metric':<25} {'Before':<15} {'After':<15} {'Change':<15}")
    print("-" * 70)
    
    # Row counts
    original_rows = len(original_df)
    cleaned_rows = len(cleaned_df)
    row_change = cleaned_rows - original_rows
    print(f"{'Total Rows':<25} {original_rows:<15} {cleaned_rows:<15} {row_change:+d}")
    
    # Missing values
    original_missing = original_report['total_missing']
    cleaned_missing = cleaned_df.isnull().sum().sum()
    missing_change = cleaned_missing - original_missing
    print(f"{'Total Missing Values':<25} {original_missing:<15} {cleaned_missing:<15} {missing_change:+d}")
    
    # Duplicate count
    original_duplicates = original_report['duplicate_count']
    cleaned_duplicates = cleaned_df.duplicated().sum()
    dup_change = cleaned_duplicates - original_duplicates
    print(f"{'Duplicate Rows':<25} {original_duplicates:<15} {cleaned_duplicates:<15} {dup_change:+d}")
    
    # Memory usage
    original_memory = original_df.memory_usage(deep=True).sum() / 1024
    cleaned_memory = cleaned_df.memory_usage(deep=True).sum() / 1024
    memory_change = cleaned_memory - original_memory
    print(f"{'Memory Usage (KB)':<25} {original_memory:<15.1f} {cleaned_memory:<15.1f} {memory_change:+.1f}")
    
    # Data types
    print(f"\n{'Data Type Changes':<25}")
    if original_report['wrong_types']:
        for col, types in original_report['wrong_types'].items():
            if col in cleaned_df.columns:
                new_type = str(cleaned_df[col].dtype)
                print(f"  {col}: {types['actual']} -> {new_type}")
    else:
        print("  No type corrections needed")
    
    # Invalid values
    print(f"\n{'Invalid Values Fixed':<25}")
    if original_report['invalid_values']:
        for col, invalids in original_report['invalid_values'].items():
            total_invalid = invalids['below_min'] + invalids['above_max']
            print(f"  {col}: {total_invalid} values")
    else:
        print("  No invalid values found")
    
    print("\n" + "=" * 60)

def main():
    """Main execution pipeline."""
    print("Generating synthetic survey data...")
    df = generate_synthetic_survey_data()
    df.to_csv('survey_results.csv', index=False)
    print(f"Generated {len(df)} rows saved to 'survey_results.csv'")
    
    print("\nDetecting issues...")
    quality_report = detect_issues(df)
    print(f"Found: {quality_report['total_missing']} missing, {quality_report['duplicate_count']} duplicates")
    
    print("\nCleaning data...")
    cleaned_df = clean_data(df)
    cleaned_df.to_csv('cleaned_survey.csv', index=False)
    print(f"Cleaned {len(cleaned_df)} rows saved to 'cleaned_survey.csv'")
    
    # Save diagnostic report
    with open('data_quality_report.json', 'w') as f:
        json.dump(quality_report, f, indent=2, default=str)
    print("Diagnostic report saved to 'data_quality_report.json'")
    
    # Generate comparison report
    generate_comparison_report(df, cleaned_df, quality_report)

if __name__ == "__main__":
    main()
