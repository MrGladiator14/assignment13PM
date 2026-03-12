import pandas as pd
import numpy as np
from scipy import stats
from collections import Counter
import re


def profile_dataframe(df, print_summary=True):
    """
    Generate comprehensive profile for any DataFrame.
    
    Args:
        df (pd.DataFrame): Input DataFrame to profile
        print_summary (bool): Whether to print formatted summary
        
    Returns:
        dict: Nested dictionary containing complete profile
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")
    
    profile = {
        'overview': {
            'shape': df.shape,
            'total_rows': len(df),
            'total_columns': len(df),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2
        },
        'columns': {},
        'issues': []
    }
    
    for column in df.columns:
        col_profile = _profile_column(df[column])
        profile['columns'][column] = col_profile
        
        column_issues = _identify_column_issues(df[column], col_profile)
        if column_issues:
            profile['issues'].extend([f"{column}: {issue}" for issue in column_issues])
    
    if print_summary:
        _print_profile_summary(profile)
    
    return profile


def _profile_column(series):
    """Profile individual column."""
    profile = {
        'dtype': str(series.dtype),
        'unique_count': series.nunique(),
        'null_count': series.isnull().sum(),
        'null_percentage': (series.isnull().sum() / len(series)) * 100,
        'top_values': series.value_counts().head(5).to_dict()
    }
    
    if pd.api.types.is_numeric_dtype(series):
        numeric_stats = _get_numeric_stats(series)
        profile.update(numeric_stats)
    elif pd.api.types.is_string_dtype(series) or series.dtype == 'object':
        string_stats = _get_string_stats(series)
        profile.update(string_stats)
    
    return profile


def _get_numeric_stats(series):
    """Get statistics for numeric columns."""
    non_null_series = series.dropna()
    
    if len(non_null_series) == 0:
        return {}
    
    stats_dict = {
        'min': non_null_series.min(),
        'max': non_null_series.max(),
        'mean': non_null_series.mean(),
        'median': non_null_series.median(),
        'std': non_null_series.std(),
        'skewness': stats.skew(non_null_series)
    }
    
    return stats_dict


def _get_string_stats(series):
    """Get statistics for string columns."""
    non_null_series = series.dropna().astype(str)
    
    if len(non_null_series) == 0:
        return {}
    
    lengths = non_null_series.str.len()
    
    string_stats = {
        'avg_length': lengths.mean(),
        'min_length': lengths.min(),
        'max_length': lengths.max(),
        'common_patterns': _extract_common_patterns(non_null_series)
    }
    
    return string_stats


def _extract_common_patterns(series):
    """Extract common patterns from string data."""
    patterns = Counter()
    
    for value in series.head(1000):
        if pd.isna(value) or value == '':
            continue
            
        pattern = re.sub(r'[0-9]', 'N', str(value))
        pattern = re.sub(r'[a-zA-Z]', 'A', pattern)
        pattern = re.sub(r'[^AaN\s]', 'S', pattern)
        
        patterns[pattern] += 1
    
    return dict(patterns.most_common(3))


def _identify_column_issues(series, profile):
    """Identify potential issues in a column."""
    issues = []
    
    if profile['unique_count'] == 1:
        issues.append("single-value column")
    
    if profile['null_percentage'] > 50:
        issues.append(f"high null percentage ({profile['null_percentage']:.1f}%)")
    
    if pd.api.types.is_string_dtype(series) or series.dtype == 'object':
        if profile['unique_count'] > len(series) * 0.8:
            issues.append("high cardinality strings")
    
    if pd.api.types.is_numeric_dtype(series) and 'std' in profile:
        non_null_series = series.dropna()
        if len(non_null_series) > 0:
            z_scores = np.abs(stats.zscore(non_null_series))
            outliers = (z_scores > 3).sum()
            if outliers > 0:
                issues.append(f"suspicious outliers ({outliers} values > 3 std)")
    
    return issues


def _print_profile_summary(profile):
    """Print formatted summary of the profile."""
    print("\n" + "="*60)
    print("DATAFRAME PROFILE SUMMARY")
    print("="*60)
    
    overview = profile['overview']
    print(f"Shape: {overview['shape']}")
    print(f"Memory Usage: {overview['memory_usage_mb']:.2f} MB")
    
    print(f"\n{'Column':<20} {'Type':<10} {'Unique':<8} {'Null%':<8} {'Issues':<20}")
    print("-" * 70)
    
    for col_name, col_profile in profile['columns'].items():
        dtype_short = col_profile['dtype'].replace('object', 'str')[:8]
        null_pct = f"{col_profile['null_percentage']:.1f}%"
        
        col_issues = [issue.split(': ')[1] for issue in profile['issues'] if issue.startswith(f"{col_name}: ")]
        issues_str = ', '.join(col_issues[:2]) if col_issues else ""
        if len(col_issues) > 2:
            issues_str += "..."
        
        print(f"{col_name[:18]:<20} {dtype_short:<10} {col_profile['unique_count']:<8} {null_pct:<8} {issues_str[:18]:<20}")
    
    if profile['issues']:
        print(f"\n{'ISSUES DETECTED':^60}")
        print("-" * 60)
        for issue in profile['issues'][:10]:
            print(f"• {issue}")
        if len(profile['issues']) > 10:
            print(f"• ... and {len(profile['issues']) - 10} more issues")
    
    print("="*60 + "\n")
