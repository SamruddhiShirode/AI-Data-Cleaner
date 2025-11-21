"""AI-Based Data Cleaner - core functions"""
import pandas as pd
import numpy as np
from scipy import stats

def infer_and_fix_types(df: pd.DataFrame, sample_size=10000):
    """Try to infer better dtypes and coerce columns sensibly."""
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]):
            # try datetime
            try:
                coerced = pd.to_datetime(df[col], errors='raise', infer_datetime_format=True)
                df[col] = coerced
                continue
            except Exception:
                pass
            # try numeric
            try:
                coerced = pd.to_numeric(df[col], errors='raise')
                df[col] = coerced
                continue
            except Exception:
                pass
        # numeric that are floats but actually integers
        if pd.api.types.is_float_dtype(df[col]):
            if df[col].dropna().apply(float.is_integer).all():
                df[col] = df[col].astype('Int64')
    return df

def detect_outliers_iqr(series: pd.Series, k=1.5):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - k*iqr
    upper = q3 + k*iqr
    return (series < lower) | (series > upper)

def remove_outliers(df: pd.DataFrame, numeric_cols=None, method='iqr', z_thresh=4.0):
    df = df.copy()
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    mask = pd.Series(False, index=df.index)
    for c in numeric_cols:
        s = df[c].dropna()
        if method == 'iqr':
            o = detect_outliers_iqr(s)
            mask |= o.reindex(df.index, fill_value=False)
        elif method == 'zscore':
            z = np.abs(stats.zscore(s))
            o = pd.Series(z > z_thresh, index=s.index)
            mask |= o.reindex(df.index, fill_value=False)
    cleaned = df.loc[~mask].reset_index(drop=True)
    removed = df.loc[mask].reset_index(drop=True)
    return cleaned, removed

def handle_missing(df: pd.DataFrame, strategy='auto', fill_value=None):
    """Handle missing values with strategies:
    - 'auto': numeric -> median, categorical -> mode, datetime -> forward-fill then mode
    - 'drop': drop rows with any missing
    - 'constant': fill with fill_value (must be provided)
    - dict column->strategy supported
    """
    df = df.copy()
    if strategy == 'drop':
        return df.dropna().reset_index(drop=True)
    if strategy == 'constant':
        if fill_value is None:
            raise ValueError('fill_value required for constant strategy')
        return df.fillna(fill_value)
    if isinstance(strategy, dict):
        for col, strat in strategy.items():
            if strat == 'median':
                df[col] = df[col].fillna(df[col].median())
            elif strat == 'mode':
                df[col] = df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else df[col])
            elif strat == 'ffill':
                df[col] = df[col].fillna(method='ffill').fillna(df[col].mode().iloc[0] if not df[col].mode().empty else df[col])
        return df
    # auto
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].fillna(method='ffill').fillna(df[col].mode().iloc[0] if not df[col].mode().empty else pd.NaT)
        else:
            # categorical/object
            if not df[col].mode().empty:
                df[col] = df[col].fillna(df[col].mode().iloc[0])
            else:
                df[col] = df[col].fillna('missing')
    return df

def summarize_actions(initial_df, cleaned_df, removed_outliers_df):
    return {
        'initial_rows': len(initial_df),
        'after_clean_rows': len(cleaned_df),
        'removed_outlier_rows': len(removed_outliers_df),
        'columns': list(cleaned_df.columns),
        'dtypes': cleaned_df.dtypes.astype(str).to_dict()
    }

def detect_drift_numeric(ref_series, new_series, alpha=0.01):
    # two-sample Kolmogorov-Smirnov test (non-parametric)
    ref = ref_series.dropna()
    new = new_series.dropna()
    if len(ref) < 10 or len(new) < 10:
        return {'drift': False, 'reason': 'not-enough-data'}
    stat, p = stats.ks_2samp(ref, new)
    return {'drift': p < alpha, 'pvalue': float(p), 'statistic': float(stat)}

def detect_drift_categorical(ref_series, new_series, alpha=0.01):
    # simple chi-square on value counts
    ref = ref_series.fillna('__missing__').astype(str)
    new = new_series.fillna('__missing__').astype(str)
    ref_counts = ref.value_counts()
    new_counts = new.value_counts()
    # align indices
    all_index = sorted(set(ref_counts.index) | set(new_counts.index))
    r = ref_counts.reindex(all_index, fill_value=0).values
    n = new_counts.reindex(all_index, fill_value=0).values
    # if total counts too small, skip
    if r.sum() < 10 or n.sum() < 10:
        return {'drift': False, 'reason': 'not-enough-data'}
    from scipy.stats import chisquare
    # scale to expected = ref proportion * new_total
    exp = r / r.sum() * n.sum()
    # add small epsilon to avoid zeros
    chi, p = chisquare(f_obs=n, f_exp=exp + 1e-9)
    return {'drift': p < alpha, 'pvalue': float(p), 'statistic': float(chi)}
