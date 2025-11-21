import pandas as pd
from cleaner import infer_and_fix_types, remove_outliers, handle_missing, summarize_actions

df = pd.read_csv('sample_data.csv')
print('Raw dtypes:\n', df.dtypes)
df = infer_and_fix_types(df)
print('\nAfter inference dtypes:\n', df.dtypes)
cleaned, removed = remove_outliers(df, method='iqr')
print('\nRemoved outliers rows:\n', removed)
cleaned = handle_missing(cleaned, strategy='auto')
summary = summarize_actions(df, cleaned, removed)
print('\nSummary:', summary)
