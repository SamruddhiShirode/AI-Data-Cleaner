"""Simple CLI wrapper to clean a file and produce a report"""
import argparse, pandas as pd
from cleaner import infer_and_fix_types, remove_outliers, handle_missing, summarize_actions, detect_drift_numeric, detect_drift_categorical
from reporter import make_report_html

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True, help='input CSV/Parquet')
    p.add_argument('--reference', required=False, help='reference file for drift detection')
    p.add_argument('--output', required=True, help='output report path (HTML)')
    p.add_argument('--outliers', choices=['iqr','zscore'], default='iqr')
    p.add_argument('--missing', choices=['auto','drop','constant'], default='auto')
    args = p.parse_args()

    if args.input.endswith('.parquet'):
        df = pd.read_parquet(args.input)
    else:
        df = pd.read_csv(args.input)

    df = infer_and_fix_types(df)
    cleaned, removed = remove_outliers(df, method=args.outliers)
    cleaned = handle_missing(cleaned, strategy=args.missing)
    summary = summarize_actions(df, cleaned, removed)

    drift_results = {}
    if args.reference:
        if args.reference.endswith('.parquet'):
            ref = pd.read_parquet(args.reference)
        else:
            ref = pd.read_csv(args.reference)
        # simple: compare numeric and categorical columns that exist in both
        for col in set(ref.columns).intersection(cleaned.columns):
            if pd.api.types.is_numeric_dtype(ref[col]):
                drift_results[col] = detect_drift_numeric(ref[col], cleaned[col])
            else:
                drift_results[col] = detect_drift_categorical(ref[col], cleaned[col])

    out = make_report_html(summary, drift_results, args.output)
    print('Report written to', out)

if __name__ == '__main__':
    main()
