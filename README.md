# AI-Based Data Cleaner (Automatic ETL Cleaner)

## What it does
Given any tabular dataset (CSV/Parquet), this tool will:
- infer and fix column types
- handle missing values with configurable strategies
- detect and remove outliers (IQR & z-score methods)
- detect data drift between a reference dataset and a new dataset
- produce a HTML/Markdown report summarizing cleaning actions and drift tests

## Included files
- `cleaner.py` - core library with functions to clean a pandas DataFrame
- `reporter.py` - functions to generate a Markdown/HTML report
- `cli.py` - command-line interface to run cleaning and generate report
- `example_usage.py` - example program showing how to use the library
- `requirements.txt` - pip dependencies
- `LICENSE` - MIT license
- `sample_data.csv` - small synthetic CSV for quick testing

## Quick start
1. Create a virtualenv and install requirements:
   ```bash
   python -m venv venv
   source venv/bin/activate       # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Run the CLI on a CSV and produce a report:
   ```bash
   python cli.py --input sample_data.csv --output report.html --reference sample_data.csv
   ```
3. To push to GitHub:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: AI-Based Data Cleaner"
   # create a repo on GitHub and follow instructions to push (or use gh cli)
   ```

## Notes
- This is a starting, extendable toolkit. For production, consider adding:
  - schema config files (YAML) to define column expectations
  - integration tests and CI (GitHub Actions)
  - packaging as pip installable module
  - richer ML-based imputers (e.g., IterativeImputer) or deep-learning imputers
