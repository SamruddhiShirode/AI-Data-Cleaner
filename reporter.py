"""Generate a simple Markdown/HTML report summarizing cleaning steps and drift"""
import datetime, json, os
from jinja2 import Template

TEMPLATE = """
<html><head><meta charset='utf-8'><title>Data Cleaner Report</title></head><body>
<h1>Data Cleaner Report</h1>
<p>Generated: {{ now }}</p>
<h2>Summary</h2>
<ul>
<li>Initial rows: {{ summary.initial_rows }}</li>
<li>Rows after cleaning: {{ summary.after_clean_rows }}</li>
<li>Removed outlier rows: {{ summary.removed_outlier_rows }}</li>
</ul>
<h2>Column dtypes</h2>
<pre>{{ dtypes }}</pre>
<h2>Drift tests</h2>
{% for col, res in drift.items() %}
    <h3>{{ col }}</h3>
    <pre>{{ res }}</pre>
{% endfor %}
</body></html>
"""

def make_report_html(summary: dict, drift_results: dict, out_path: str):
    now = datetime.datetime.utcnow().isoformat() + 'Z'
    t = Template(TEMPLATE)
    html = t.render(now=now, summary=summary, dtypes=json.dumps(summary.get('dtypes', {}), indent=2), drift=drift_results)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(html)
    return out_path
