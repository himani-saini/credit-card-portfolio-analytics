"""Load the CSVs into DuckDB and run every query in sql/analysis_queries.sql.
Each result is printed and saved to outputs/sql_results/<query name>.csv
"""
import re
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "sql_results"
OUT.mkdir(parents=True, exist_ok=True)

con = duckdb.connect(str(ROOT / "data" / "card_portfolio.duckdb"))
for t in ["customers", "transactions", "monthly_statements"]:
    con.execute(f"CREATE OR REPLACE TABLE {t} AS SELECT * FROM read_csv_auto('{ROOT / 'data' / (t + '.csv')}')")

sql = (ROOT / "sql" / "analysis_queries.sql").read_text()
blocks = re.split(r"^-- name: (\w+)\s*$", sql, flags=re.M)[1:]
for name, body in zip(blocks[::2], blocks[1::2]):
    df = con.execute(body).df()
    df.to_csv(OUT / f"{name}.csv", index=False)
    print(f"\n=== {name} ===\n{df.to_string(index=False, max_rows=30)}")
