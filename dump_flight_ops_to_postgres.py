"""
Dumps all sheets from an Excel workbook (.xlsx / .xls) directly into PostgreSQL.

Usage:
  python dump_flight_ops_to_postgres.py <excel_path> [postgresql://user:password@host:port/database]

If the PostgreSQL DSN is omitted, POSTGRES_URL, DATABASE_URL, or PG_DSN from
the environment (or .env) will be used.
"""

import json
import os
import re
import sys
import pandas as pd

def _normalize_dsn(dsn: str) -> str:
    s = (dsn or "").strip()
    if s.lower().startswith(("postgres://", "postgresql://")) and " " in s:
        return s.replace(" ", "%20")
    return s


try:
    import psycopg

    def _connect(dsn: str):
        return psycopg.connect(_normalize_dsn(dsn))

    _USE_PSYCOPG2 = False
except ImportError:
    import psycopg2
    from psycopg2.extras import execute_values

    def _connect(dsn: str):
        return psycopg2.connect(_normalize_dsn(dsn))

    _USE_PSYCOPG2 = True


def _load_dotenv(env_path: str):
    if not os.path.exists(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k:
                    os.environ.setdefault(k, v)
    except Exception:
        pass


def _quote_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _infer_pg_type(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "BOOLEAN"
    if pd.api.types.is_integer_dtype(series):
        return "BIGINT"
    if pd.api.types.is_float_dtype(series):
        return "DOUBLE PRECISION"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "TIMESTAMP"
    return "TEXT"


def _to_pg_value(val):
    if pd.isna(val):
        return None
    if hasattr(val, "to_pydatetime"):
        return val.to_pydatetime()
    if hasattr(val, "item"):
        return val.item()
    return val


def _infer_table_name_from_key(key: str, fallback: str) -> str:
    m = re.search(r"\bfrom\s+([a-zA-Z_][a-zA-Z0-9_]*)", key, flags=re.IGNORECASE)
    if m:
        return m.group(1)
    cleaned = key.strip()
    if cleaned and len(cleaned) <= 63 and " " not in cleaned:
        return cleaned
    return fallback


def _read_sheets(file_path: str) -> dict[str, pd.DataFrame]:
    ext = os.path.splitext(file_path)[1].lower()
    stem = os.path.splitext(os.path.basename(file_path))[0].strip() or "data"
    if ext == ".csv":
        return {stem: pd.read_csv(file_path)}
    if ext == ".json":
        with open(file_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, list):
            return {stem: pd.DataFrame(payload)}
        if isinstance(payload, dict):
            sheets = {}
            for k, v in payload.items():
                if isinstance(v, list):
                    tname = _infer_table_name_from_key(str(k), stem)
                    sheets[tname] = pd.DataFrame(v)
            if sheets:
                return sheets
            return {stem: pd.DataFrame([payload])}
        raise ValueError("Unsupported JSON structure: expected a list of objects or a dict of lists.")
    xls = pd.ExcelFile(file_path)
    return {sheet: pd.read_excel(xls, sheet_name=sheet) for sheet in xls.sheet_names}


def dump_excel_to_postgres(excel_path: str, dsn: str):
    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"File not found: {excel_path}")

    sheets = _read_sheets(excel_path)
    conn = _connect(dsn)
    summary = []
    try:
        cur = conn.cursor()
        for sheet, df in sheets.items():
            if df.empty and len(df.columns) == 0:
                continue

            # Clean unnamed/duplicate column names
            cols = [str(c).strip() or f"col_{i}" for i, c in enumerate(df.columns)]
            df.columns = cols

            table_ident = _quote_ident(sheet)
            col_defs = [f"{_quote_ident(c)} {_infer_pg_type(df[c])}" for c in cols]

            cur.execute(f"DROP TABLE IF EXISTS {table_ident} CASCADE;")
            cur.execute(f"CREATE TABLE {table_ident} (\n  " + ",\n  ".join(col_defs) + "\n);")

            if not df.empty:
                col_list = ", ".join(_quote_ident(c) for c in cols)
                rows = [
                    tuple(_to_pg_value(v) for v in row)
                    for row in df.itertuples(index=False, name=None)
                ]
                if _USE_PSYCOPG2:
                    execute_values(
                        cur,
                        f"INSERT INTO {table_ident} ({col_list}) VALUES %s",
                        rows,
                        page_size=1000,
                    )
                else:
                    placeholders = ", ".join(["%s"] * len(cols))
                    cur.executemany(
                        f"INSERT INTO {table_ident} ({col_list}) VALUES ({placeholders});",
                        rows,
                    )
            cur.execute(f"SELECT COUNT(*) FROM {table_ident};")
            db_count = cur.fetchone()[0]
            summary.append(f"{sheet} ({db_count} rows in DB)")
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    print(f"Successfully dumped '{os.path.basename(excel_path)}' to PostgreSQL: {', '.join(summary)}")


def main():
    _load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

    if len(sys.argv) < 2:
        print('Usage: python dump_flight_ops_to_postgres.py <excel_path> [postgresql://user:password@host:port/database]')
        sys.exit(1)

    excel_path = sys.argv[1]
    dsn = (
        sys.argv[2]
        if len(sys.argv) > 2
        else os.getenv("POSTGRES_URL") or os.getenv("DATABASE_URL") or os.getenv("PG_DSN")
    )
    if not dsn:
        print("Error: Provide a PostgreSQL DSN argument or set POSTGRES_URL / DATABASE_URL / PG_DSN.")
        sys.exit(1)

    dump_excel_to_postgres(excel_path, dsn)


if __name__ == "__main__":
    main()
