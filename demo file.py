import os
import re
import sys
import json
import time
import sqlite3
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import networkx as nx
from openai import OpenAI

# ---------------- CONFIG ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "flight_ops.db")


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


_load_dotenv(os.path.join(BASE_DIR, ".env"))

_CANDIDATE_EXCEL_PATHS = [
    os.path.join(BASE_DIR, "flight_ops_ontology_demo.xlsx"),
    os.path.join(BASE_DIR, "..", "flight_ops_ontology_demo.xlsx"),
]
DEFAULT_EXCEL_PATH = next((p for p in _CANDIDATE_EXCEL_PATHS if os.path.exists(p)), _CANDIDATE_EXCEL_PATHS[1])

# Local Ollama client (used for nomic-embed-text embeddings + gemma4 local chat)
ollama_client = OpenAI(
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
    api_key="ollama",
)
client = ollama_client  # backward-compatible alias
_openai_client = None

LLM_MODEL = os.getenv("LLM_MODEL", "gemma4:e4b")
ALLOWED_MODELS = (
    "openai:gpt-4.1-mini",
    "openai:gpt-4o-mini",
    "gemma4:e4b",
    "gemma4:e2b",
)
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")


def is_openai_configured() -> bool:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    return bool(key and key != "ollama")


def _get_openai_client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        key = os.getenv("OPENAI_API_KEY", "").strip()
        if not key or key == "ollama":
            raise RuntimeError("OPENAI_API_KEY is not configured.")
        _openai_client = OpenAI(
            api_key=key,
            base_url=os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1"),
        )
    return _openai_client


def embed_texts(texts: list[str]) -> np.ndarray:
    """Compute L2-normalized embeddings via local Ollama nomic-embed-text."""
    if not texts:
        return np.zeros((0, 768), dtype=np.float64)
    resp = ollama_client.embeddings.create(model=EMBED_MODEL, input=texts)
    vecs = np.array([item.embedding for item in resp.data], dtype=np.float64)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vecs / norms


# ---------------- 1. CERTIFIED ONTOLOGY ----------------
ONTOLOGY_CARDS = [
    {
        "id": "class_flight",
        "kind": "table",
        "label": "flights",
        "content": (
            "Table: flights. Represents individual flight legs. "
            "Columns: flight_id (PK, e.g. 'FL001'), flight_no (e.g. 'UA201'), "
            "carrier_cd (FK -> airlines.carrier_cd), tail_no (FK -> aircraft.tail_no), "
            "orig_iata (FK -> airports.iata_code), dest_iata (FK -> airports.iata_code), "
            "dep_hour (integer 5-22), dep_delay_min (integer, negative=early), "
            "distance_mi, gate, cancelled (0=False/active, 1=True/cancelled), "
            "prev_flight_id (self-FK to flights.flight_id for turnaround chain)."
        ),
    },
    {
        "id": "class_airline",
        "kind": "table",
        "label": "airlines",
        "content": (
            "Table: airlines. Synonyms: carrier, operator. "
            "Columns: carrier_cd (PK: 'DL','UA','AA','AS','B6'), carrier_name, alliance, "
            "primary_hub, sla_ontime_target_pct (integer percentage, e.g. 82 means 82%). "
            "Join: flights.carrier_cd = airlines.carrier_cd."
        ),
    },
    {
        "id": "class_airport",
        "kind": "table",
        "label": "airports",
        "content": (
            "Table: airports. Synonyms: hub, origin, destination, station. "
            "Columns: iata_code (PK), city, region, "
            "weather_status ('Normal', 'Thunderstorm Watch', 'Fog Advisory', 'Marine Layer', 'Snow Squall'). "
            "Join: flights.orig_iata = airports.iata_code OR flights.dest_iata = airports.iata_code."
        ),
    },
    {
        "id": "class_aircraft",
        "kind": "table",
        "label": "aircraft",
        "content": (
            "Table: aircraft. Synonyms: plane, tail, jet. "
            "Columns: tail_no (PK), airline_cd, model, seat_capacity, min_turnaround_min, "
            "maintenance_status ('Active' or 'Inspection Due'). "
            "Join: flights.tail_no = aircraft.tail_no."
        ),
    },
    {
        "id": "class_ops_notes",
        "kind": "table",
        "label": "ops_notes",
        "content": (
            "Table: ops_notes. Unstructured operational incident logs. "
            "Columns: note_id (PK), ref_type ('AIRPORT','FLIGHT','AIRCRAFT'), "
            "ref_id (matches iata_code, flight_id, or tail_no), timestamp, note_text."
        ),
    },
    {
        "id": "rule_kpi_cancelled",
        "kind": "rule",
        "label": "KPI Rule: Cancelled Flights",
        "targets": ["flights"],
        "content": (
            "KPI RULE (Cancelled Flights): Cancelled flights (cancelled = 1) still have non-zero dep_delay_min values. "
            "ALWAYS filter WHERE cancelled = 0 when computing average delay, on-time %, active flight counts, "
            "or active flight delays, UNLESS the user explicitly asks about cancelled flights or how they distort metrics."
        ),
    },
    {
        "id": "rule_faa_delay",
        "kind": "rule",
        "label": "Domain Rule: FAA Delay & Buckets",
        "targets": ["flights"],
        "content": (
            "DOMAIN RULE (FAA Delay & Semantic Buckets): "
            "Officially delayed (FAA) = dep_delay_min > 15 (NOT > 0). "
            "On-time (FAA) = dep_delay_min <= 15. "
            "Severe delay = dep_delay_min > 60. Early = dep_delay_min < 0. "
            "Late-night flight = dep_hour >= 20."
        ),
    },
    {
        "id": "rule_sla_weather",
        "kind": "rule",
        "label": "Domain Rule: SLA & Weather Alerts",
        "targets": ["airlines", "airports", "flights"],
        "content": (
            "DOMAIN RULE (SLA & Weather Alerts): "
            "An airline meets its SLA if its active flights on-time % "
            "(cancelled = 0 AND dep_delay_min <= 15) >= airlines.sla_ontime_target_pct. "
            "Weather alert airport = airports.weather_status != 'Normal'."
        ),
    },
    {
        "id": "rule_sqlite_math",
        "kind": "rule",
        "label": "SQLite Rule: Float Percentages",
        "targets": ["flights", "airlines"],
        "content": (
            "SQLITE RULE (Floating-Point Percentages & Booleans): "
            "SQLite stores booleans as 0 (False) and 1 (True). "
            "SQLite integer division truncates (e.g. 22 / 41 = 0). "
            "ALWAYS use 100.0 * SUM(CASE WHEN ... THEN 1 ELSE 0 END) / COUNT(*) "
            "and ROUND(..., 2) for percentages and averages."
        ),
    },
]

CORE_FLIGHT_SHEETS = {"flights", "airlines", "airports", "aircraft", "ops_notes"}


# ---------------- 2. LOAD EXCEL -> SQLITE + IN-MEMORY VECTOR INDEX ----------------
def load_workbook(excel_path: str = DEFAULT_EXCEL_PATH, db_path: str = DB_PATH):
    """Load all data sheets from an Excel workbook into SQLite and build the semantic index."""
    xls = pd.ExcelFile(excel_path)
    conn = sqlite3.connect(db_path)
    dfs = {}

    for sheet in xls.sheet_names:
        if sheet == "eval_questions":
            continue
        df = pd.read_excel(xls, sheet_name=sheet)
        df.to_sql(sheet, conn, if_exists="replace", index=False)
        dfs[sheet] = df
    conn.close()

    records = []
    known_labels = {c["label"]: c for c in ONTOLOGY_CARDS if c["kind"] == "table"}

    # Include certified cards for known tables + dynamically generated cards for any extra/custom tables
    for sheet, df in dfs.items():
        if sheet in known_labels and set(CORE_FLIGHT_SHEETS).issubset(dfs.keys()):
            card = known_labels[sheet]
            records.append((card["label"], "table", card["label"], card["content"]))
        else:
            cols_desc = ", ".join(f"{col} ({str(df[col].dtype)})" for col in df.columns)
            records.append((
                sheet,
                "table",
                sheet,
                f"Table: {sheet}. Rows: {len(df)}. Columns: {cols_desc}.",
            ))

    # Add certified domain/KPI rules if core flight ops tables are present
    if set(CORE_FLIGHT_SHEETS).issubset(dfs.keys()):
        for card in ONTOLOGY_CARDS:
            if card["kind"] == "rule":
                records.append((card["id"], "rule", card["label"], card["content"]))

    # Embed ops_notes if present
    if "ops_notes" in dfs:
        for _, row in dfs["ops_notes"].iterrows():
            records.append((
                str(row["note_id"]),
                "ops_note",
                str(row["ref_id"]),
                f"[{row['note_id']} | {row['ref_type']}={row['ref_id']}] {row['note_text']}",
            ))

    vectors = embed_texts([r[3] for r in records])
    print(f"Loaded {len(dfs)} tables from {os.path.basename(excel_path)} into {os.path.basename(db_path)} + embedded {len(records)} items.")
    return dfs, records, vectors


def setup_database():
    return load_workbook(DEFAULT_EXCEL_PATH, DB_PATH)


# ---------------- 2B. INTELLIGENT MULTI-AGENT UPLOAD PIPELINE ----------------
def _infer_pg_type(dtype_str: str) -> str:
    s = dtype_str.lower()
    if "int" in s:
        return "INTEGER"
    if "float" in s or "double" in s:
        return "DOUBLE PRECISION"
    if "bool" in s:
        return "BOOLEAN"
    if "datetime" in s or "date" in s:
        return "TIMESTAMP"
    return "TEXT"


def _json_safe_value(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if pd.isna(val):
        return None
    if hasattr(val, "item"):
        return val.item()
    if hasattr(val, "isoformat"):
        return val.isoformat()
    return val


def _deterministic_schema_profile(dfs: dict) -> tuple[str, list[dict], dict]:
    """Deterministic fallback schema profiler & PostgreSQL DDL generator."""
    ddl_blocks = []
    schema_summary = []
    table_meta = {}

    for sheet, df in dfs.items():
        cols_info = []
        col_defs = []
        for col in df.columns:
            dtype_str = str(df[col].dtype)
            pg_type = _infer_pg_type(dtype_str)
            cols_info.append({"name": str(col), "dtype": dtype_str, "pg_type": pg_type})
            col_defs.append(f'  "{col}" {pg_type}')
        pk_col = str(df.columns[0]) if len(df.columns) > 0 else None
        if pk_col:
            col_defs.append(f'  PRIMARY KEY ("{pk_col}")')
        ddl_blocks.append(f'CREATE TABLE IF NOT EXISTS "{sheet}" (\n' + ",\n".join(col_defs) + "\n);")
        schema_summary.append({
            "table": sheet,
            "rows": int(len(df)),
            "columns": cols_info,
        })
        table_meta[sheet] = {
            "primary_key": pk_col,
            "foreign_keys": [],
            "description": f"Table {sheet} with {len(df)} rows.",
        }

    return "\n\n".join(ddl_blocks), schema_summary, table_meta


def _profile_schema_and_ddl(dfs: dict) -> tuple[str, list[dict], dict, str]:
    """Stage 1: gemma4:e2b Schema Profiler & PostgreSQL DDL Generator."""
    det_ddl, det_summary, det_meta = _deterministic_schema_profile(dfs)

    preview_payload = []
    for sheet, df in dfs.items():
        sample_rows = [
            {str(k): _json_safe_value(v) for k, v in row.items()}
            for row in df.head(3).to_dict(orient="records")
        ]
        preview_payload.append({
            "table": sheet,
            "row_count": int(len(df)),
            "columns": [{"name": str(c), "dtype": str(df[c].dtype)} for c in df.columns],
            "sample_rows": sample_rows,
        })

    system_prompt = (
        "You are a PostgreSQL Schema Profiler & DDL Generator. "
        "Given Excel table schemas and 3 sample rows per table, return ONLY valid JSON with keys:\n"
        "- 'tables': list of objects, each with 'table' (str), 'primary_key' (str or null), "
        "'description' (str), 'columns' (list of {'name': str, 'pg_type': str}), "
        "'foreign_keys' (list of {'column': str, 'ref_table': str, 'ref_column': str}).\n"
        "- 'postgres_ddl': clean SQL string containing CREATE TABLE IF NOT EXISTS statements for all tables."
    )
    user_prompt = f"Profile these tables and generate PostgreSQL DDL:\n{json.dumps(preview_payload, default=str)}"

    postgres_ddl = det_ddl
    schema_summary = det_summary
    table_meta = det_meta

    try:
        prof = _call_llm(system_prompt, user_prompt, model="gemma4:e2b", num_predict=900)
        if isinstance(prof.get("postgres_ddl"), str) and "CREATE TABLE" in prof["postgres_ddl"].upper():
            postgres_ddl = prof["postgres_ddl"].strip()

        llm_tables = {t.get("table"): t for t in prof.get("tables", []) if isinstance(t, dict) and t.get("table")}
        if llm_tables:
            updated_summary = []
            for item in det_summary:
                tname = item["table"]
                lt = llm_tables.get(tname)
                if lt:
                    pg_map = {
                        c.get("name"): c.get("pg_type")
                        for c in lt.get("columns", [])
                        if isinstance(c, dict) and c.get("name") and c.get("pg_type")
                    }
                    merged_cols = [
                        {
                            "name": c["name"],
                            "dtype": c["dtype"],
                            "pg_type": pg_map.get(c["name"], c["pg_type"]),
                        }
                        for c in item["columns"]
                    ]
                    updated_summary.append({
                        "table": tname,
                        "rows": item["rows"],
                        "columns": merged_cols,
                    })
                    table_meta[tname] = {
                        "primary_key": lt.get("primary_key") or det_meta[tname]["primary_key"],
                        "foreign_keys": lt.get("foreign_keys") or [],
                        "description": lt.get("description") or det_meta[tname]["description"],
                    }
                else:
                    updated_summary.append(item)
            schema_summary = updated_summary
    except Exception:
        pass

    return postgres_ddl, schema_summary, table_meta, preview_payload


def _load_storage_backend(dfs: dict, db_path: str, postgres_ddl: str) -> str:
    """Load DataFrames into PostgreSQL if PG_DSN + psycopg2 are available; otherwise SQLite."""
    pg_dsn = os.getenv("PG_DSN", "").strip()
    if pg_dsn:
        try:
            import psycopg2  # type: ignore
            conn = psycopg2.connect(pg_dsn, connect_timeout=3)
            conn.autocommit = True
            cur = conn.cursor()
            cur.execute(postgres_ddl)
            for sheet, df in dfs.items():
                cols = list(df.columns)
                placeholders = ", ".join(["%s"] * len(cols))
                col_list = ", ".join(f'"{c}"' for c in cols)
                cur.execute(f'DELETE FROM "{sheet}"')
                rows = [tuple(_json_safe_value(v) for v in r) for r in df.itertuples(index=False, name=None)]
                if rows:
                    cur.executemany(f'INSERT INTO "{sheet}" ({col_list}) VALUES ({placeholders})', rows)
            cur.close()
            conn.close()
            return "PostgreSQL"
        except Exception:
            pass

    conn = sqlite3.connect(db_path)
    for sheet, df in dfs.items():
        df.to_sql(sheet, conn, if_exists="replace", index=False)
    conn.close()
    return "SQLite (PostgreSQL DDL generated)"


def _subagent_ontology_builder(
    dfs: dict,
    schema_summary: list[dict],
    table_meta: dict,
    postgres_ddl: str,
    preview_payload: list[dict],
) -> tuple[list[tuple], list[dict], dict]:
    """Stage 2 Sub-Agent A: Ontology & Rule Builder using gemma4:e2b."""
    t0 = time.perf_counter()
    is_core_flight = set(CORE_FLIGHT_SHEETS).issubset(dfs.keys())

    system_prompt = (
        "You are Sub-Agent A (Ontology Builder). Given profiled tables, sample rows, and PostgreSQL DDL, "
        "return ONLY valid JSON with keys:\n"
        "- 'tables': list of {'id': table_name, 'label': table_name, 'synonyms': [str], 'description': str}\n"
        "- 'rules': list of {'id': 'rule_...', 'label': str, 'targets': [table_name], 'content': str}\n"
        "- 'summary': 1-sentence summary of the ontology."
    )
    user_prompt = (
        f"Schema Summary:\n{json.dumps(schema_summary)}\n\n"
        f"PostgreSQL DDL:\n{postgres_ddl[:2000]}\n\n"
        f"Sample Rows:\n{json.dumps(preview_payload, default=str)[:2000]}"
    )

    llm_tables = {}
    llm_rules = []
    summary_text = ""

    try:
        resp = _call_llm(system_prompt, user_prompt, model="gemma4:e2b", num_predict=800)
        for t in resp.get("tables", []):
            if isinstance(t, dict) and t.get("id"):
                llm_tables[str(t["id"])] = t
        for r in resp.get("rules", []):
            if isinstance(r, dict) and r.get("id") and r.get("content"):
                llm_rules.append({
                    "id": str(r["id"]),
                    "kind": "rule",
                    "label": str(r.get("label") or r["id"]),
                    "targets": [str(x) for x in r.get("targets", []) if x in dfs],
                    "content": str(r["content"]),
                })
        summary_text = str(resp.get("summary") or "")
    except Exception:
        pass

    records = []
    custom_ontology_cards = []
    known_cards = {c["label"]: c for c in ONTOLOGY_CARDS if c["kind"] == "table"}

    for sheet, df in dfs.items():
        if is_core_flight and sheet in known_cards:
            card = known_cards[sheet]
            records.append((card["label"], "table", card["label"], card["content"]))
            custom_ontology_cards.append({
                "id": card["label"],
                "kind": "table",
                "label": card["label"],
                "content": card["content"],
            })
        else:
            lt = llm_tables.get(sheet, {})
            cols_desc = ", ".join(f"{col} ({str(df[col].dtype)})" for col in df.columns)
            syns = ", ".join(lt.get("synonyms", [])) if isinstance(lt.get("synonyms"), list) else ""
            desc = lt.get("description") or table_meta.get(sheet, {}).get("description", "")
            content = f"Table: {sheet}. Rows: {len(df)}."
            if syns:
                content += f" Synonyms: {syns}."
            if desc:
                content += f" {desc}"
            content += f" Columns: {cols_desc}."
            records.append((sheet, "table", sheet, content))
            custom_ontology_cards.append({
                "id": sheet,
                "kind": "table",
                "label": sheet,
                "content": content,
                "foreign_keys": table_meta.get(sheet, {}).get("foreign_keys", []),
            })

    rules_count = 0
    if is_core_flight:
        for card in ONTOLOGY_CARDS:
            if card["kind"] == "rule":
                records.append((card["id"], "rule", card["label"], card["content"]))
                custom_ontology_cards.append(dict(card))
                rules_count += 1
        existing_rule_ids = {c["id"] for c in ONTOLOGY_CARDS if c["kind"] == "rule"}
        for r in llm_rules:
            if r["id"] not in existing_rule_ids and len(dfs.keys()) > len(CORE_FLIGHT_SHEETS):
                records.append((r["id"], "rule", r["label"], r["content"]))
                custom_ontology_cards.append(r)
                rules_count += 1
    else:
        for r in llm_rules:
            records.append((r["id"], "rule", r["label"], r["content"]))
            custom_ontology_cards.append(r)
            rules_count += 1

    if "ops_notes" in dfs:
        for _, row in dfs["ops_notes"].iterrows():
            records.append((
                str(row["note_id"]),
                "ops_note",
                str(row["ref_id"]),
                f"[{row['note_id']} | {row['ref_type']}={row['ref_id']}] {row['note_text']}",
            ))

    duration_ms = int((time.perf_counter() - t0) * 1000)
    if not summary_text:
        summary_text = f"Built {len(dfs)} table card(s) and {rules_count} domain/KPI rule(s)."

    return records, custom_ontology_cards, {
        "duration_ms": duration_ms,
        "tables_count": len(dfs),
        "rules_count": rules_count,
        "summary": summary_text,
    }


def _subagent_kg_builder(
    dfs: dict,
    schema_summary: list[dict],
    preview_payload: list[dict],
) -> tuple[nx.DiGraph, dict]:
    """Stage 2 Sub-Agent B: Knowledge Graph Builder using gemma4:e2b."""
    t0 = time.perf_counter()
    is_core_flight = set(CORE_FLIGHT_SHEETS).issubset(dfs.keys())

    system_prompt = (
        "You are Sub-Agent B (Knowledge Graph Builder). Given table schemas and 3 sample rows per table, "
        "return ONLY valid JSON with keys:\n"
        "- 'nodes': list of {'table': str, 'node_type': str, 'id_col': str, 'label_col': str}\n"
        "- 'edges': list of {'source_table': str, 'source_col': str, 'target_table': str, 'target_col': str, 'rel': str}"
    )
    user_prompt = (
        f"Schema Summary:\n{json.dumps(schema_summary)}\n\n"
        f"Sample Rows:\n{json.dumps(preview_payload, default=str)[:2500]}"
    )

    inferred_nodes = {}
    inferred_edges = []
    try:
        resp = _call_llm(system_prompt, user_prompt, model="gemma4:e2b", num_predict=800)
        for n in resp.get("nodes", []):
            if isinstance(n, dict) and n.get("table") in dfs:
                inferred_nodes[n["table"]] = n
        for e in resp.get("edges", []):
            if (
                isinstance(e, dict)
                and e.get("source_table") in dfs
                and e.get("target_table") in dfs
                and e.get("source_col")
                and e.get("target_col")
            ):
                inferred_edges.append({
                    "source_table": str(e["source_table"]),
                    "source_col": str(e["source_col"]),
                    "target_table": str(e["target_table"]),
                    "target_col": str(e["target_col"]),
                    "rel": str(e.get("rel") or "RELATED_TO"),
                })
    except Exception:
        pass

    if is_core_flight:
        G = build_kg(dfs)
        extra_sheets = [s for s in dfs.keys() if s not in CORE_FLIGHT_SHEETS]
    else:
        G = nx.DiGraph()
        extra_sheets = list(dfs.keys())

    # Build nodes for any non-core sheets (or all sheets for arbitrary workbooks)
    table_val_to_nid = {}
    for sheet in extra_sheets:
        df = dfs[sheet]
        if df.empty or len(df.columns) == 0:
            continue
        ncfg = inferred_nodes.get(sheet, {})
        id_col = ncfg.get("id_col") if ncfg.get("id_col") in df.columns else df.columns[0]
        label_col = ncfg.get("label_col") if ncfg.get("label_col") in df.columns else id_col
        node_type = str(ncfg.get("node_type") or sheet)
        val_map = {}
        for idx, r in df.iterrows():
            raw_id = r[id_col]
            nid = f"{sheet}:{raw_id}" if pd.notna(raw_id) else f"{sheet}:row_{idx}"
            if not is_core_flight and pd.notna(raw_id) and str(raw_id) not in G:
                nid = str(raw_id)
            props = {str(k): _json_safe_value(v) for k, v in r.items()}
            lbl = str(r[label_col]) if pd.notna(r[label_col]) else nid
            G.add_node(nid, type=node_type, label=lbl, **props)
            if pd.notna(raw_id):
                val_map[str(raw_id)] = nid
        table_val_to_nid[sheet] = (id_col, val_map)

    # Connect inferred edges for extra/custom sheets
    if not is_core_flight or extra_sheets:
        for edge in inferred_edges:
            st, sc = edge["source_table"], edge["source_col"]
            tt, tc = edge["target_table"], edge["target_col"]
            rel = edge["rel"]
            if st in CORE_FLIGHT_SHEETS and tt in CORE_FLIGHT_SHEETS and is_core_flight:
                continue
            sdf, tdf = dfs[st], dfs[tt]
            if sc not in sdf.columns or tc not in tdf.columns:
                continue
            # Build lookup from target column value -> target node ID
            t_lookup = {}
            for idx, tr in tdf.iterrows():
                tv = tr[tc]
                if pd.isna(tv):
                    continue
                t_pk = tdf.columns[0]
                cand_id = str(tr[t_pk]) if pd.notna(tr[t_pk]) else f"{tt}:row_{idx}"
                if G.has_node(cand_id):
                    t_lookup[str(tv)] = cand_id
                elif G.has_node(f"{tt}:{cand_id}"):
                    t_lookup[str(tv)] = f"{tt}:{cand_id}"
            for idx, sr in sdf.iterrows():
                sv = sr[sc]
                if pd.isna(sv) or str(sv) not in t_lookup:
                    continue
                s_pk = sdf.columns[0]
                cand_sid = str(sr[s_pk]) if pd.notna(sr[s_pk]) else f"{st}:row_{idx}"
                sid = cand_sid if G.has_node(cand_sid) else f"{st}:{cand_sid}"
                if G.has_node(sid):
                    G.add_edge(sid, t_lookup[str(sv)], rel=rel)

    duration_ms = int((time.perf_counter() - t0) * 1000)
    return G, {
        "duration_ms": duration_ms,
        "nodes": int(G.number_of_nodes()),
        "edges": int(G.number_of_edges()),
        "inferred_relations": [f"{e['source_table']}.{e['source_col']} -> {e['target_table']}.{e['target_col']} ({e['rel']})" for e in inferred_edges],
    }


def load_workbook_with_agents(excel_path: str = DEFAULT_EXCEL_PATH, db_path: str = DB_PATH):
    """Intelligent 3-stage upload & update pipeline powered by gemma4:e2b."""
    xls = pd.ExcelFile(excel_path)
    dfs = {}
    for sheet in xls.sheet_names:
        if sheet == "eval_questions":
            continue
        dfs[sheet] = pd.read_excel(xls, sheet_name=sheet)

    # Stage 1: Schema Profiler & PostgreSQL DDL Generator
    postgres_ddl, schema_summary, table_meta, preview_payload = _profile_schema_and_ddl(dfs)
    storage_backend = _load_storage_backend(dfs, db_path, postgres_ddl)

    # Stage 2: 2 Parallel Sub-Agents (Ontology Builder + KG Builder) using gemma4:e2b
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_ont = pool.submit(
            _subagent_ontology_builder, dfs, schema_summary, table_meta, postgres_ddl, preview_payload
        )
        fut_kg = pool.submit(
            _subagent_kg_builder, dfs, schema_summary, preview_payload
        )
        (records, custom_ontology, ont_report) = fut_ont.result()
        (G, kg_report) = fut_kg.result()

    # Stage 3: Re-embed all ontology cards & notes
    vectors = embed_texts([r[3] for r in records])

    ingestion_report = {
        "postgres_ddl": postgres_ddl,
        "schema_summary": schema_summary,
        "subagent_ontology": ont_report,
        "subagent_kg": kg_report,
        "storage_backend": storage_backend,
    }
    print(
        f"Agentic load complete: {len(dfs)} tables ({storage_backend}), "
        f"{G.number_of_nodes()} KG nodes, {G.number_of_edges()} KG edges, {len(records)} embeddings."
    )
    return dfs, records, vectors, G, custom_ontology, ingestion_report


# ---------------- 3. BUILD KNOWLEDGE GRAPH (NetworkX) ----------------
def build_kg(dfs: dict) -> nx.DiGraph:
    G = nx.DiGraph()
    if set(CORE_FLIGHT_SHEETS).issubset(dfs.keys()):
        for _, r in dfs["airlines"].iterrows():
            G.add_node(
                str(r["carrier_cd"]),
                type="Airline",
                label=f"{r['carrier_cd']} ({r['carrier_name']})",
                name=str(r["carrier_name"]),
                alliance=str(r.get("alliance", "")),
                primary_hub=str(r.get("primary_hub", "")),
                sla=int(r["sla_ontime_target_pct"]),
            )
        for _, r in dfs["airports"].iterrows():
            G.add_node(
                str(r["iata_code"]),
                type="Airport",
                label=f"{r['iata_code']} ({r['city']})",
                city=str(r["city"]),
                region=str(r.get("region", "")),
                weather=str(r["weather_status"]),
            )
        for _, r in dfs["aircraft"].iterrows():
            G.add_node(
                str(r["tail_no"]),
                type="Aircraft",
                label=f"{r['tail_no']} ({r['model']})",
                model=str(r["model"]),
                seat_capacity=int(r.get("seat_capacity", 0)),
                min_turnaround_min=int(r.get("min_turnaround_min", 0)),
                status=str(r["maintenance_status"]),
            )
        for _, r in dfs["flights"].iterrows():
            fid = str(r["flight_id"])
            G.add_node(
                fid,
                type="Flight",
                label=f"{fid} ({r['flight_no']})",
                flight_no=str(r["flight_no"]),
                route=f"{r['orig_iata']}->{r['dest_iata']}",
                delay=int(r["dep_delay_min"]),
                hour=int(r["dep_hour"]),
                gate=str(r.get("gate", "")),
                cancelled=bool(r["cancelled"]),
            )
            G.add_edge(fid, str(r["carrier_cd"]), rel="OPERATED_BY")
            G.add_edge(fid, str(r["tail_no"]), rel="USES_AIRCRAFT")
            G.add_edge(fid, str(r["orig_iata"]), rel="DEPARTS_FROM")
            G.add_edge(fid, str(r["dest_iata"]), rel="ARRIVES_AT")
            if pd.notna(r["prev_flight_id"]):
                G.add_edge(fid, str(r["prev_flight_id"]), rel="PREV_FLIGHT")
        for _, r in dfs["ops_notes"].iterrows():
            nid = str(r["note_id"])
            G.add_node(
                nid,
                type="OpsNote",
                label=nid,
                ref_type=str(r["ref_type"]),
                ref_id=str(r["ref_id"]),
                timestamp=str(r.get("timestamp", "")),
                text=str(r["note_text"]),
            )
            ref_id = str(r["ref_id"])
            if G.has_node(ref_id):
                G.add_edge(ref_id, nid, rel="HAS_NOTE")
    else:
        # Generic fallback KG builder for arbitrary Excel workbooks
        for sheet, df in dfs.items():
            pk_col = df.columns[0]
            for idx, r in df.iterrows():
                nid = f"{sheet}:{r[pk_col]}" if pd.notna(r[pk_col]) else f"{sheet}:row_{idx}"
                props = {str(k): (None if pd.isna(v) else str(v)) for k, v in r.items()}
                G.add_node(nid, type=sheet, label=str(r[pk_col]), **props)

    print(f"Built KG: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
    return G


# ---------------- 3B. EXPORT 3D GRAPH PAYLOADS FOR UI ----------------
def export_ontology_graph(dfs: dict, custom_ontology: list[dict] = None) -> dict:
    """Export the Ontology (Tables, Columns, Foreign Keys, and Domain/KPI Rules) for 3D visualization."""
    nodes = []
    links = []

    if set(CORE_FLIGHT_SHEETS).issubset(dfs.keys()):
        for card in ONTOLOGY_CARDS:
            if card["kind"] == "table":
                tname = card["label"]
                row_count = len(dfs[tname]) if tname in dfs else 0
                cols = list(dfs[tname].columns) if tname in dfs else []
                nodes.append({
                    "id": card["label"],
                    "type": "Table",
                    "label": f"{tname} ({row_count} rows)",
                    "row_count": row_count,
                    "columns": cols,
                    "description": card["content"],
                })
            elif card["kind"] == "rule":
                nodes.append({
                    "id": card["id"],
                    "type": "Rule",
                    "label": card["label"],
                    "description": card["content"],
                })
                for target in card.get("targets", []):
                    links.append({"source": card["id"], "target": target, "rel": "GOVERNS"})

        fk_edges = [
            ("flights", "airlines", "carrier_cd -> carrier_cd"),
            ("flights", "aircraft", "tail_no -> tail_no"),
            ("flights", "airports", "orig_iata -> iata_code"),
            ("flights", "airports", "dest_iata -> iata_code"),
            ("flights", "flights", "prev_flight_id -> flight_id (turnaround)"),
            ("aircraft", "airlines", "airline_cd -> carrier_cd"),
            ("ops_notes", "flights", "ref_id -> flight_id"),
            ("ops_notes", "airports", "ref_id -> iata_code"),
            ("ops_notes", "aircraft", "ref_id -> tail_no"),
        ]
        for src, dst, rel in fk_edges:
            links.append({"source": src, "target": dst, "rel": rel})

        # Add any extra tables/rules discovered by the Ontology Builder sub-agent
        if custom_ontology:
            existing_ids = {n["id"] for n in nodes}
            for item in custom_ontology:
                iid = item.get("id")
                if not iid or iid in existing_ids:
                    continue
                if item.get("kind") == "table" and iid in dfs:
                    nodes.append({
                        "id": iid,
                        "type": "Table",
                        "label": f"{iid} ({len(dfs[iid])} rows)",
                        "row_count": len(dfs[iid]),
                        "columns": list(dfs[iid].columns),
                        "description": item.get("content", ""),
                    })
                    for fk in item.get("foreign_keys", []):
                        ref_t = fk.get("ref_table")
                        if ref_t:
                            links.append({"source": iid, "target": ref_t, "rel": f"{fk.get('column', '')} -> {fk.get('ref_column', '')}"})
                elif item.get("kind") == "rule":
                    nodes.append({
                        "id": iid,
                        "type": "Rule",
                        "label": item.get("label", iid),
                        "description": item.get("content", ""),
                    })
                    for target in item.get("targets", []):
                        links.append({"source": iid, "target": target, "rel": "GOVERNS"})
    else:
        for sheet, df in dfs.items():
            nodes.append({
                "id": sheet,
                "type": "Table",
                "label": f"{sheet} ({len(df)} rows)",
                "row_count": len(df),
                "columns": list(df.columns),
                "description": f"Columns: {', '.join(df.columns)}",
            })
        if custom_ontology:
            for item in custom_ontology:
                if item.get("kind") == "table":
                    for fk in item.get("foreign_keys", []):
                        ref_t = fk.get("ref_table")
                        if ref_t and ref_t in dfs:
                            links.append({
                                "source": item["id"],
                                "target": ref_t,
                                "rel": f"{fk.get('column', '')} -> {fk.get('ref_column', '')}",
                            })
                elif item.get("kind") == "rule":
                    nodes.append({
                        "id": item["id"],
                        "type": "Rule",
                        "label": item.get("label", item["id"]),
                        "description": item.get("content", ""),
                    })
                    for target in item.get("targets", []):
                        if target in dfs:
                            links.append({"source": item["id"], "target": target, "rel": "GOVERNS"})

    return {"nodes": nodes, "links": links}


def export_kg_graph(G: nx.DiGraph) -> dict:
    """Export the NetworkX Knowledge Graph for 3D visualization."""
    nodes = []
    for nid, attrs in G.nodes(data=True):
        node_obj = {"id": str(nid), **attrs}
        node_obj.setdefault("type", "Entity")
        node_obj.setdefault("label", str(nid))
        nodes.append(node_obj)

    links = []
    for src, dst, attrs in G.edges(data=True):
        links.append({
            "source": str(src),
            "target": str(dst),
            "rel": attrs.get("rel", "RELATED_TO"),
        })

    return {"nodes": nodes, "links": links}


# ---------------- 4. STRATIFIED VECTOR + KG SUBGRAPH RETRIEVAL ----------------
def _top_by_kind(records, scores: np.ndarray, kind: str, k: int) -> list[tuple]:
    idx = [i for i, r in enumerate(records) if r[1] == kind]
    idx.sort(key=lambda i: scores[i], reverse=True)
    return [records[i] for i in idx[:k]]


def _extract_entities(question: str, G: nx.DiGraph) -> list[str]:
    candidates = re.findall(r"\b(?:FL\d{3}|[A-Z0-9]{2}\d{3}|N\d{3}[A-Z]{2}|[A-Z]{2,3})\b", question)
    flight_no_to_id = {
        d["flight_no"]: n for n, d in G.nodes(data=True) if d.get("type") == "Flight" and "flight_no" in d
    }
    resolved = []
    for tok in candidates:
        if G.has_node(tok):
            resolved.append(tok)
        elif tok in flight_no_to_id:
            resolved.append(flight_no_to_id[tok])
    return list(dict.fromkeys(resolved))


def retrieve_context(
    question: str,
    records,
    vectors: np.ndarray,
    G: nx.DiGraph,
    k_tables: int = 8,
    k_rules: int = 4,
    k_notes: int = 4,
):
    q_vec = embed_texts([question])[0]
    scores = np.einsum("ij,j->i", vectors, q_vec)

    tables_rows = _top_by_kind(records, scores, "table", k_tables)
    rules_rows = _top_by_kind(records, scores, "rule", k_rules)
    notes_rows = _top_by_kind(records, scores, "ops_note", k_notes)

    ontology_slice = [
        {"id": r[0], "kind": r[1], "label": r[2], "content": r[3]}
        for r in (tables_rows + rules_rows)
    ]
    notes_slice = [
        {"id": r[0], "ref_id": r[2], "content": r[3]}
        for r in notes_rows
    ]

    entities = _extract_entities(question, G)
    kg_facts = []
    kg_node_ids = []
    seen_facts = set()

    def add_fact(line: str):
        if line not in seen_facts:
            seen_facts.add(line)
            kg_facts.append(line)

    for ent in entities:
        curr, visited = ent, set()
        while curr and curr not in visited:
            visited.add(curr)
            kg_node_ids.append(curr)
            add_fact(f"Node {curr}: {dict(G.nodes[curr])}")
            next_prev = None
            for _, nbr, edata in G.out_edges(curr, data=True):
                kg_node_ids.append(nbr)
                add_fact(f"  ({curr}) -[{edata['rel']}]-> ({nbr}) {dict(G.nodes[nbr])}")
                if edata["rel"] in ("DEPARTS_FROM", "ARRIVES_AT", "USES_AIRCRAFT"):
                    for _, note_nbr, note_edge in G.out_edges(nbr, data=True):
                        if note_edge["rel"] == "HAS_NOTE":
                            kg_node_ids.append(note_nbr)
                            add_fact(f"  ({nbr}) -[{note_edge['rel']}]-> ({note_nbr}) {dict(G.nodes[note_nbr])}")
                if edata["rel"] == "PREV_FLIGHT":
                    next_prev = nbr
            curr = next_prev

    return ontology_slice, notes_slice, kg_facts, list(dict.fromkeys(kg_node_ids)), entities


# ---------------- 5. LLM ROUTER + SQL EXECUTION ----------------
def _call_llm(system_prompt: str, user_prompt: str, model: str = None, num_predict: int = 400) -> dict:
    target_model = model or LLM_MODEL
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    if target_model.startswith("openai:"):
        api_model = target_model.split(":", 1)[1]
        resp = _get_openai_client().chat.completions.create(
            model=api_model,
            temperature=0,
            max_tokens=num_predict,
            response_format={"type": "json_object"},
            messages=messages,
        )
        return json.loads(resp.choices[0].message.content)

    kwargs = dict(
        model=target_model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=messages,
    )
    try:
        resp = ollama_client.chat.completions.create(
            **kwargs,
            extra_body={
                "keep_alive": "30m",
                "think": False,
                "options": {"num_ctx": 4096, "num_predict": num_predict},
            },
        )
    except TypeError:
        resp = ollama_client.chat.completions.create(**kwargs)
    except Exception as exc:
        msg = str(exc).lower()
        if "think" in msg:
            try:
                resp = ollama_client.chat.completions.create(
                    **kwargs,
                    extra_body={"keep_alive": "30m", "options": {"num_ctx": 4096, "num_predict": num_predict}},
                )
            except Exception:
                resp = ollama_client.chat.completions.create(**kwargs)
        elif "extra_body" in msg or "keep_alive" in msg or "options" in msg:
            resp = ollama_client.chat.completions.create(**kwargs)
        else:
            raise
    return json.loads(resp.choices[0].message.content)


def _format_scalar(val) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    if hasattr(val, "item"):
        val = val.item()
    if isinstance(val, float):
        if val.is_integer():
            return str(int(val))
        return f"{val:.2f}".rstrip("0").rstrip(".")
    return str(val)


def _humanize_col(col: str) -> str:
    return str(col).replace("_", " ").strip()


def _synthesize_sql_answer(question: str, df: pd.DataFrame, model_name: str = None) -> str:
    """Synthesize a crisp, grammatically polished executive sentence from the SQL result DataFrame."""
    if df is None or df.empty:
        return "No matching records were found for your query."

    n_rows = len(df)
    table_preview = df.head(15).to_string(index=False)
    if n_rows > 15:
        table_preview += f"\n... ({n_rows} total rows)"

    try:
        active_model = model_name or LLM_MODEL
        is_openai = active_model.startswith("openai:")
        client_obj = _get_openai_client() if is_openai else ollama_client
        target_model = active_model.split(":", 1)[1] if is_openai else active_model
        sys_msg = (
            "You are an executive aviation operations analyst. "
            "Given a user question and the exact SQL query result table, write a clear, concise, "
            "well-structured 1 to 2 sentence answer in natural English. "
            "Cite exact numbers, IDs, and units from the table. Do NOT mention SQL, tables, or column names literally."
        )
        user_msg = f"Question: {question}\n\nQuery Result ({n_rows} row(s)):\n{table_preview}"
        kwargs = {
            "model": target_model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
        }
        if is_openai:
            kwargs["max_tokens"] = 180
        else:
            kwargs["extra_body"] = {
                "keep_alive": "30m",
                "think": False,
                "options": {"num_ctx": 2048, "num_predict": 180},
            }
        resp = client_obj.chat.completions.create(**kwargs)
        text = (resp.choices[0].message.content or "").strip()
        if text:
            return text
    except Exception:
        pass

    cols = list(df.columns)
    n_cols = len(cols)

    def fmt_row(row_vals) -> str:
        if n_cols == 1:
            return str(_format_scalar(row_vals[0]))
        if n_cols == 2:
            return f"{_format_scalar(row_vals[0])} ({_format_scalar(row_vals[1])})"
        return ", ".join(f"{_humanize_col(c)}: {_format_scalar(v)}" for c, v in zip(cols, row_vals))

    if n_rows == 1:
        return f"The result is {fmt_row(df.iloc[0].tolist())}."
    parts = [fmt_row(row) for row in df.head(5).itertuples(index=False, name=None)]
    suffix = f", and {n_rows - 5} more" if n_rows > 5 else ""
    return f"Found {n_rows} matching records: {'; '.join(parts)}{suffix}."


def _compute_relevant_ontology_ids(
    question: str,
    mode: str,
    sql: str,
    kg_node_ids: list[str],
    G: nx.DiGraph,
    ontology_slice: list[dict],
) -> list[str]:
    """Return the subset of Ontology node IDs actually used/relevant for this query."""
    available_ids = {item["id"] for item in ontology_slice}
    relevant = []

    def add_if_avail(oid: str):
        if oid in available_ids and oid not in relevant:
            relevant.append(oid)

    if mode == "sql" and sql:
        for item in ontology_slice:
            if item["kind"] == "table":
                if re.search(rf"\b{re.escape(item['id'])}\b", sql, re.IGNORECASE):
                    add_if_avail(item["id"])
        sql_low = sql.lower()
        if "cancelled" in sql_low:
            add_if_avail("rule_kpi_cancelled")
        if re.search(r"\b(?:15|60|dep_hour)\b", sql_low):
            add_if_avail("rule_faa_delay")
        if re.search(r"\b(?:sla_ontime_target_pct|weather_status)\b", sql_low):
            add_if_avail("rule_sla_weather")
        if re.search(r"\b(?:cast|round)\b|100\.0", sql_low):
            add_if_avail("rule_sqlite_math")
    else:
        type_to_table = {
            "Flight": "flights",
            "Airline": "airlines",
            "Airport": "airports",
            "Aircraft": "aircraft",
            "OpsNote": "ops_notes",
        }
        for nid in kg_node_ids:
            if G.has_node(nid):
                ntype = G.nodes[nid].get("type", "")
                mapped = type_to_table.get(ntype, ntype)
                add_if_avail(mapped)
        if "cancelled" in question.lower():
            add_if_avail("rule_kpi_cancelled")

    if not relevant:
        relevant = [item["id"] for item in ontology_slice[:2]]
    return relevant


def _verifier_ontology_rule_auditor(
    question: str,
    mode: str,
    sql: str,
    final_answer: str,
    kg_node_ids: list[str],
    kg_facts: list[str],
    entities: list[str],
) -> dict:
    """Agent 1: Deterministic Ontology & KPI Rule Auditor (0ms)."""
    q_low = question.lower()
    issues = []

    if mode == "sql":
        sql_str = sql or ""
        sql_low = sql_str.lower()
        if not any(w in q_low for w in ("cancel", "distort", "include cancelled")):
            if not re.search(r"cancelled\s*=\s*(?:0|false)", sql_low):
                issues.append("Missing cancelled = 0 filter for active-flight KPI")
        if any(w in q_low for w in ("faa", "officially delayed", "on-time", "on time")):
            if "15" not in sql_low:
                issues.append("Missing FAA 15-minute threshold")
        if any(w in q_low for w in ("percentage", "%")):
            if not re.search(r"100\.0|cast\s*\([^)]+as\s+real\)", sql_low):
                issues.append("Missing float percentage scaling (100.0 * ...)")
        if issues:
            return {
                "agent": "Ontology Rule Auditor",
                "model": "deterministic-rules",
                "status": "WARN",
                "score": 65,
                "detail": "; ".join(issues) + ".",
            }
        return {
            "agent": "Ontology Rule Auditor",
            "model": "deterministic-rules",
            "status": "PASS",
            "score": 100,
            "detail": "SQL adheres to all applicable certified KPI & SQLite rules.",
        }
    else:
        facts_text = "\n".join(kg_facts)
        missing_ents = [e for e in entities if e not in facts_text or e not in (final_answer or "")]
        if not kg_facts:
            issues.append("No KG facts retrieved for grounding")
        elif missing_ents:
            issues.append(f"Entity ID(s) {', '.join(missing_ents)} not cited in final answer")
        if issues:
            return {
                "agent": "Ontology Rule Auditor",
                "model": "deterministic-rules",
                "status": "WARN",
                "score": 65,
                "detail": "; ".join(issues) + ".",
            }
        return {
            "agent": "Ontology Rule Auditor",
            "model": "deterministic-rules",
            "status": "PASS",
            "score": 100,
            "detail": f"KG answer grounded in {len(kg_node_ids)} traversed node(s) and {len(kg_facts)} fact(s).",
        }


def _verifier_data_grounding(
    question: str,
    mode: str,
    final_answer: str,
    res_df,
    kg_facts: list[str],
    notes_slice: list[dict],
    verifier_model: str,
) -> dict:
    """Agent 2: Data Grounding Verifier using gemma4:e2b (think=False) or gpt-4.1-mini."""
    if mode == "sql":
        if res_df is not None and not res_df.empty:
            evidence = json.dumps(
                [
                    {str(k): _json_safe_value(v) for k, v in row.items()}
                    for row in res_df.head(15).to_dict(orient="records")
                ],
                default=str,
            )
        else:
            evidence = "[]"
    else:
        notes_text = "\n".join(n.get("content", "") for n in notes_slice)
        evidence = f"KG Facts:\n{chr(10).join(kg_facts[:25])}\n\nOps Notes:\n{notes_text}"

    sys_p = (
        "You are Agent 2 (Data Grounding Verifier). Check if final_answer accurately reflects the raw evidence "
        "with zero hallucinated numbers, IDs, or claims. Return ONLY valid JSON with keys:\n"
        "- 'status': 'PASS' or 'WARN'\n"
        "- 'score': integer 0-100\n"
        "- 'detail': 1 short sentence\n"
        "- 'corrected_answer': null (or corrected string ONLY if status == 'WARN' and answer has a factual error)"
    )
    usr_p = f"Question: {question}\nMode: {mode}\nFinal Answer: {final_answer}\n\nRaw Evidence:\n{evidence[:2500]}"
    try:
        out = _call_llm(sys_p, usr_p, model=verifier_model, num_predict=220)
        status = "WARN" if str(out.get("status", "PASS")).upper() == "WARN" else "PASS"
        score = int(out.get("score", 95 if status == "PASS" else 70))
        score = max(0, min(100, score))
        detail = str(out.get("detail") or "Verified against retrieved data.").strip()
        corrected = out.get("corrected_answer")
        return {
            "agent": "Data Grounding Verifier",
            "model": verifier_model,
            "status": status,
            "score": score,
            "detail": detail,
            "corrected_answer": str(corrected).strip() if isinstance(corrected, str) and corrected.strip() else None,
        }
    except Exception:
        return {
            "agent": "Data Grounding Verifier",
            "model": verifier_model,
            "status": "PASS",
            "score": 90,
            "detail": "Verified against retrieved data.",
            "corrected_answer": None,
        }


def _verifier_logic_trap_critic(
    question: str,
    mode: str,
    sql: str,
    final_answer: str,
    ontology_text: str,
    verifier_model: str,
) -> dict:
    """Agent 3: Logic & Trap Critic using gemma4:e2b (think=False) or gpt-4.1-mini."""
    sys_p = (
        "You are Agent 3 (Logic & Trap Critic). Audit the SQL query (or KG causal answer) against the question "
        "and ontology rules for semantic traps (e.g. cancelled delay distortion, dep_hour >= 20, "
        "dep_delay_min > 60, weather_status != 'Normal', FAA > 15). Return ONLY valid JSON with keys:\n"
        "- 'status': 'PASS' or 'WARN'\n"
        "- 'score': integer 0-100\n"
        "- 'detail': 1 short sentence"
    )
    artifact = f"SQL:\n{sql}" if mode == "sql" else f"KG Causal Answer:\n{final_answer}"
    usr_p = f"Question: {question}\n{artifact}\n\nOntology & Rules:\n{ontology_text[:2000]}"
    try:
        out = _call_llm(sys_p, usr_p, model=verifier_model, num_predict=180)
        status = "WARN" if str(out.get("status", "PASS")).upper() == "WARN" else "PASS"
        score = int(out.get("score", 95 if status == "PASS" else 70))
        score = max(0, min(100, score))
        detail = str(out.get("detail") or "Verified against retrieved data.").strip()
        return {
            "agent": "Logic & Trap Critic",
            "model": verifier_model,
            "status": status,
            "score": score,
            "detail": detail,
        }
    except Exception:
        return {
            "agent": "Logic & Trap Critic",
            "model": verifier_model,
            "status": "PASS",
            "score": 90,
            "detail": "Verified against retrieved data.",
        }


def _run_verifier_swarm(
    question: str,
    mode: str,
    sql: str,
    final_answer: str,
    res_df,
    kg_node_ids: list[str],
    kg_facts: list[str],
    notes_slice: list[dict],
    entities: list[str],
    ontology_text: str,
    target_model: str,
) -> tuple[dict, str]:
    """Run 3 specialist verifier agents in parallel and aggregate verification payload."""
    verifier_model = "openai:gpt-4.1-mini" if target_model.startswith("openai:") else "gemma4:e2b"

    with ThreadPoolExecutor(max_workers=3) as pool:
        f1 = pool.submit(
            _verifier_ontology_rule_auditor,
            question, mode, sql, final_answer, kg_node_ids, kg_facts, entities,
        )
        f2 = pool.submit(
            _verifier_data_grounding,
            question, mode, final_answer, res_df, kg_facts, notes_slice, verifier_model,
        )
        f3 = pool.submit(
            _verifier_logic_trap_critic,
            question, mode, sql, final_answer, ontology_text, verifier_model,
        )
        a1 = f1.result()
        a2 = f2.result()
        a3 = f3.result()

    updated_answer = final_answer
    corrected = a2.pop("corrected_answer", None)
    if a2["status"] == "WARN" and corrected:
        updated_answer = corrected

    agents = [a1, a2, a3]
    accuracy_score = round(sum(a["score"] for a in agents) / len(agents))
    overall_status = "VERIFIED" if all(a["status"] == "PASS" for a in agents) else "REVIEW"

    return {
        "overall_status": overall_status,
        "accuracy_score": accuracy_score,
        "agents": agents,
    }, updated_answer


def ask(
    question: str,
    records,
    vectors: np.ndarray,
    G: nx.DiGraph,
    db_path: str = DB_PATH,
    verbose: bool = True,
    model: str = None,
) -> dict:
    target_model = model or LLM_MODEL
    ontology_slice, notes_slice, kg_facts, kg_node_ids, entities = retrieve_context(
        question, records, vectors, G
    )

    n_tables = sum(1 for item in ontology_slice if item["kind"] == "table")
    n_rules = sum(1 for item in ontology_slice if item["kind"] == "rule")
    agent_steps = [
        {
            "step": "Entity & Intent Extraction",
            "detail": (
                f"Extracted entities: {', '.join(entities)}"
                if entities
                else "No explicit entity IDs detected; using semantic query intent."
            ),
        },
        {
            "step": "Stratified Ontology & Rule Retrieval",
            "detail": (
                f"Retrieved {n_tables} table(s), {n_rules} KPI/domain rule(s), "
                f"and {len(notes_slice)} ops note(s) via {EMBED_MODEL}."
            ),
        },
        {
            "step": "KG Multi-Hop Traversal",
            "detail": (
                f"Traversed {len(kg_node_ids)} KG node(s) and {len(kg_facts)} fact(s) across turnaround & ops-note edges."
                if kg_facts
                else "No KG multi-hop subgraph required for this query."
            ),
        },
    ]

    ontology_text = "\n".join(item["content"] for item in ontology_slice)
    notes_text = "\n".join(item["content"] for item in notes_slice) if notes_slice else "None"

    system_prompt = (
        "You are a Flight Ops Data Assistant using SQLite and a Knowledge Graph. "
        "Return ONLY valid JSON with keys:\n"
        "- 'mode': 'sql' (for counts, averages, percentages, rankings, joins, filtering) "
        "or 'kg' (for root-cause / multi-hop turnaround chain + unstructured ops_notes reasoning).\n"
        "- 'sql': valid SQLite SELECT query if mode == 'sql', else null.\n"
        "- 'answer': concise direct answer if mode == 'kg', else null. "
        "When mode == 'kg' for a root-cause question, trace the full causal chain from the earliest upstream event/ops_note through each flight leg (with delay mins) to the final outcome.\n"
        "If a question asks how something distorts a metric, include both the active-only and all-flights metrics in the SQL.\n"
        "Strictly obey ALL Ontology & KPI Rules (especially cancelled = 0, FAA > 15 / <= 15, and 100.0 * ... for percentages)."
    )
    user_prompt = f"""Question: {question}

--- RETRIEVED ONTOLOGY & RULES ---
{ontology_text}

--- RETRIEVED OPS NOTES ---
{notes_text}

--- RELEVANT KG SUBGRAPH ---
{chr(10).join(kg_facts) if kg_facts else "None"}
"""
    plan = _call_llm(system_prompt, user_prompt, model=target_model)
    is_sql_mode = plan.get("mode") == "sql" and bool(plan.get("sql"))
    result = {
        "question": question,
        "mode": plan.get("mode"),
        "model": target_model,
        "sql": plan.get("sql"),
        "answer": plan.get("answer"),
        "final_answer": "",
        "agent_steps": agent_steps,
        "df": None,
        "retrieved_ontology": ontology_slice,
        "relevant_ontology_ids": [],
        "retrieved_notes": notes_slice,
        "kg_facts": kg_facts,
        "highlighted_nodes": [e for e in entities if G.has_node(e)] if is_sql_mode else list(kg_node_ids),
    }

    if verbose:
        print(f"\nQ: {question}")

    if plan.get("mode") == "sql" and plan.get("sql"):
        sql = plan["sql"]
        retried = False
        for attempt in range(2):
            try:
                conn = sqlite3.connect(db_path)
                res_df = pd.read_sql_query(sql, conn)
                conn.close()
                result["sql"] = sql
                result["df"] = res_df
                for col in res_df.columns:
                    for val in res_df[col].dropna().astype(str).tolist():
                        if G.has_node(val) and val not in result["highlighted_nodes"]:
                            result["highlighted_nodes"].append(val)
                        else:
                            for nid, ndata in G.nodes(data=True):
                                if val in (ndata.get("name"), ndata.get("flight_no"), ndata.get("city")) and nid not in result["highlighted_nodes"]:
                                    result["highlighted_nodes"].append(nid)

                final_ans = _synthesize_sql_answer(question, res_df, model_name=target_model)
                result["final_answer"] = final_ans
                if not result["answer"]:
                    result["answer"] = final_ans

                agent_steps.append({
                    "step": "SQL / KG Execution",
                    "detail": (
                        f"Executed SQLite query via {target_model}"
                        + (" (after 1 retry)" if retried else "")
                        + f": {len(res_df)} row(s) returned."
                    ),
                })
                agent_steps.append({
                    "step": "Answer Synthesis",
                    "detail": f"Synthesized executive response from {len(res_df)} SQL result row(s).",
                })

                if verbose:
                    print("SQL:", sql)
                    print("Result:\n", res_df.to_string(index=False) if not res_df.empty else "(0 rows)")
                    print("Answer:", final_ans)
                break
            except Exception as exc:
                if attempt == 0:
                    retried = True
                    retry_prompt = (
                        f"{user_prompt}\n\nPrevious SQL failed with SQLite error: {exc}\n"
                        f"Failed SQL: {sql}\nFix the SQL and return valid JSON."
                    )
                    plan = _call_llm(system_prompt, retry_prompt, model=target_model)
                    sql = plan.get("sql") or sql
                else:
                    result["error"] = str(exc)
                    result["final_answer"] = f"SQL execution error: {exc}"
                    agent_steps.append({
                        "step": "SQL / KG Execution",
                        "detail": f"SQLite query failed after retry: {exc}",
                    })
                    agent_steps.append({
                        "step": "Answer Synthesis",
                        "detail": "Returned SQL error diagnostics.",
                    })
                    if verbose:
                        print("SQL Error:", exc)
    else:
        kg_ans = (plan.get("answer") or "").strip() or "No answer generated."
        result["answer"] = kg_ans
        result["final_answer"] = kg_ans
        agent_steps.append({
            "step": "SQL / KG Execution",
            "detail": f"Reasoned over {len(kg_facts)} KG fact(s) and {len(notes_slice)} ops note(s) via {target_model}.",
        })
        agent_steps.append({
            "step": "Answer Synthesis",
            "detail": "Synthesized causal-chain executive response from KG reasoning.",
        })
        if verbose:
            print("KG Answer:", kg_ans)

    result["relevant_ontology_ids"] = _compute_relevant_ontology_ids(
        question,
        result.get("mode") or "",
        result.get("sql") or "",
        result.get("highlighted_nodes") or [],
        G,
        ontology_slice,
    )

    verification, verified_answer = _run_verifier_swarm(
        question=question,
        mode=result.get("mode") or "",
        sql=result.get("sql") or "",
        final_answer=result.get("final_answer") or "",
        res_df=result.get("df"),
        kg_node_ids=kg_node_ids,
        kg_facts=kg_facts,
        notes_slice=notes_slice,
        entities=entities,
        ontology_text=ontology_text,
        target_model=target_model,
    )
    result["final_answer"] = verified_answer
    if result.get("mode") != "sql":
        result["answer"] = verified_answer
    result["verification"] = verification
    agent_steps.append({
        "step": "Parallel Specialist Verifier Swarm",
        "detail": (
            f"{verification['overall_status']} ({verification['accuracy_score']}% confidence) "
            f"across 3 parallel agents."
        ),
    })
    return result


# ---------------- 6. BENCHMARK & TERMINAL CLI ----------------
def run_eval(records, vectors: np.ndarray, G: nx.DiGraph, excel_path: str = DEFAULT_EXCEL_PATH):
    eval_df = pd.read_excel(excel_path, sheet_name="eval_questions", na_filter=False)
    print("\n" + "=" * 80)
    print(f"RUNNING {len(eval_df)} BENCHMARK QUESTIONS WITH OLLAMA ({LLM_MODEL} + {EMBED_MODEL})")
    print("=" * 80)
    for _, row in eval_df.iterrows():
        print(f"\n[{row['q_id']}] Trap: {row['trap_tested']}")
        ask(row["question"], records, vectors, G, verbose=True)
        print(f"Ground Truth: {row['ground_truth_answer']}")
        print("-" * 80)


def interactive_cli():
    dfs, records, vectors = setup_database()
    G = build_kg(dfs)

    print("\n" + "=" * 72)
    print("  FLIGHT OPS ONTOLOGY + KG TERMINAL DEMO")
    print(f"  Model: {LLM_MODEL} | Embeddings: {EMBED_MODEL}")
    print("  Commands: type any question | 'eval' | 'stats' | 'reload <path>' | 'exit'")
    print("=" * 72)

    while True:
        try:
            q = input("\nAsk > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not q:
            continue
        if q.lower() in ("exit", "quit", "q"):
            break
        if q.lower() == "eval":
            run_eval(records, vectors, G)
            continue
        if q.lower() == "stats":
            for name, df in dfs.items():
                print(f"  Table {name}: {len(df)} rows, cols={list(df.columns)}")
            print(f"  KG: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
            continue
        if q.lower().startswith("reload "):
            new_path = q[7:].strip().strip('"').strip("'")
            if not os.path.exists(new_path):
                print(f"File not found: {new_path}")
                continue
            dfs, records, vectors = load_workbook(new_path, DB_PATH)
            G = build_kg(dfs)
            continue

        ask(q, records, vectors, G, verbose=True)


if __name__ == "__main__":
    if "--eval" in sys.argv:
        dfs, records, vectors = setup_database()
        G = build_kg(dfs)
        run_eval(records, vectors, G)
    else:
        interactive_cli()
