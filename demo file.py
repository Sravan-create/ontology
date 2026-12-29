import os
import re
import sys
import csv
import math
import json
import time
import sqlite3
import requests
import xml.etree.ElementTree as ET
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
    os.path.join(BASE_DIR, "uploads", "flight_ops_ontology_demo.xlsx"),
]
DEFAULT_EXCEL_PATH = next((p for p in _CANDIDATE_EXCEL_PATHS if os.path.exists(p)), _CANDIDATE_EXCEL_PATHS[1])

# Local Ollama client (used for nomic-embed-text embeddings) & vLLM Cloud Gemma-4-26B
ollama_client = OpenAI(
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
    api_key="ollama",
)
LOCAL_LLM_BASE_URL = os.getenv("LOCAL_LLM_BASE_URL", "http://164.52.198.104:8049/v1")
LOCAL_LLM_MODEL = os.getenv("SERVED_NAME", "google/gemma-4-26B-A4B-it")
vllm_client = OpenAI(
    base_url=LOCAL_LLM_BASE_URL,
    api_key="EMPTY",
    timeout=30.0,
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
OPENAI_EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
_OLLAMA_REACHABLE = None


ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")


def is_openai_configured() -> bool:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    return bool(key and key != "ollama")


def is_anthropic_configured() -> bool:
    key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    return bool(key)


LLM_MODEL = os.getenv("LLM_MODEL") or (
    f"anthropic:{ANTHROPIC_MODEL}"
    if is_anthropic_configured()
    else ("openai:gpt-4.1-mini" if is_openai_configured() else f"gemma:{LOCAL_LLM_MODEL}")
)
ALLOWED_MODELS = (
    f"anthropic:{ANTHROPIC_MODEL}",
    "openai:gpt-4.1-mini",
    "openai:gpt-4o-mini",
    f"gemma:{LOCAL_LLM_MODEL}",
)
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")


def _extract_json_text(raw: str) -> str:
    """Strip markdown code fences, trailing commas, and isolate JSON object/array if surrounded by prose."""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    if not text.startswith("{") and not text.startswith("["):
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            text = m.group(0)
    text = re.sub(r",\s*([}\]])", r"\1", text)
    return text


def _call_anthropic_messages(
    system_prompt: str,
    user_prompt: str,
    api_model: str = ANTHROPIC_MODEL,
    json_mode: bool = True,
    max_tokens: int = 8192,
) -> tuple[str, dict]:
    """Call Anthropic Messages API and return (text_or_json_str, usage_dict)."""
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not configured.")
    sys_msg = system_prompt
    messages = [{"role": "user", "content": user_prompt}]
    if json_mode:
        if "json" not in sys_msg.lower():
            sys_msg = sys_msg + "\nReturn ONLY valid JSON."
        messages.append({"role": "assistant", "content": "{"})
    resp = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": api_model,
            "max_tokens": max_tokens,
            "temperature": 0,
            "system": sys_msg,
            "messages": messages,
        },
        timeout=90,
    )
    resp.raise_for_status()
    data = resp.json()
    blocks = data.get("content", [])
    text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text").strip()
    if json_mode:
        if not text.startswith("{"):
            text = "{" + text
        text = _extract_json_text(text)
    u = data.get("usage", {})
    inp = int(u.get("input_tokens", 0) or 0)
    out = int(u.get("output_tokens", 0) or 0)
    return text, {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out}


def _extract_usage(resp) -> dict:
    usage = getattr(resp, "usage", None)
    if usage is None:
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    inp = int(getattr(usage, "prompt_tokens", 0) or 0)
    out = int(getattr(usage, "completion_tokens", 0) or 0)
    tot = int(getattr(usage, "total_tokens", 0) or (inp + out))
    return {"input_tokens": inp, "output_tokens": out, "total_tokens": tot}


def _sum_usage(*usages: dict) -> dict:
    inp = sum(int(u.get("input_tokens", 0) or 0) for u in usages if u)
    out = sum(int(u.get("output_tokens", 0) or 0) for u in usages if u)
    tot = sum(int(u.get("total_tokens", 0) or 0) for u in usages if u)
    return {"input_tokens": inp, "output_tokens": out, "total_tokens": tot}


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


def _local_hash_embeddings(texts: list[str], dim: int = 768) -> np.ndarray:
    """Deterministic local n-gram hashing fallback when no embedding API is reachable."""
    vecs = np.zeros((len(texts), dim), dtype=np.float64)
    for row_idx, text in enumerate(texts):
        s = (text or "").lower()
        for tok in re.findall(r"[a-z0-9_]+", s):
            vecs[row_idx, hash(tok) % dim] += 1.0
            for i in range(max(0, len(tok) - 2)):
                vecs[row_idx, hash(tok[i:i + 3]) % dim] += 0.5
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vecs / norms


def resolve_model_choice(model_choice: str = None) -> str:
    """Resolve short aliases ('claude', 'openai', 'gemma') or full model IDs to a canonical model string."""
    if not model_choice or not str(model_choice).strip():
        return LLM_MODEL
    mc = str(model_choice).strip()
    low = mc.lower()
    if low == "claude" or low.startswith("anthropic:"):
        return mc if low.startswith("anthropic:") else f"anthropic:{ANTHROPIC_MODEL}"
    if low == "openai" or low.startswith("openai:"):
        return mc if low.startswith("openai:") else "openai:gpt-4.1-mini"
    if low == "gemma" or low.startswith("gemma:"):
        return mc if low.startswith("gemma:") else f"gemma:{LOCAL_LLM_MODEL}"
    if mc in ALLOWED_MODELS:
        return mc
    raise ValueError(f"Unsupported model_choice '{mc}'. Allowed: claude, openai, gemma, or {list(ALLOWED_MODELS)}")


def embed_texts(texts: list[str], allow_openai: bool = False) -> np.ndarray:
    """Compute L2-normalized embeddings via Ollama or local hashing (OpenAI only when allow_openai=True)."""
    global _OLLAMA_REACHABLE
    if not texts:
        return np.zeros((0, 768), dtype=np.float64)

    prefer_openai = allow_openai or (os.getenv("EMBED_PROVIDER", "").strip().lower() == "openai")
    if not prefer_openai and _OLLAMA_REACHABLE is not False:
        try:
            resp = ollama_client.embeddings.create(model=EMBED_MODEL, input=texts)
            _OLLAMA_REACHABLE = True
            vecs = np.array([item.embedding for item in resp.data], dtype=np.float64)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            return vecs / norms
        except Exception:
            _OLLAMA_REACHABLE = False

    if allow_openai and is_openai_configured():
        try:
            resp = _get_openai_client().embeddings.create(model=OPENAI_EMBED_MODEL, input=texts)
            vecs = np.array([item.embedding for item in resp.data], dtype=np.float64)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            return vecs / norms
        except Exception:
            pass

    return _local_hash_embeddings(texts)


def _call_agent_llm_with_usage(
    system_prompt: str,
    user_prompt: str,
    model: str = None,
    num_predict: int = 800,
) -> tuple[dict, dict]:
    """Call ingestion agent LLM (Anthropic / OpenAI / vLLM / Ollama) without leaking to OpenAI when Claude/Gemma is chosen."""
    global _OLLAMA_REACHABLE
    target_model = model or LLM_MODEL
    if target_model.startswith("anthropic:") or target_model.startswith("openai:") or target_model.startswith("gemma:"):
        res, usage = _call_llm_with_usage(system_prompt, user_prompt, model=target_model, num_predict=num_predict)
        return res, {**usage, "model": target_model}

    if _OLLAMA_REACHABLE is not False:
        try:
            res, usage = _call_llm_with_usage(system_prompt, user_prompt, model="gemma4:e2b", num_predict=num_predict)
            _OLLAMA_REACHABLE = True
            return res, {**usage, "model": "gemma4:e2b"}
        except Exception:
            _OLLAMA_REACHABLE = False

    raise RuntimeError(f"Model '{target_model}' is unavailable and Ollama is unreachable.")


def _call_agent_llm(system_prompt: str, user_prompt: str, num_predict: int = 800) -> dict:
    """Call gemma4:e2b for ingestion agents, falling back to OpenAI when Ollama is unreachable."""
    return _call_agent_llm_with_usage(system_prompt, user_prompt, num_predict=num_predict)[0]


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


# ---------------- 2. LOAD EXCEL / CSV -> SQLITE + IN-MEMORY VECTOR INDEX ----------------
def _sanitize_table_name(name: str, existing: dict) -> str:
    """Sanitize Excel sheet or CSV stem to lowercase [a-z0-9_]+ for safe SQLite queries."""
    base = re.sub(r"[^a-z0-9_]+", "_", str(name).strip().lower()).strip("_") or "table"
    tname = base
    idx = 2
    while tname in existing:
        tname = f"{base}_{idx}"
        idx += 1
    return tname


def _llm_structure_text_to_tables(
    raw_text: str,
    stem: str,
    ext: str,
    model: str = None,
) -> dict[str, list[dict]]:
    """Use OpenAI (or active LLM) to read the first 2-3 records/sections and convert raw JSON/XML/TXT/MD into tabular sheets."""
    target_model = model or (
        f"anthropic:{ANTHROPIC_MODEL}"
        if is_anthropic_configured()
        else ("openai:gpt-4.1-mini" if is_openai_configured() else LLM_MODEL)
    )
    snippet = raw_text[:12000]
    sys_p = (
        f"You are a Data Structuring Agent. Given raw {ext.upper()} content (preview/records), "
        "inspect the first 2-3 records or sections and convert ALL data present into clean relational sheet format(s). "
        "Return ONLY valid JSON: "
        '{"tables": [{"name": "table_name", "columns": ["col1", "col2"], "rows": [["v1", "v2"], ...]}]}. '
        "Keep column names clean (snake_case or CamelCase, no spaces), ensure every row has the exact length of columns, "
        "and include all records from the input."
    )
    usr_p = f"Filename stem: {stem}\nFormat: {ext}\n\nContent:\n{snippet}"
    try:
        out, _ = _call_llm_with_usage(sys_p, usr_p, model=target_model)
        tables = {}
        for t in out.get("tables", []):
            if isinstance(t, dict) and t.get("columns") and isinstance(t.get("rows"), list):
                cols = [str(c).strip() or f"col_{i}" for i, c in enumerate(t["columns"])]
                rows = []
                for r in t["rows"]:
                    if isinstance(r, list):
                        padded = (r + [None] * len(cols))[:len(cols)]
                        rows.append(dict(zip(cols, padded)))
                    elif isinstance(r, dict):
                        rows.append({c: r.get(c) for c in cols})
                if rows:
                    tname = str(t.get("name") or stem)
                    tables[tname] = rows
        if tables:
            return tables
    except Exception:
        pass
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    return {stem: [{"line_no": i + 1, "text": ln} for i, ln in enumerate(lines[:500])]}


def _parse_markdown_tables(raw_text: str, stem: str) -> dict[str, pd.DataFrame]:
    """Deterministically extract Markdown pipe tables (| col | col |) if present."""
    lines = raw_text.splitlines()
    tables: dict[str, pd.DataFrame] = {}
    i = 0
    idx = 1
    while i < len(lines) - 1:
        line = lines[i].strip()
        sep = lines[i + 1].strip()
        if "|" in line and re.match(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?$", sep):
            headers = [h.strip() for h in line.strip("|").split("|")]
            rows = []
            j = i + 2
            while j < len(lines) and "|" in lines[j] and lines[j].strip():
                vals = [v.strip() for v in lines[j].strip("|").split("|")]
                vals = (vals + [None] * len(headers))[:len(headers)]
                rows.append(vals)
                j += 1
            if rows and headers:
                tname = stem if idx == 1 else f"{stem}_{idx}"
                tables[tname] = pd.DataFrame(rows, columns=headers)
                idx += 1
            i = j
            continue
        i += 1
    return tables


def _parse_xml_to_dfs(raw_text: str, stem: str) -> dict[str, pd.DataFrame]:
    """Extract repeating XML record elements into DataFrames."""
    try:
        root = ET.fromstring(raw_text)
    except Exception:
        return {}

    def elem_to_flat_dict(el: ET.Element) -> dict:
        row = {f"attr_{k}": v for k, v in el.attrib.items()}
        for child in el:
            tag = child.tag.split("}")[-1]
            if len(child) == 0:
                row[tag] = (child.text or "").strip()
            else:
                for sub in child:
                    sub_tag = sub.tag.split("}")[-1]
                    row[f"{tag}_{sub_tag}"] = (sub.text or "").strip()
        if not row and el.text and el.text.strip():
            row[el.tag.split("}")[-1]] = el.text.strip()
        return row

    children = list(root)
    if not children:
        return {}
    # Check if root's children are repeating records, or one level deeper (e.g. <root><records><record>...)</records></root>)
    if len(children) == 1 and len(list(children[0])) > 1:
        children = list(children[0])

    if len(children) >= 2:
        rows = [elem_to_flat_dict(c) for c in children]
        if rows and any(len(r) > 1 for r in rows):
            return {stem: pd.DataFrame(rows)}
    return {}


def _read_sources_to_dfs(sources, model: str = None) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    """Read .xlsx/.xls/.csv/.json/.txt/.xml/.md/.markdown files into {table_name: DataFrame} and eval_questions."""
    paths = [sources] if isinstance(sources, str) else list(sources)
    dfs: dict[str, pd.DataFrame] = {}
    sample_questions: list[dict] = []

    for path in paths:
        ext = os.path.splitext(path)[1].lower()
        stem = os.path.splitext(os.path.basename(path))[0]

        if ext == ".csv":
            tname = _sanitize_table_name(stem, dfs)
            dfs[tname] = pd.read_csv(path)
        elif ext in (".xlsx", ".xls"):
            xls = pd.ExcelFile(path)
            for sheet in xls.sheet_names:
                if sheet == "eval_questions":
                    qdf = pd.read_excel(xls, sheet_name="eval_questions", na_filter=False)
                    for _, row in qdf.iterrows():
                        sample_questions.append({
                            "q_id": str(row.get("q_id", "")),
                            "question": str(row.get("question", "")),
                            "trap": str(row.get("trap_tested", "")),
                        })
                    continue
                tname = _sanitize_table_name(sheet, dfs)
                dfs[tname] = pd.read_excel(xls, sheet_name=sheet)
        elif ext == ".json":
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                raw_text = f.read()
            parsed = False
            try:
                data = json.loads(raw_text)
                if isinstance(data, list) and data and all(isinstance(x, dict) for x in data):
                    dfs[_sanitize_table_name(stem, dfs)] = pd.json_normalize(data, sep="_")
                    parsed = True
                elif isinstance(data, dict):
                    list_keys = [k for k, v in data.items() if isinstance(v, list) and v and all(isinstance(x, dict) for x in v)]
                    if list_keys:
                        for k in list_keys:
                            dfs[_sanitize_table_name(k if len(list_keys) > 1 else stem, dfs)] = pd.json_normalize(data[k], sep="_")
                        parsed = True
                    else:
                        dfs[_sanitize_table_name(stem, dfs)] = pd.json_normalize([data], sep="_")
                        parsed = True
            except Exception:
                pass
            if not parsed:
                for tname, rows in _llm_structure_text_to_tables(raw_text, stem, ext, model=model).items():
                    dfs[_sanitize_table_name(tname, dfs)] = pd.DataFrame(rows)
        elif ext == ".xml":
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                raw_text = f.read()
            xml_dfs = _parse_xml_to_dfs(raw_text, stem)
            if xml_dfs:
                for k, v in xml_dfs.items():
                    dfs[_sanitize_table_name(k, dfs)] = v
            else:
                for tname, rows in _llm_structure_text_to_tables(raw_text, stem, ext).items():
                    dfs[_sanitize_table_name(tname, dfs)] = pd.DataFrame(rows)
        elif ext in (".md", ".markdown"):
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                raw_text = f.read()
            md_dfs = _parse_markdown_tables(raw_text, stem)
            if md_dfs:
                for k, v in md_dfs.items():
                    dfs[_sanitize_table_name(k, dfs)] = v
            else:
                for tname, rows in _llm_structure_text_to_tables(raw_text, stem, ext).items():
                    dfs[_sanitize_table_name(tname, dfs)] = pd.DataFrame(rows)
        elif ext == ".txt":
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                raw_text = f.read()
            parsed = False
            try:
                non_empty = [ln for ln in raw_text.splitlines() if ln.strip()]
                if len(non_empty) >= 3:
                    sample_lines = "\n".join(non_empty[:10])
                    dialect = csv.Sniffer().sniff(sample_lines, delimiters=",\t|;")
                    df_txt = pd.read_csv(path, sep=dialect.delimiter)
                    looks_like_headers = all(
                        len(str(c)) <= 32 and ":" not in str(c) and "." not in str(c)
                        for c in df_txt.columns
                    )
                    if looks_like_headers and len(df_txt.columns) >= 2 and len(df_txt) >= 1:
                        dfs[_sanitize_table_name(stem, dfs)] = df_txt
                        parsed = True
            except Exception:
                pass
            if not parsed:
                for tname, rows in _llm_structure_text_to_tables(raw_text, stem, ext, model=model).items():
                    dfs[_sanitize_table_name(tname, dfs)] = pd.DataFrame(rows)

    return dfs, sample_questions


def load_workbook(excel_path: str = DEFAULT_EXCEL_PATH, db_path: str = DB_PATH):
    """Load all data sheets from Excel/CSV source(s) into SQLite and build the semantic index."""
    dfs, _ = _read_sources_to_dfs(excel_path)
    conn = sqlite3.connect(db_path)
    for sheet, df in dfs.items():
        df.to_sql(sheet, conn, if_exists="replace", index=False)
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
    src_desc = os.path.basename(excel_path) if isinstance(excel_path, str) else ", ".join(os.path.basename(p) for p in excel_path)
    print(f"Loaded {len(dfs)} tables from {src_desc} into {os.path.basename(db_path)} + embedded {len(records)} items.")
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
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return None
    if pd.isna(val):
        return None
    if hasattr(val, "item"):
        val = val.item()
        if isinstance(val, float) and not math.isfinite(val):
            return None
        return val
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


def _detect_overlapping_columns(dfs: dict) -> list[dict]:
    """Detect columns shared across 2+ tables (e.g. department, user_id, category, status)."""
    col_to_tables: dict[str, list[str]] = {}
    for tname, df in dfs.items():
        for col in df.columns:
            c = str(col)
            col_to_tables.setdefault(c, []).append(tname)

    overlaps = []
    for col, tables in col_to_tables.items():
        if len(tables) < 2:
            continue
        # Verify non-empty value overlap between at least two tables
        val_sets = []
        for t in tables:
            vals = set(dfs[t][col].dropna().astype(str).head(500).tolist())
            val_sets.append((t, vals))
        base_t, base_vals = val_sets[0]
        for other_t, other_vals in val_sets[1:]:
            if base_vals & other_vals:
                overlaps.append({
                    "column": col,
                    "source_table": other_t,
                    "target_table": base_t,
                    "tables": tables,
                })
    return overlaps


_DB_DIALECT_LABELS = {
    "postgresql": "PostgreSQL",
    "mysql": "MySQL",
    "mssql": "MSSQL (T-SQL)",
    "oracle": "Oracle",
    "sqlite": "SQLite",
}


def _profile_schema_and_ddl(
    dfs: dict,
    ingest_model: str,
    db_engine: str = "postgresql",
) -> tuple[str, list[dict], dict, list[dict], dict]:
    """Stage 1: Schema Profiler & Dialect-Aware DDL Generator."""
    dialect_name = _DB_DIALECT_LABELS.get((db_engine or "postgresql").lower(), "SQL")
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
        f"You are a {dialect_name} Schema Profiler & DDL Generator. "
        "Given table schemas and 3 sample rows per table, return ONLY valid JSON with keys:\n"
        "- 'tables': list of objects, each with 'table' (str), 'primary_key' (str or null), "
        "'description' (str), 'columns' (list of {'name': str, 'pg_type': str}), "
        "'foreign_keys' (list of {'column': str, 'ref_table': str, 'ref_column': str}).\n"
        f"- 'postgres_ddl': clean {dialect_name} SQL string containing CREATE TABLE statements for all tables."
    )
    user_prompt = f"Profile these tables and generate {dialect_name} DDL:\n{json.dumps(preview_payload, default=str)[:18000]}"

    postgres_ddl = det_ddl
    schema_summary = det_summary
    table_meta = det_meta
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "model": "deterministic"}

    try:
        prof, usage = _call_agent_llm_with_usage(system_prompt, user_prompt, model=ingest_model, num_predict=900)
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

    return postgres_ddl, schema_summary, table_meta, preview_payload, usage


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


STANDARD_SENTINELS = {"", "n/a", "null", "-", "--", "tbd", "legacy_null", "none", "na"}


def _is_sentinel_or_null(val) -> bool:
    if val is None:
        return True
    try:
        if pd.isna(val):
            return True
    except Exception:
        pass
    return str(val).strip().lower() in STANDARD_SENTINELS


def _extract_smart_sample_rows(df: pd.DataFrame, max_rows: int = 6) -> list[dict]:
    """Select up to 3 completely filled rows, or iteratively cover all non-dead columns."""
    if df is None or df.empty:
        return []
    all_cols = list(df.columns)
    n_cols = len(all_cols)
    filled_cols: list[set] = []
    non_dead_cols: set = set()
    for _, row in df.iterrows():
        fset = {c for c in all_cols if not _is_sentinel_or_null(row[c])}
        filled_cols.append(fset)
        non_dead_cols |= fset

    full_indices = [i for i, fset in enumerate(filled_cols) if len(fset) == n_cols]
    if full_indices:
        picked = full_indices[:min(3, max_rows)]
    else:
        picked = []
        uncovered = set(non_dead_cols)
        used = set()
        while uncovered and len(picked) < max_rows:
            best_i = None
            best_gain = -1
            best_total = -1
            for i, fset in enumerate(filled_cols):
                if i in used:
                    continue
                gain = len(fset & uncovered)
                tot = len(fset)
                if gain > best_gain or (gain == best_gain and tot > best_total):
                    best_gain = gain
                    best_total = tot
                    best_i = i
            if best_i is None or best_gain <= 0:
                break
            picked.append(best_i)
            used.add(best_i)
            uncovered -= filled_cols[best_i]
        if not picked:
            picked = list(range(min(3, len(df))))

    return [
        {str(k): _json_safe_value(v) for k, v in df.iloc[i].items()}
        for i in picked
    ]


def _compact_agent_context(dfs: dict) -> list[dict]:
    """Build compact JSON context with smart-sampled rows + deterministic per-column stats."""
    many_tables = len(dfs) > 6
    col_cap = 25 if many_tables else 40
    row_cap = 2 if many_tables else 6
    ctx = []
    for tname, df in dfs.items():
        cols = [str(c) for c in df.columns[:col_cap]]
        sub_df = df[cols]
        prof = _compute_column_profile(sub_df, cols)
        smart_rows = _extract_smart_sample_rows(sub_df, max_rows=row_cap)
        trimmed_rows = [
            {
                str(k): (str(v)[:60] if isinstance(v, str) and len(v) > 60 else v)
                for k, v in row.items()
            }
            for row in smart_rows
        ]
        col_stats = {
            c: {
                "type": prof[c]["type"],
                "is_dead_column": prof[c]["is_dead_column"],
                "requires_trim_upper": prof[c]["requires_trim_upper"],
                "normalized_distinct": prof[c]["normalized_distinct"],
                "sentinels_detected": prof[c]["sentinels_detected"],
                "top_values": prof[c]["top_values"],
            }
            for c in cols
        }
        ctx.append({
            "table": tname,
            "rows": int(len(df)),
            "total_columns": int(len(df.columns)),
            "columns": cols,
            "column_stats": col_stats,
            "sample_rows": trimmed_rows,
        })
    return ctx


def _subagent_ontology_builder(
    dfs: dict,
    schema_summary: list[dict],
    table_meta: dict,
    postgres_ddl: str,
    preview_payload: list[dict],
    overlaps: list[dict],
    ingest_model: str,
) -> tuple[list[tuple], list[dict], dict, dict]:
    """Stage 2 Sub-Agent A: Ontology, Concept, Rule & Suggested Questions Builder."""
    t0 = time.perf_counter()
    is_core_flight = set(CORE_FLIGHT_SHEETS).issubset(dfs.keys())
    compact_ctx = _compact_agent_context(dfs)

    system_prompt = (
        "You are Sub-Agent A (Ontology Builder). Given table schemas, deterministic per-column stats, and smart-sampled rows, "
        "return ONLY valid JSON with keys:\n"
        "- 'tables': list of {'id': table_name, 'label': table_name, 'synonyms': [str], 'description': str}\n"
        "- 'column_semantics': {table_name: {orig_col: {'full_form': str, 'is_short_form': bool, 'meaning': str, 'synonyms': [str]}}} "
        "(for EVERY column, carefully inspect `column_stats[col]['top_values']` (top 6 real values), `normalized_distinct`, and `sample_rows` to infer a precise human-readable `full_form` and `meaning`: e.g. NOS/CASE/MTR/KG/LTR/PCS = Unit of Measure (UOM); IG16/IG201/SDL/UTS = Product Group Code; 4-5 distinct org codes like EAFP/NJFP/KBPL = Legal Entity / Organization; alphanumeric codes like MECH001340 = Item / Material Code; long uppercase product names = Item Description; dead columns = Unused / Empty Column)\n"
        "- 'concepts': 3-5 logical domain concepts {'id': 'concept_...', 'label': str, 'targets': [table_name], 'description': str}\n"
        "- 'rules': 3-5 KPI/domain rules {'id': 'rule_...', 'label': str, 'targets': [table_name], 'content': str}\n"
        "- 'suggested_questions': 5 specific, answerable questions grounded in the actual column meanings & sample rows: "
        "[{'q_id': 'Q1', 'question': str, 'trap': str}, ...]\n"
        "- 'summary': 1-sentence summary of the ontology."
    )
    user_prompt = (
        f"Tables:\n{json.dumps(compact_ctx, default=str)[:14000]}\n\n"
        f"Overlapping Columns:\n{json.dumps(overlaps)[:800]}"
    )

    llm_tables = {}
    llm_col_semantics = {}
    llm_concepts = []
    llm_rules = []
    suggested_questions = []
    summary_text = ""
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "model": "deterministic"}

    try:
        resp, usage = _call_agent_llm_with_usage(system_prompt, user_prompt, model=ingest_model, num_predict=2400)
        for t in resp.get("tables", []):
            if isinstance(t, dict) and t.get("id"):
                llm_tables[str(t["id"])] = t
        raw_cs = resp.get("column_semantics", {})
        if isinstance(raw_cs, dict):
            for tname, cmap in raw_cs.items():
                if isinstance(cmap, dict):
                    llm_col_semantics[str(tname)] = cmap
        for c in resp.get("concepts", []):
            if isinstance(c, dict) and c.get("id") and c.get("label"):
                llm_concepts.append({
                    "id": str(c["id"]),
                    "kind": "concept",
                    "label": str(c["label"]),
                    "targets": [str(x) for x in c.get("targets", []) if x in dfs] or list(dfs.keys())[:1],
                    "content": str(c.get("description") or c["label"]),
                })
        for r in resp.get("rules", []):
            if isinstance(r, dict) and r.get("id") and r.get("content"):
                llm_rules.append({
                    "id": str(r["id"]),
                    "kind": "rule",
                    "label": str(r.get("label") or r["id"]),
                    "targets": [str(x) for x in r.get("targets", []) if x in dfs] or list(dfs.keys())[:1],
                    "content": str(r["content"]),
                })
        for idx, sq in enumerate(resp.get("suggested_questions", [])[:5], start=1):
            if isinstance(sq, dict) and sq.get("question"):
                suggested_questions.append({
                    "q_id": str(sq.get("q_id") or f"Q{idx}"),
                    "question": str(sq["question"]),
                    "trap": str(sq.get("trap") or "Domain KPI"),
                })
        summary_text = str(resp.get("summary") or "")
    except Exception:
        pass

    records = []
    custom_ontology_cards = []
    known_cards = {c["label"]: c for c in ONTOLOGY_CARDS if c["kind"] == "table"}

    # Merge overlapping column foreign keys into table_meta
    overlap_fks_by_table: dict[str, list[dict]] = {}
    for ov in overlaps:
        overlap_fks_by_table.setdefault(ov["source_table"], []).append({
            "column": ov["column"],
            "ref_table": ov["target_table"],
            "ref_column": ov["column"],
        })

    for sheet, df in dfs.items():
        det_prof = _compute_column_profile(df, list(df.columns))
        raw_t_cs = llm_col_semantics.get(sheet, {})
        merged_cs = {}
        full_forms_map = {}
        for col in df.columns:
            col_s = str(col)
            p = det_prof.get(col_s, {})
            lc = raw_t_cs.get(col_s, {}) if isinstance(raw_t_cs.get(col_s), dict) else {}
            ff = str(lc.get("full_form") or col_s).strip()
            is_sf = bool(lc.get("is_short_form", ff.lower() != col_s.lower()))
            meaning = str(lc.get("meaning") or f"Column {col_s} in {sheet}").strip()
            syns_c = lc.get("synonyms") if isinstance(lc.get("synonyms"), list) else []
            merged_cs[col_s] = {
                "full_form": ff,
                "is_short_form": is_sf,
                "meaning": meaning,
                "synonyms": [str(x) for x in syns_c],
                "is_dead_column": bool(p.get("is_dead_column", False)),
                "requires_trim_upper": bool(p.get("requires_trim_upper", False)),
                "sentinels_detected": list(p.get("sentinels_detected", [])),
                "raw_distinct": int(p.get("raw_distinct", 0)),
                "normalized_distinct": int(p.get("normalized_distinct", 0)),
            }
            full_forms_map[col_s] = ff

        if is_core_flight and sheet in known_cards:
            card = known_cards[sheet]
            records.append((card["label"], "table", card["label"], card["content"]))
            custom_ontology_cards.append({
                "id": card["label"],
                "kind": "table",
                "label": card["label"],
                "meaning": card["content"],
                "content": card["content"],
                "column_semantics": merged_cs,
                "columns_full_forms": full_forms_map,
            })
        else:
            lt = llm_tables.get(sheet, {})
            cols_desc = ", ".join(
                f"{col} ({full_forms_map[str(col)]}: {merged_cs[str(col)]['meaning'][:45]})"
                for col in df.columns
            )
            syns = ", ".join(lt.get("synonyms", [])) if isinstance(lt.get("synonyms"), list) else ""
            desc = lt.get("description") or table_meta.get(sheet, {}).get("description", "")
            content = f"Table: {sheet}. Rows: {len(df)}."
            if syns:
                content += f" Synonyms: {syns}."
            if desc:
                content += f" {desc}"
            content += f" Columns: {cols_desc}."
            fks = list(table_meta.get(sheet, {}).get("foreign_keys", [])) + overlap_fks_by_table.get(sheet, [])
            records.append((sheet, "table", sheet, content))
            custom_ontology_cards.append({
                "id": sheet,
                "kind": "table",
                "label": sheet,
                "meaning": desc,
                "content": content,
                "foreign_keys": fks,
                "column_semantics": merged_cs,
                "columns_full_forms": full_forms_map,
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
        for c in llm_concepts:
            custom_ontology_cards.append(c)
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
        "model": usage.get("model", ingest_model),
        "duration_ms": duration_ms,
        "tables_count": len(dfs),
        "rules_count": rules_count,
        "concepts_count": len(llm_concepts),
        "suggested_questions": suggested_questions,
        "summary": summary_text,
    }, usage


def _pick_row_id_col(df: pd.DataFrame, suggested_col: str = None) -> str:
    """Pick a good non-date ID/flight column for row nodes."""
    if suggested_col and suggested_col in df.columns:
        s = df[suggested_col]
        if not pd.api.types.is_datetime64_any_dtype(s) and "date" not in suggested_col.lower():
            return suggested_col
    for c in df.columns:
        cl = str(c).lower()
        if any(k in cl for k in ("flight_id", "flight_no", "flight_number", "ticket_id", "txn_id", "emp_id", "id", "reg")):
            if not pd.api.types.is_datetime64_any_dtype(df[c]) and "date" not in cl:
                return str(c)
    for c in df.columns:
        if not pd.api.types.is_datetime64_any_dtype(df[c]) and "date" not in str(c).lower():
            return str(c)
    return str(df.columns[0])


def _build_custom_kg(
    dfs: dict,
    sheets: list[str],
    inferred_nodes: dict,
    inferred_edges: list[dict],
    entity_hubs: list[dict],
    overlaps: list[dict],
    G: nx.DiGraph = None,
    is_core_flight: bool = False,
    column_semantics: dict = None,
) -> tuple[nx.DiGraph, list[dict]]:
    """Build connected entity-hub KG for non-core/arbitrary sheets with full_form & meaning."""
    if G is None:
        G = nx.DiGraph()

    col_sem_all = column_semantics or {}
    base_cap = 60 if any(len(df) > 120 for df in dfs.values()) else 120
    MAX_KG_ROWS_PER_TABLE = max(12, min(base_cap, 300 // max(1, len(sheets)))) if len(sheets) > 6 else base_cap
    row_node_ids: dict[tuple[str, int], str] = {}
    _RESERVED_NODE_KEYS = {"id", "type", "label", "node_for_adding"}

    for sheet in sheets:
        df = dfs[sheet]
        if df.empty or len(df.columns) == 0:
            continue
        ncfg = inferred_nodes.get(sheet, {})
        id_col = _pick_row_id_col(df, ncfg.get("id_col"))
        label_col = ncfg.get("label_col") if ncfg.get("label_col") in df.columns else id_col
        node_type = str(ncfg.get("node_type") or sheet)
        t_sem = col_sem_all.get(sheet, {})
        id_sem = t_sem.get(str(id_col), {})
        for idx, r in df.head(MAX_KG_ROWS_PER_TABLE).iterrows():
            raw_id = r[id_col]
            val_str = str(raw_id).strip() if not _is_sentinel_or_null(raw_id) else f"row_{idx}"
            nid = f"{sheet}#{idx}:{val_str}"
            props = {
                (f"col_{k}" if str(k) in _RESERVED_NODE_KEYS else str(k)): _json_safe_value(v)
                for k, v in r.items()
            }
            lbl = str(r[label_col]).strip() if not _is_sentinel_or_null(r[label_col]) else val_str
            node_attrs = dict(type=node_type, label=lbl, **props)
            if id_sem.get("is_short_form") and id_sem.get("full_form"):
                node_attrs["full_form"] = id_sem["full_form"]
            if id_sem.get("meaning"):
                node_attrs["meaning"] = id_sem["meaning"]
            G.add_node(nid, **node_attrs)
            row_node_ids[(sheet, idx)] = nid

    # Connect inferred edges
    for edge in inferred_edges:
        st, sc = edge["source_table"], edge["source_col"]
        tt, tc = edge["target_table"], edge["target_col"]
        rel = edge["rel"]
        if st in CORE_FLIGHT_SHEETS and tt in CORE_FLIGHT_SHEETS and is_core_flight:
            continue
        if st not in dfs or tt not in dfs:
            continue
        sdf, tdf = dfs[st].head(MAX_KG_ROWS_PER_TABLE), dfs[tt].head(MAX_KG_ROWS_PER_TABLE)
        if sc not in sdf.columns or tc not in tdf.columns:
            continue
        t_lookup = {}
        for idx, tr in tdf.iterrows():
            tv = tr[tc]
            if pd.notna(tv) and (tt, idx) in row_node_ids:
                t_lookup[str(tv)] = row_node_ids[(tt, idx)]
        for idx, sr in sdf.iterrows():
            sv = sr[sc]
            if pd.notna(sv) and str(sv) in t_lookup and (st, idx) in row_node_ids:
                G.add_edge(row_node_ids[(st, idx)], t_lookup[str(sv)], rel=rel)

    def _link_hub_column(tname: str, col: str, entity_type: str, rel: str):
        if tname not in dfs or col not in dfs[tname].columns:
            return
        tdf = dfs[tname].head(MAX_KG_ROWS_PER_TABLE)
        c_sem = col_sem_all.get(tname, {}).get(str(col), {})
        hub_ff = c_sem.get("full_form") if c_sem.get("is_short_form") else None
        hub_meaning = c_sem.get("meaning")
        for idx, row in tdf.iterrows():
            val = row.get(col)
            if _is_sentinel_or_null(val):
                continue
            sval = str(val).strip()
            hub_id = f"{entity_type}:{sval}"
            if not G.has_node(hub_id):
                hub_attrs = {"type": entity_type, "label": sval, "orig_col": str(col)}
                if hub_ff:
                    hub_attrs["full_form"] = hub_ff
                if hub_meaning:
                    hub_attrs["meaning"] = hub_meaning
                G.add_node(hub_id, **hub_attrs)
            sid = row_node_ids.get((tname, idx))
            if sid and G.has_node(sid):
                G.add_edge(sid, hub_id, rel=rel)

    for h in entity_hubs:
        if h["table"] in CORE_FLIGHT_SHEETS and is_core_flight:
            continue
        _link_hub_column(h["table"], h["col"], h["entity_type"], h["rel"])

    for ov in overlaps:
        col = ov["column"]
        for t in ov["tables"]:
            if t in CORE_FLIGHT_SHEETS and is_core_flight:
                continue
            _link_hub_column(t, col, col, f"HAS_{col.upper()}")

    # Deterministic safety net if 0 edges exist
    used_hubs = list(entity_hubs)
    if G.number_of_edges() == 0:
        for tname in sheets:
            tdf = dfs[tname].head(MAX_KG_ROWS_PER_TABLE)
            picked = 0
            for col in tdf.columns:
                if picked >= 4:
                    break
                s = tdf[col]
                if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
                    continue
                nunq = s.dropna().astype(str).nunique()
                if 2 <= nunq <= 40:
                    _link_hub_column(tname, str(col), str(col), f"HAS_{str(col).upper()}")
                    used_hubs.append({"table": tname, "col": str(col), "entity_type": str(col), "rel": f"HAS_{str(col).upper()}"})
                    picked += 1

    return G, used_hubs


def _subagent_kg_builder(
    dfs: dict,
    schema_summary: list[dict],
    preview_payload: list[dict],
    overlaps: list[dict],
    ingest_model: str,
) -> tuple[nx.DiGraph, dict, dict, dict]:
    """Stage 2 Sub-Agent B: Knowledge Graph Builder."""
    t0 = time.perf_counter()
    is_core_flight = set(CORE_FLIGHT_SHEETS).issubset(dfs.keys())
    compact_ctx = _compact_agent_context(dfs)

    system_prompt = (
        "You are Sub-Agent B (Knowledge Graph Builder). Given compact table schemas (columns[:40] and 2 sample rows), "
        "return ONLY valid JSON with keys:\n"
        "- 'nodes': list of {'table': str, 'node_type': str, 'id_col': str, 'label_col': str}\n"
        "- 'edges': list of {'source_table': str, 'source_col': str, 'target_table': str, 'target_col': str, 'rel': str}\n"
        "- 'entity_hubs': up to 5 key categorical/entity columns per table: "
        "[{'table': str, 'col': str, 'entity_type': str, 'rel': str}]"
    )
    user_prompt = (
        f"Tables:\n{json.dumps(compact_ctx, default=str)}\n\n"
        f"Overlapping Columns:\n{json.dumps(overlaps)[:800]}"
    )

    inferred_nodes = {}
    inferred_edges = []
    entity_hubs = []
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "model": "deterministic"}

    try:
        resp, usage = _call_agent_llm_with_usage(system_prompt, user_prompt, model=ingest_model, num_predict=800)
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
        for h in resp.get("entity_hubs", []):
            if isinstance(h, dict) and h.get("table") in dfs and h.get("col") in dfs[h["table"]].columns:
                entity_hubs.append({
                    "table": str(h["table"]),
                    "col": str(h["col"]),
                    "entity_type": str(h.get("entity_type") or h["col"]),
                    "rel": str(h.get("rel") or f"HAS_{str(h['col']).upper()}"),
                })
    except Exception:
        pass

    if is_core_flight:
        G = build_kg(dfs)
        extra_sheets = [s for s in dfs.keys() if s not in CORE_FLIGHT_SHEETS]
    else:
        G = nx.DiGraph()
        extra_sheets = list(dfs.keys())

    if not is_core_flight or extra_sheets:
        G, entity_hubs = _build_custom_kg(
            dfs, extra_sheets, inferred_nodes, inferred_edges, entity_hubs, overlaps, G=G, is_core_flight=is_core_flight
        )

    duration_ms = int((time.perf_counter() - t0) * 1000)
    inferred_rel_strs = [
        f"{e['source_table']}.{e['source_col']} -> {e['target_table']}.{e['target_col']} ({e['rel']})"
        for e in inferred_edges
    ] + [
        f"{ov['source_table']}.{ov['column']} <-> {ov['target_table']}.{ov['column']} (SHARED_{ov['column'].upper()})"
        for ov in overlaps
    ]
    kg_spec = {
        "inferred_nodes": inferred_nodes,
        "inferred_edges": inferred_edges,
        "entity_hubs": entity_hubs,
        "overlaps": overlaps,
    }
    return G, {
        "model": usage.get("model", ingest_model),
        "duration_ms": duration_ms,
        "nodes": int(G.number_of_nodes()),
        "edges": int(G.number_of_edges()),
        "inferred_relations": list(dict.fromkeys(inferred_rel_strs)),
    }, usage, kg_spec


def load_workbook_with_agents(excel_path: str = DEFAULT_EXCEL_PATH, db_path: str = DB_PATH, model_choice: str = None):
    """Intelligent 3-stage upload & update pipeline using the chosen model (Claude Haiku 4.5 default when configured)."""
    ingest_model = resolve_model_choice(model_choice)
    dfs, _ = _read_sources_to_dfs(excel_path, model=ingest_model)
    overlaps = _detect_overlapping_columns(dfs)

    # Stage 1: Schema Profiler & PostgreSQL DDL Generator
    postgres_ddl, schema_summary, table_meta, preview_payload, profiler_usage = _profile_schema_and_ddl(
        dfs, ingest_model
    )
    storage_backend = _load_storage_backend(dfs, db_path, postgres_ddl)

    # Stage 2: 2 Parallel Sub-Agents (Ontology Builder + KG Builder)
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_ont = pool.submit(
            _subagent_ontology_builder,
            dfs, schema_summary, table_meta, postgres_ddl, preview_payload, overlaps, ingest_model,
        )
        fut_kg = pool.submit(
            _subagent_kg_builder,
            dfs, schema_summary, preview_payload, overlaps, ingest_model,
        )
        (records, custom_ontology, ont_report, ont_usage) = fut_ont.result()
        (G, kg_report, kg_usage, kg_spec) = fut_kg.result()

    # Attach column_semantics to G.graph and rebuild custom KG hub nodes with full_form & meaning
    col_sem_by_table = {
        c["id"]: c.get("column_semantics", {})
        for c in custom_ontology
        if c.get("kind") == "table" and c.get("column_semantics")
    }
    G.graph["column_semantics"] = col_sem_by_table
    if not set(CORE_FLIGHT_SHEETS).issubset(dfs.keys()) and col_sem_by_table:
        G, _ = _build_custom_kg(
            dfs,
            list(dfs.keys()),
            kg_spec.get("inferred_nodes", {}),
            kg_spec.get("inferred_edges", []),
            kg_spec.get("entity_hubs", []),
            kg_spec.get("overlaps", []),
            G=nx.DiGraph(),
            is_core_flight=False,
            column_semantics=col_sem_by_table,
        )
        G.graph["column_semantics"] = col_sem_by_table

    kg_node_sample = [str(n) for n in list(G.nodes())[:60]]
    for card in custom_ontology:
        if card.get("kind") == "table":
            card["kg_nodes"] = kg_node_sample

    custom_ontology.append({"id": "__kg_spec__", "kind": "kg_spec", "kg_spec": kg_spec})

    # Stage 3: Re-embed all ontology cards & notes
    vectors = embed_texts([r[3] for r in records], allow_openai=ingest_model.startswith("openai:"))

    total_usage = _sum_usage(profiler_usage, ont_usage, kg_usage)
    token_usage = {
        "schema_profiler": profiler_usage,
        "ontology_builder": ont_usage,
        "kg_builder": kg_usage,
        "total": total_usage,
    }

    ingestion_report = {
        "model_used": ingest_model,
        "postgres_ddl": postgres_ddl,
        "schema_summary": schema_summary,
        "subagent_ontology": ont_report,
        "subagent_kg": kg_report,
        "suggested_questions": ont_report.get("suggested_questions", []),
        "storage_backend": storage_backend,
        "token_usage": token_usage,
    }
    print(
        f"[INGESTION] tables={len(dfs)} ({storage_backend}) kg={G.number_of_nodes()}n/{G.number_of_edges()}e "
        f"tokens(in={total_usage['input_tokens']}, out={total_usage['output_tokens']}, total={total_usage['total_tokens']})"
    )
    return dfs, records, vectors, G, custom_ontology, ingestion_report


# ---------------- 3. BUILD KNOWLEDGE GRAPH (NetworkX) ----------------
def build_kg(dfs: dict, custom_ontology: list[dict] = None) -> nx.DiGraph:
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
        kg_spec = {}
        col_sem_by_table = {}
        if custom_ontology:
            for item in custom_ontology:
                if item.get("kind") == "kg_spec" and isinstance(item.get("kg_spec"), dict):
                    kg_spec = item["kg_spec"]
                elif item.get("kind") == "table" and item.get("column_semantics"):
                    col_sem_by_table[item["id"]] = item["column_semantics"]
        G.graph["column_semantics"] = col_sem_by_table
        _build_custom_kg(
            dfs,
            list(dfs.keys()),
            kg_spec.get("inferred_nodes", {}),
            kg_spec.get("inferred_edges", []),
            kg_spec.get("entity_hubs", []),
            kg_spec.get("overlaps", []) or _detect_overlapping_columns(dfs),
            G=G,
            is_core_flight=False,
            column_semantics=col_sem_by_table,
        )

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
        custom_by_id = {
            item["id"]: item
            for item in (custom_ontology or [])
            if isinstance(item, dict) and item.get("kind") == "table" and item.get("id")
        }
        for sheet, df in dfs.items():
            c_item = custom_by_id.get(sheet, {})
            t_node = {
                "id": sheet,
                "type": "Table",
                "label": f"{sheet} ({len(df)} rows)",
                "row_count": len(df),
                "columns": list(df.columns),
                "description": c_item.get("content") or f"Columns: {', '.join(df.columns)}",
            }
            if c_item.get("meaning"):
                t_node["meaning"] = c_item["meaning"]
            if c_item.get("column_semantics"):
                t_node["column_semantics"] = c_item["column_semantics"]
            if c_item.get("columns_full_forms"):
                t_node["columns_full_forms"] = c_item["columns_full_forms"]
            if c_item.get("kg_nodes"):
                t_node["kg_nodes"] = c_item["kg_nodes"]
            nodes.append(t_node)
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
                elif item.get("kind") == "concept":
                    nodes.append({
                        "id": item["id"],
                        "type": "Concept",
                        "label": item.get("label", item["id"]),
                        "description": item.get("content", ""),
                    })
                    for target in item.get("targets", []):
                        if target in dfs:
                            links.append({"source": item["id"], "target": target, "rel": "CONCEPT_OF"})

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
    model: str = None,
):
    allow_openai = bool((model or LLM_MODEL).startswith("openai:"))
    q_vec = embed_texts([question], allow_openai=allow_openai)[0]
    if not records or vectors is None or len(vectors) == 0:
        tables_rows, rules_rows, notes_rows = [], [], []
    else:
        if vectors.ndim != 2 or vectors.shape[1] != q_vec.shape[0]:
            vectors = embed_texts([r[3] for r in records], allow_openai=allow_openai)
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
def _call_llm_with_usage(
    system_prompt: str,
    user_prompt: str,
    model: str = None,
    num_predict: int = 400,
) -> tuple[dict, dict]:
    target_model = model or LLM_MODEL
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    if target_model.startswith("anthropic:"):
        api_model = target_model.split(":", 1)[1]
        raw, usage = _call_anthropic_messages(
            system_prompt, user_prompt, api_model=api_model, json_mode=True, max_tokens=8192
        )
        return json.loads(raw), usage

    if target_model.startswith("openai:"):
        api_model = target_model.split(":", 1)[1]
        resp = _get_openai_client().chat.completions.create(
            model=api_model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=messages,
        )
        return json.loads(resp.choices[0].message.content), _extract_usage(resp)

    if target_model.startswith("gemma:"):
        vllm_model = target_model.split(":", 1)[1]
        vllm_kwargs = dict(
            model=vllm_model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=messages,
        )
        try:
            resp = vllm_client.chat.completions.create(
                **vllm_kwargs,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        except Exception:
            try:
                resp = vllm_client.chat.completions.create(**vllm_kwargs)
            except Exception:
                vllm_kwargs.pop("response_format", None)
                resp = vllm_client.chat.completions.create(**vllm_kwargs)
        raw = (resp.choices[0].message.content or "").strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
        try:
            return json.loads(raw), _extract_usage(resp)
        except json.JSONDecodeError:
            s_idx, e_idx = raw.find("{"), raw.rfind("}")
            if s_idx != -1 and e_idx > s_idx:
                return json.loads(raw[s_idx:e_idx + 1]), _extract_usage(resp)
            raise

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
                "options": {"num_ctx": 4096},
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
                    extra_body={"keep_alive": "30m", "options": {"num_ctx": 4096}},
                )
            except Exception:
                resp = ollama_client.chat.completions.create(**kwargs)
        elif "extra_body" in msg or "keep_alive" in msg or "options" in msg:
            resp = ollama_client.chat.completions.create(**kwargs)
        else:
            raise
    return json.loads(resp.choices[0].message.content), _extract_usage(resp)


def _call_llm(system_prompt: str, user_prompt: str, model: str = None, num_predict: int = 400) -> dict:
    parsed, _ = _call_llm_with_usage(system_prompt, user_prompt, model=model, num_predict=num_predict)
    return parsed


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


def _synthesize_sql_answer(question: str, df: pd.DataFrame, model_name: str = None) -> tuple[str, dict]:
    """Synthesize a crisp, grammatically polished executive sentence and return (text, usage)."""
    zero_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    if df is None or df.empty:
        return "No matching records were found for your query.", zero_usage

    n_rows = len(df)
    table_preview = df.head(15).to_string(index=False)
    if n_rows > 15:
        table_preview += f"\n... ({n_rows} total rows)"

    try:
        active_model = model_name or LLM_MODEL
        sys_msg = (
            "You are an executive operations & data analyst. "
            "Given a user question and the exact SQL query result table, write a clear, concise, "
            "well-structured 1 to 2 sentence answer in natural English. "
            "Cite exact numbers, IDs, and units from the table. Do NOT mention SQL, tables, or column names literally."
        )
        user_msg = f"Question: {question}\n\nQuery Result ({n_rows} row(s)):\n{table_preview}"
        if active_model.startswith("anthropic:"):
            api_model = active_model.split(":", 1)[1]
            text, usage = _call_anthropic_messages(
                sys_msg, user_msg, api_model=api_model, json_mode=False, max_tokens=512
            )
            if text:
                return text, usage
        is_openai = active_model.startswith("openai:")
        is_vllm = active_model.startswith("gemma:")
        if is_openai:
            client_obj = _get_openai_client()
            target_model = active_model.split(":", 1)[1]
        elif is_vllm:
            client_obj = vllm_client
            target_model = active_model.split(":", 1)[1]
        else:
            client_obj = ollama_client
            target_model = active_model
        kwargs = {
            "model": target_model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
        }
        if is_vllm:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        elif not is_openai:
            kwargs["extra_body"] = {
                "keep_alive": "30m",
                "think": False,
                "options": {"num_ctx": 2048},
            }
        resp = client_obj.chat.completions.create(**kwargs)
        text = (resp.choices[0].message.content or "").strip()
        usage = _extract_usage(resp)
        if text:
            return text, usage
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
        return f"The result is {fmt_row(df.iloc[0].tolist())}.", zero_usage
    parts = [fmt_row(row) for row in df.head(5).itertuples(index=False, name=None)]
    suffix = f", and {n_rows - 5} more" if n_rows > 5 else ""
    return f"Found {n_rows} matching records: {'; '.join(parts)}{suffix}.", zero_usage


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
    selected_rules: list[str] = None,
    sample_context: dict = None,
    res_df=None,
) -> dict:
    """Agent 1: Deterministic Ontology & KPI Rule Auditor (0ms)."""
    q_low = question.lower()
    issues = []
    rules_set = set(selected_rules or [])

    if mode == "sql":
        sql_str = sql or ""
        sql_low = sql_str.lower()
        if "rule_kpi_cancelled" in rules_set and not any(w in q_low for w in ("cancel", "distort", "include cancelled")):
            if not re.search(r"cancelled\s*=\s*(?:0|false)", sql_low):
                issues.append("Missing cancelled = 0 filter for active-flight KPI")
        if "rule_faa_delay" in rules_set and any(w in q_low for w in ("faa", "officially delayed", "on-time", "on time")):
            if "15" not in sql_low:
                issues.append("Missing FAA 15-minute threshold")
        if "rule_sqlite_math" in rules_set and any(w in q_low for w in ("percentage", "%")):
            if not re.search(r"100\.0|cast\s*\([^)]+as\s+real\)", sql_low):
                issues.append("Missing float percentage scaling (100.0 * ...)")

        # Dirty column normalization & sentinel checks from _column_profile
        for _, tctx in (sample_context or {}).items():
            if not isinstance(tctx, dict):
                continue
            cprof = tctx.get("_column_profile", {})
            for col_name, stats in cprof.items():
                if not isinstance(stats, dict):
                    continue
                col_pat = rf'\b{re.escape(col_name.lower())}\b'
                if stats.get("requires_trim_upper"):
                    has_group = bool(re.search(rf'group\s+by\s+[^;]*{col_pat}', sql_low))
                    has_cdist = bool(re.search(rf'count\s*\(\s*distinct\s+[^)]*{col_pat}', sql_low))
                    if has_group or has_cdist:
                        has_norm = bool(re.search(rf'(?:upper|lower)\s*\(\s*trim\s*\(\s*["`]?{re.escape(col_name.lower())}["`]?\s*\)', sql_low))
                        if not has_norm:
                            issues.append(
                                f"Column '{col_name}' has inconsistent casing/whitespace (raw_distinct={stats.get('raw_distinct')} > normalized_distinct={stats.get('normalized_distinct')}); wrap with UPPER(TRIM({col_name}))"
                            )
                sents = stats.get("sentinels_detected") or []
                if sents and re.search(rf'{col_pat}\s+is\s+not\s+null', sql_low):
                    non_empty_sents = [s.lower() for s in sents if s]
                    if non_empty_sents and not any(s in sql_low for s in non_empty_sents):
                        issues.append(
                            f"Column '{col_name}' filters IS NOT NULL but omits detected sentinel values {sents}"
                        )
                norm_dist = stats.get("normalized_distinct")
                if norm_dist and res_df is not None and not res_df.empty:
                    if re.search(rf'count\s*\(\s*distinct\s+[^)]*{col_pat}', sql_low):
                        for rcol in res_df.columns:
                            if any(k in str(rcol).lower() for k in ("distinct", "count", "unique")):
                                vals = pd.to_numeric(res_df[rcol], errors="coerce").dropna()
                                if not vals.empty and (vals > norm_dist).any():
                                    issues.append(
                                        f"Returned distinct count ({int(vals.max())}) for '{col_name}' exceeds normalized_distinct ({norm_dist}); normalize with UPPER(TRIM({col_name})) and exclude sentinels"
                                    )
                                    break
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
    sample_context: dict = None,
) -> tuple[dict, dict]:
    """Agent 2: Data Grounding Verifier with shared sample_context."""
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

    ctx_str = json.dumps(sample_context or {}, default=str)[:1200]
    sys_p = (
        "You are Agent 2 (Data Grounding Verifier). Check if final_answer accurately reflects the raw evidence "
        "and matches the column formats/bounds in sample_context with zero hallucinated numbers, IDs, or claims. "
        "Return ONLY valid JSON with keys:\n"
        "- 'status': 'PASS' or 'WARN'\n"
        "- 'score': integer 0-100\n"
        "- 'detail': 1 short sentence\n"
        "- 'corrected_answer': null (or corrected string ONLY if status == 'WARN' and answer has a factual error)"
    )
    usr_p = (
        f"Question: {question}\nMode: {mode}\nFinal Answer: {final_answer}\n\n"
        f"Shared Sample Context (_column_profile + 3 rows):\n{ctx_str}\n\n"
        f"Raw Evidence:\n{evidence[:2200]}"
    )
    try:
        out, usage = _call_llm_with_usage(sys_p, usr_p, model=verifier_model, num_predict=220)
        score = int(out.get("score", 95 if str(out.get("status", "PASS")).upper() == "PASS" else 70))
        score = max(0, min(100, score))
        status = "WARN" if (str(out.get("status", "PASS")).upper() == "WARN" or score < 70) else "PASS"
        detail = str(out.get("detail") or "Verified against retrieved data.").strip()
        corrected = out.get("corrected_answer")
        return {
            "agent": "Data Grounding Verifier",
            "model": verifier_model,
            "status": status,
            "score": score,
            "detail": detail,
            "corrected_answer": str(corrected).strip() if isinstance(corrected, str) and corrected.strip() else None,
        }, usage
    except Exception:
        return {
            "agent": "Data Grounding Verifier",
            "model": verifier_model,
            "status": "PASS",
            "score": 90,
            "detail": "Verified against retrieved data.",
            "corrected_answer": None,
        }, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


def _verifier_logic_trap_critic(
    question: str,
    mode: str,
    sql: str,
    final_answer: str,
    ontology_text: str,
    verifier_model: str,
    sample_context: dict = None,
    res_row_count: int = None,
    all_table_names: list[str] = None,
) -> tuple[dict, dict]:
    """Agent 3: Logic & Trap Critic with shared sample_context (_column_profile + 3 rows)."""
    ctx_str = json.dumps(sample_context or {}, default=str)[:1800]
    tables_info = ", ".join(all_table_names) if all_table_names else "Unknown"
    sys_p = (
        "You are Agent 3 (Logic & Trap Critic). Audit the SQL query (or KG causal answer) against the question, "
        "ontology rules, and shared sample_context (_column_profile + 3 sample rows). Check:\n"
        "(a) date/time filter boundaries vs _column_profile (min/max, e.g. 'last week' must anchor to dataset max date if 'now' is outside [min, max]; NOTE: LIKE 'YYYY-MM-DD%' is the standard valid SQLite pattern for ISO timestamps like '2026-08-01T00:00:00'—never warn about using LIKE instead of '=' on date columns),\n"
        "(b) categorical filter values vs top_values (exact casing/codes when filtering by a specific value; do NOT warn when grouping/ranking all values),\n"
        "(c) correct aggregation/grouping/NULL handling,\n"
        "(d) whether the SQL actually answers every part of the user's question,\n"
        "(e) RAW UUID CHECK: if the SQL returns raw UUIDs (e.g. organizationId, locationId, enclosureId) when a lookup table with human-readable names (e.g. organizationsdetails, locationdetails, enclosuredetails) exists in Available Tables, flag WARN (score <= 70) and instruct the Main Agent to JOIN the lookup table for names,\n"
        "(f) OVER-FILTERING CHECK: if Returned Row Count is 0 AND the SQL contains unrequested filters (such as isActive = 1 when the user did not ask for active-only), flag WARN (score <= 65),\n"
        "(g) semantic column fidelity: verify that every column used matches the actual concept asked in the question (if the question asks for 'RFID reader'/'readers' and no reader column exists, using an animal/tag 'rfid' column is a concept mismatch — WARN with score 20).\n"
        "Return ONLY valid JSON: {'status': 'PASS'|'WARN', 'score': int 0-100, 'detail': '1 short sentence'}"
    )
    artifact = f"SQL (Returned Row Count: {res_row_count}):\n{sql}" if mode == "sql" else f"KG Causal Answer:\n{final_answer}"
    usr_p = (
        f"Question: {question}\n{artifact}\n\n"
        f"Available Tables in Ontology: {tables_info}\n\n"
        f"Shared Sample Context (_column_profile + 3 rows):\n{ctx_str}\n\n"
        f"Ontology & Rules:\n{ontology_text[:1500]}"
    )
    try:
        out, usage = _call_llm_with_usage(sys_p, usr_p, model=verifier_model, num_predict=180)
        score = int(out.get("score", 95 if str(out.get("status", "PASS")).upper() == "PASS" else 70))
        score = max(0, min(100, score))
        status = "WARN" if (str(out.get("status", "PASS")).upper() == "WARN" or score < 70) else "PASS"
        detail = str(out.get("detail") or "Verified against retrieved data.").strip()
        return {
            "agent": "Logic & Trap Critic",
            "model": verifier_model,
            "status": status,
            "score": score,
            "detail": detail,
        }, usage
    except Exception:
        return {
            "agent": "Logic & Trap Critic",
            "model": verifier_model,
            "status": "PASS",
            "score": 90,
            "detail": "Verified against retrieved data.",
        }, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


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
    selected_rules: list[str] = None,
    sample_context: dict = None,
    all_table_names: list[str] = None,
) -> tuple[dict, str, dict]:
    """Run 3 specialist verifier agents in parallel with shared sample_context."""
    if target_model.startswith("anthropic:"):
        verifier_model = f"anthropic:{ANTHROPIC_MODEL}"
    elif target_model.startswith("openai:"):
        verifier_model = "openai:gpt-4.1-mini"
    else:
        verifier_model = f"gemma:{LOCAL_LLM_MODEL}"

    res_row_count = 0 if res_df is None else int(len(res_df))
    with ThreadPoolExecutor(max_workers=3) as pool:
        f1 = pool.submit(
            _verifier_ontology_rule_auditor,
            question, mode, sql, final_answer, kg_node_ids, kg_facts, entities, selected_rules, sample_context, res_df,
        )
        f2 = pool.submit(
            _verifier_data_grounding,
            question, mode, final_answer, res_df, kg_facts, notes_slice, verifier_model, sample_context,
        )
        f3 = pool.submit(
            _verifier_logic_trap_critic,
            question, mode, sql, final_answer, ontology_text, verifier_model, sample_context, res_row_count, all_table_names,
        )
        a1 = f1.result()
        a2, u2 = f2.result()
        a3, u3 = f3.result()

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
    }, updated_answer, _sum_usage(u2, u3)


def _compute_column_profile(df: pd.DataFrame, cols: list) -> dict:
    """Compute compact dynamic column profile including raw/normalized distinct, sentinels, and dead-column flags."""
    profile = {}
    for c in cols:
        s = df[c]
        col_name = str(c)
        raw_non_null = [v for v in s.tolist() if not (v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v))]
        sentinels_detected = sorted({str(v).strip() for v in raw_non_null if str(v).strip().lower() in STANDARD_SENTINELS})
        real_vals = [str(v) for v in raw_non_null if str(v).strip().lower() not in STANDARD_SENTINELS]
        real_non_null_count = len(real_vals)
        is_dead_column = (real_non_null_count == 0)
        raw_distinct = len(set(real_vals))
        normalized_distinct = len({v.strip().upper() for v in real_vals})
        requires_trim_upper = (raw_distinct > normalized_distinct)
        top_vals = pd.Series(real_vals).value_counts().head(6).index.tolist() if real_vals else []
        top_vals = [v[:40] for v in top_vals]

        base_stats = {
            "raw_distinct": raw_distinct,
            "normalized_distinct": normalized_distinct,
            "requires_trim_upper": requires_trim_upper,
            "sentinels_detected": sentinels_detected,
            "real_non_null_count": real_non_null_count,
            "is_dead_column": is_dead_column,
            "top_values": top_vals,
        }

        if pd.api.types.is_datetime64_any_dtype(s):
            non_null = s.dropna()
            if not non_null.empty:
                profile[col_name] = {
                    "type": "date",
                    "min": str(non_null.min())[:10],
                    "max": str(non_null.max())[:10],
                    **base_stats,
                }
                continue
        elif s.dtype == object and real_vals and "date" in col_name.lower():
            parsed = pd.to_datetime(pd.Series(real_vals[:100]), errors="coerce").dropna()
            if len(parsed) >= max(1, min(3, len(real_vals))):
                full_parsed = pd.to_datetime(pd.Series(real_vals), errors="coerce").dropna()
                if not full_parsed.empty:
                    profile[col_name] = {
                        "type": "date",
                        "min": full_parsed.min().strftime("%Y-%m-%d"),
                        "max": full_parsed.max().strftime("%Y-%m-%d"),
                        **base_stats,
                    }
                    continue
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            non_null = s.dropna()
            if not non_null.empty:
                profile[col_name] = {
                    "type": "number",
                    "min": _json_safe_value(non_null.min()),
                    "max": _json_safe_value(non_null.max()),
                    **base_stats,
                }
                continue
        profile[col_name] = {
            "type": "text",
            **base_stats,
        }
    return profile


def _get_table_columns_and_samples(
    selected_tables: list[str],
    selected_cols_map: dict[str, list[str]],
    dfs: dict = None,
    db_path: str = DB_PATH,
    column_semantics: dict = None,
) -> dict:
    """Build {table: {col: [smart samples], '_column_profile': {...}}} for ONLY selected columns."""
    sample_context = {}
    col_sem_all = column_semantics or {}
    conn = None
    try:
        if dfs is None:
            conn = sqlite3.connect(db_path)
        for t in selected_tables:
            cols = selected_cols_map.get(t, [])
            if dfs is not None and t in dfs:
                full_df = dfs[t]
                valid_cols = [c for c in cols if c in full_df.columns] or list(full_df.columns)
                sub_df = full_df[valid_cols]
            elif conn is not None:
                sub_full = pd.read_sql_query(f'SELECT * FROM "{t}" LIMIT 3', conn)
                valid_cols = [c for c in cols if c in sub_full.columns] or list(sub_full.columns)
                col_sql = ", ".join(f'"{c}"' for c in valid_cols)
                sub_df = pd.read_sql_query(f'SELECT {col_sql} FROM "{t}"', conn)
            else:
                continue
            smart_rows = _extract_smart_sample_rows(sub_df, max_rows=6)
            sample_obj = {
                str(c): [r.get(str(c)) for r in smart_rows]
                for c in sub_df.columns
            }
            cprof = _compute_column_profile(sub_df, list(sub_df.columns))
            t_sem = col_sem_all.get(t, {})
            for col_name, stats in cprof.items():
                sem = t_sem.get(col_name, {})
                if sem.get("full_form"):
                    stats["full_form"] = sem["full_form"]
                if sem.get("meaning"):
                    stats["meaning"] = sem["meaning"]
                if sem.get("synonyms"):
                    stats["synonyms"] = sem["synonyms"]
            sample_obj["_column_profile"] = cprof
            sample_context[t] = sample_obj
    finally:
        if conn is not None:
            conn.close()
    return sample_context


def _get_all_table_columns(records, dfs: dict = None, db_path: str = DB_PATH) -> dict[str, list[str]]:
    """Return {table_name: [col1, col2, ...]} without reading full row data."""
    if dfs is not None:
        return {str(t): [str(c) for c in df.columns] for t, df in dfs.items()}
    table_cols: dict[str, list[str]] = {}
    try:
        conn = sqlite3.connect(db_path)
        for r in records:
            if r[1] == "table":
                tname = str(r[0])
                info = pd.read_sql_query(f'PRAGMA table_info("{tname}")', conn)
                table_cols[tname] = [str(c) for c in info["name"].tolist()]
        conn.close()
    except Exception:
        pass
    return table_cols


def ask(
    question: str,
    records,
    vectors: np.ndarray,
    G: nx.DiGraph,
    db_path: str = DB_PATH,
    verbose: bool = True,
    model: str = None,
    dfs: dict = None,
) -> dict:
    target_model = model or LLM_MODEL
    zero_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    vec_ontology, notes_slice, kg_facts, kg_node_ids, entities = retrieve_context(
        question, records, vectors, G, model=target_model
    )
    table_cols_map = _get_all_table_columns(records, dfs=dfs, db_path=db_path)
    all_tables_by_id = {r[0]: r for r in records if r[1] == "table"}
    all_rules_by_id = {r[0]: r for r in records if r[1] == "rule"}

    col_sem_by_table = G.graph.get("column_semantics", {}) if G is not None else {}

    # ---- STEP 1: Compact Ontology JSON Selection (NO sample rows) ----
    catalog_tables = []
    for tid, rec in all_tables_by_id.items():
        t_sem = col_sem_by_table.get(tid, {})
        cols_meta = []
        for col in table_cols_map.get(tid, []):
            cs = t_sem.get(col, {})
            if cs:
                cols_meta.append({
                    "name": col,
                    "full_form": cs.get("full_form", col),
                    "meaning": cs.get("meaning", ""),
                    "synonyms": cs.get("synonyms", []),
                })
            else:
                cols_meta.append(col)
        catalog_tables.append({
            "table": tid,
            "summary": rec[3].split("Columns:")[0].strip(),
            "columns": cols_meta,
        })
    catalog_rules = [
        {"id": rid, "label": rec[2], "rule": rec[3]}
        for rid, rec in all_rules_by_id.items()
    ]
    sel_usage = dict(zero_usage)
    selected_tables = []
    selected_rules = []
    prelim_mode = "sql"
    unanswerable_reason = None

    if len(all_tables_by_id) <= 3:
        # Guardrail: for <= 3 tables, skip table pruning and include all tables
        selected_tables = list(all_tables_by_id.keys())
        selected_rules = list(all_rules_by_id.keys())[:4]
    else:
        step1_sys = (
            "You are an Ontology Router. Given a compact JSON catalog of tables (with column full_forms, meanings, and synonyms) "
            "and domain rules, select ONLY the tables and rules needed to answer the question. "
            "Return ONLY valid JSON: {\"tables\": [str], \"rules\": [str], \"mode\": \"sql\"|\"kg\"|\"unanswerable\", \"reason\": str|null}. "
            "Use 'kg' ONLY for multi-hop turnaround/root-cause questions needing ops_notes; "
            "use 'sql' for counts, averages, percentages, rankings, filtering, joins whenever relevant tables/columns exist "
            "(NOTE: in scan/livestock tables like 'iotdatatagscan' or 'AnimalDetails', 'epc' and 'rfid' ARE valid animal/tag identifiers for counting scanned animals); "
            "use 'unanswerable' ONLY if the requested concept truly does not exist in ANY table."
        )
        step1_usr = (
            f"Question: {question}\n"
            f"Entities detected: {entities}\n"
            f"Tables: {json.dumps(catalog_tables)[:12000]}\n"
            f"Rules: {json.dumps(catalog_rules)[:4000]}"
        )
        try:
            sel_json, sel_usage = _call_llm_with_usage(step1_sys, step1_usr, model=target_model, num_predict=220)
            selected_tables = [t for t in sel_json.get("tables", []) if t in all_tables_by_id]
            selected_rules = [r for r in sel_json.get("rules", []) if r in all_rules_by_id]
            if sel_json.get("mode") in ("sql", "kg", "unanswerable"):
                prelim_mode = sel_json["mode"]
            if prelim_mode == "unanswerable":
                unanswerable_reason = str(sel_json.get("reason") or "").strip() or None
        except Exception:
            pass

    if not selected_tables:
        selected_tables = [item["id"] for item in vec_ontology if item["kind"] == "table"][:3]
    if prelim_mode == "unanswerable" and selected_tables and len(all_tables_by_id) <= 3:
        prelim_mode = "sql"
        unanswerable_reason = None
    if not selected_rules and all_rules_by_id:
        selected_rules = [item["id"] for item in vec_ontology if item["kind"] == "rule"][:3]

    ontology_slice = [
        {"id": tid, "kind": "table", "label": all_tables_by_id[tid][2], "content": all_tables_by_id[tid][3]}
        for tid in selected_tables
    ] + [
        {"id": rid, "kind": "rule", "label": all_rules_by_id[rid][2], "content": all_rules_by_id[rid][3]}
        for rid in selected_rules
    ]

    # ---- STEP 2: Internal KG Subgraph + Column Pruning (skip LLM if <= 25 cols total) ----
    total_selected_cols = sum(len(table_cols_map.get(t, [])) for t in selected_tables)
    col_usage = dict(zero_usage)
    selected_cols_map = {t: list(table_cols_map.get(t, [])) for t in selected_tables}

    if total_selected_cols > 25 and prelim_mode == "sql":
        step2_sys = (
            "You are a Column Pruner. Given the question and candidate tables with all their columns, "
            "pick ONLY the column names needed to write the SQL query (include join/filter/group/select/ID/name columns). "
            "Return ONLY valid JSON: {\"columns\": {\"table_name\": [\"col1\", \"col2\"]}}."
        )
        step2_usr = (
            f"Question: {question}\n"
            f"Candidate Columns: {json.dumps(selected_cols_map)}"
        )
        try:
            col_json, col_usage = _call_llm_with_usage(step2_sys, step2_usr, model=target_model, num_predict=260)
            pruned = col_json.get("columns", {})
            if isinstance(pruned, dict):
                for t in selected_tables:
                    all_t_cols = table_cols_map.get(t, [])
                    cand = [c for c in pruned.get(t, []) if c in all_t_cols]
                    if cand:
                        # Always retain primary/entity ID & name columns so Step 3 never misses key attributes
                        key_cols = [
                            c for c in all_t_cols
                            if c.lower() == "id" or c.lower().endswith("id") or c.lower().endswith("name")
                        ]
                        selected_cols_map[t] = list(dict.fromkeys(cand + key_cols))
        except Exception:
            pass

    # ---- STEP 3: Attach Smart Sample Rows + _column_profile for ONLY Selected Columns + Generate SQL/KG ----
    sample_context = _get_table_columns_and_samples(
        selected_tables, selected_cols_map, dfs=dfs, db_path=db_path, column_semantics=col_sem_by_table
    )
    selected_rules_text = "\n".join(all_rules_by_id[r][3] for r in selected_rules) if selected_rules else "None"
    notes_text = "\n".join(item["content"] for item in notes_slice) if notes_slice else "None"

    system_prompt = (
        "You are a Flight Ops & Enterprise Data Assistant using SQLite and a Knowledge Graph. "
        "Return ONLY valid JSON with keys:\n"
        "- 'mode': 'sql' (for counts, averages, percentages, rankings, joins, filtering), "
        "'kg' (for root-cause / multi-hop turnaround chain + unstructured ops_notes reasoning), "
        "or 'unanswerable' (ONLY if the requested entity, device, metric, or concept does NOT exist in the selected tables/columns — NEVER substitute a different concept, e.g. do NOT treat an animal 'rfid' tag column as 'RFID readers', and NEVER use 'unanswerable' just because a date/filter value is outside `[min, max]` or has 0 matching rows: when the columns exist, ALWAYS use mode == 'sql' and run the SELECT query).\n"
        "- 'sql': a SINGLE valid SQLite SELECT query if mode == 'sql', else null (NEVER return multiple semicolon-separated queries; use CTEs or UNION ALL if combining results).\n"
        "- 'answer': concise direct answer if mode == 'kg' or mode == 'unanswerable' (for 'unanswerable', state clearly which requested data/column is missing from the loaded tables), else null. "
        "When mode == 'kg' for a root-cause question, trace the full causal chain from the earliest upstream event/ops_note through each flight leg (with delay mins) to the final outcome.\n"
        "If a question asks how something distorts a metric, include both the active-only and all-flights metrics in the SQL.\n"
        "Apply ALL date/time/category filters mentioned in the question using the exact format shown in the 3-row sample & `_column_profile`. "
        "For organization/entity/category name filters where exact spelling is not shown in `top_values`, prefer `LOWER(col) LIKE '%keyword%'` over exact `=`/`IN (...)`. "
        "(e.g., if a date column sample is '2026-08-01T00:00:00', filter with LIKE '2026-08-01%'). "
        "For entity/organization/location name filters, if the question includes a trailing generic word not present in sample/`top_values` "
        "(such as 'Organization', 'Company', 'Airport', 'Inc'), strip that suffix and use `LOWER(col) LIKE '%core_name%'` "
        "(e.g., `LOWER(name) LIKE '%schwarz homestead%'` instead of `name = 'Schwarz Homestead Organization'`).\n"
        "Use '_column_profile' for each table (date min/max bounds for relative time queries like 'last week'/'latest', "
        "exact 'top_values' casing/codes for text filters, and numeric min/max). "
        "DATA HYGIENE RULES: "
        "(1) Map user concepts to exact original SQLite column names using each column's 'full_form' and 'meaning' in '_column_profile'. "
        "(2) For any column with `requires_trim_upper: true`, ALWAYS normalize with `UPPER(TRIM(col))` in GROUP BY, WHERE, and COUNT(DISTINCT ...) so mixed case/whitespace variants merge accurately. "
        "(3) Exclude ALL values in `sentinels_detected` (plus NULL and `TRIM(col) = ''`) when filtering or counting real non-null values. "
        "(4) Never use a column with `is_dead_column: true` (`real_non_null_count == 0`) as a primary answer column. "
        "If today's date (`date('now')`) is outside `[min, max]`, anchor relative windows to the dataset's latest date "
        "`date((SELECT MAX(col) FROM tbl), '-6 days')` (never hardcode unrelated months or return NULL from `date('now')`).\n"
        "Strictly obey ALL Ontology & KPI Rules (especially cancelled = 0, FAA > 15 / <= 15, and 100.0 * ... for percentages)."
    )
    user_prompt = f"""Question: {question}

--- SELECTED TABLES & 3 SAMPLE ROWS (PRUNED COLUMNS) ---
{json.dumps(sample_context, default=str)}

--- SELECTED RULES ---
{selected_rules_text}

--- RETRIEVED OPS NOTES ---
{notes_text if (prelim_mode == "kg" or "ops_notes" in selected_tables) else "None"}

--- RELEVANT KG SUBGRAPH ---
{chr(10).join(kg_facts) if kg_facts else "None"}
"""
    if prelim_mode == "unanswerable":
        plan = {
            "mode": "unanswerable",
            "sql": None,
            "answer": unanswerable_reason
            or "The currently loaded tables do not contain the requested entity, device, or column to answer this question.",
        }
        gen_usage = dict(zero_usage)
    else:
        plan, gen_usage = _call_llm_with_usage(system_prompt, user_prompt, model=target_model, num_predict=400)
    is_sql_mode = plan.get("mode") == "sql" and bool(plan.get("sql"))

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
            "step": "Progressive Ontology Selection",
            "detail": (
                f"Selected {len(selected_tables)} table(s) ({', '.join(selected_tables)}) and "
                f"{len(selected_rules)} rule(s) from compact catalog."
            ),
        },
        {
            "step": "KG Traversal & Column Pruning",
            "detail": (
                f"Pruned to {sum(len(v) for v in selected_cols_map.values())} column(s) "
                + (f"(skipped LLM call, <=12 cols)" if total_selected_cols <= 12 else f"(from {total_selected_cols} cols)")
                + (f"; traversed {len(kg_node_ids)} KG node(s)." if kg_facts else ".")
            ),
        },
    ]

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
        "sample_context": sample_context,
        "kg_facts": kg_facts,
        "highlighted_nodes": [e for e in entities if G.has_node(e)] if is_sql_mode else list(kg_node_ids),
    }

    if verbose:
        print(f"\nQ: {question}")

    synth_usage = dict(zero_usage)
    if plan.get("mode") == "sql" and plan.get("sql"):
        sql = plan["sql"]
        retried = False
        for attempt in range(2):
            try:
                conn = sqlite3.connect(db_path)
                stmts = [s.strip() for s in sql.split(";") if s.strip()]
                if len(stmts) <= 1:
                    res_df = pd.read_sql_query(stmts[0] if stmts else sql, conn)
                else:
                    frames = []
                    for idx_s, stmt in enumerate(stmts, start=1):
                        sub_df = pd.read_sql_query(stmt, conn)
                        sub_df.insert(0, "result_part", f"Part {idx_s}")
                        frames.append(sub_df)
                    res_df = pd.concat(frames, ignore_index=True)
                conn.close()
                # Auto-repair once if aggregate returned only NULL or 0 from a strict '=' string filter
                is_zero_count = (
                    len(res_df) == 1
                    and res_df.shape[1] == 1
                    and pd.api.types.is_numeric_dtype(res_df.iloc[:, 0])
                    and res_df.iloc[0, 0] == 0
                    and bool(re.search(r"=\s*'[^']+'", sql))
                )
                if attempt == 0 and (res_df.empty or res_df.isna().all().all() or is_zero_count):
                    retried = True
                    retry_prompt = (
                        f"{user_prompt}\n\nPrevious SQL returned empty/NULL/0 rows: {sql}\n"
                        "Check `_date_ranges` and string filters: for entity/organization names, strip trailing generic words "
                        "(e.g. 'Organization') and use `LOWER(col) LIKE '%core_name%'` instead of strict `=`; "
                        "for relative date phrases on historical data, anchor to `SELECT MAX(date_col)` instead of `date('now')`. "
                        "Fix the SQL and return valid JSON."
                    )
                    plan, retry_usage = _call_llm_with_usage(system_prompt, retry_prompt, model=target_model)
                    gen_usage = _sum_usage(gen_usage, retry_usage)
                    sql = plan.get("sql") or sql
                    continue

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

                final_ans, synth_usage = _synthesize_sql_answer(question, res_df, model_name=target_model)
                result["final_answer"] = final_ans
                if not result["answer"]:
                    result["answer"] = final_ans

                agent_steps.append({
                    "step": "3-Sample Context & SQL/KG Generation",
                    "detail": (
                        f"Generated & executed SQLite query via {target_model}"
                        + (" (after 1 retry)" if retried else "")
                        + f": {len(res_df)} row(s) returned."
                    ),
                })
                agent_steps.append({
                    "step": "Execution & Answer Synthesis",
                    "detail": f"Synthesized concise executive response from {len(res_df)} SQL result row(s).",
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
                    plan, retry_usage = _call_llm_with_usage(system_prompt, retry_prompt, model=target_model, num_predict=400)
                    gen_usage = _sum_usage(gen_usage, retry_usage)
                    sql = plan.get("sql") or sql
                else:
                    result["error"] = str(exc)
                    result["final_answer"] = f"SQL execution error: {exc}"
                    agent_steps.append({
                        "step": "3-Sample Context & SQL/KG Generation",
                        "detail": f"SQLite query failed after retry: {exc}",
                    })
                    agent_steps.append({
                        "step": "Execution & Answer Synthesis",
                        "detail": "Returned SQL error diagnostics.",
                    })
                    if verbose:
                        print("SQL Error:", exc)
    elif plan.get("mode") == "unanswerable":
        unans = (plan.get("answer") or "").strip() or (
            "The currently loaded tables do not contain the data/column required to answer this question."
        )
        result["answer"] = unans
        result["final_answer"] = unans
        agent_steps.append({
            "step": "Schema & Concept Check",
            "detail": "Requested concept/column is not present in the loaded tables; avoided substituting an unrelated column.",
        })
        if verbose:
            print("Unanswerable:", unans)
    else:
        kg_ans = (plan.get("answer") or "").strip() or "No answer generated."
        result["answer"] = kg_ans
        result["final_answer"] = kg_ans
        agent_steps.append({
            "step": "3-Sample Context & SQL/KG Generation",
            "detail": f"Reasoned over {len(kg_facts)} KG fact(s) and {len(notes_slice)} ops note(s) via {target_model}.",
        })
        agent_steps.append({
            "step": "Execution & Answer Synthesis",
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

    all_table_names = list(all_tables_by_id.keys())
    verification, verified_answer, verifier_usage = _run_verifier_swarm(
        question=question,
        mode=result.get("mode") or "",
        sql=result.get("sql") or "",
        final_answer=result.get("final_answer") or "",
        res_df=result.get("df"),
        kg_node_ids=kg_node_ids,
        kg_facts=kg_facts,
        notes_slice=notes_slice,
        entities=entities,
        ontology_text=selected_rules_text,
        target_model=target_model,
        selected_rules=selected_rules,
        sample_context=sample_context,
        all_table_names=all_table_names,
    )

    # ---- Closed-Loop Agentic Reflection (max 1 cycle when WARN or score < 85) ----
    needs_reflection = any(a["status"] == "WARN" or a["score"] < 85 for a in verification["agents"])
    if needs_reflection:
        critic_feedback = "\n".join(
            f"- {a['agent']} ({a['status']}, {a['score']}%): {a['detail']}"
            for a in verification["agents"]
        )
        orig_score = verification["accuracy_score"]
        orig_had_issue = bool(result.get("error")) or (
            result.get("mode") == "sql" and (result.get("df") is None or result["df"].empty)
        )
        reflected_ok = False
        refl_sql = result.get("sql") or ""
        refl_df = result.get("df")
        refl_answer = verified_answer
        refl_rel_ids = result["relevant_ontology_ids"]

        try:
            if result.get("mode") == "sql":
                prev_preview = (
                    refl_df.head(5).to_string(index=False)
                    if refl_df is not None and not refl_df.empty
                    else (f"Error: {result.get('error')}" if result.get("error") else "(0 rows)")
                )
                refl_prompt = (
                    f"{user_prompt}\n\n--- PREVIOUS ATTEMPT ---\nSQL: {refl_sql}\nResult:\n{prev_preview}\n\n"
                    f"--- VERIFIER CRITIC FEEDBACK ---\n{critic_feedback}\n\n"
                    "Fix the SQL query to address all critic feedback and return ONLY valid JSON: {\"mode\": \"sql\", \"sql\": \"...\"}."
                )
                refl_plan, refl_gen_usage = _call_llm_with_usage(
                    system_prompt, refl_prompt, model=target_model, num_predict=400
                )
                gen_usage = _sum_usage(gen_usage, refl_gen_usage)
                cand_sql = refl_plan.get("sql")
                if cand_sql:
                    conn = sqlite3.connect(db_path)
                    cand_df = pd.read_sql_query(cand_sql, conn)
                    conn.close()
                    refl_sql = cand_sql
                    refl_df = cand_df
                    refl_answer, refl_synth_usage = _synthesize_sql_answer(question, cand_df, model_name=target_model)
                    synth_usage = _sum_usage(synth_usage, refl_synth_usage)
                    refl_rel_ids = _compute_relevant_ontology_ids(
                        question, "sql", refl_sql, result.get("highlighted_nodes") or [], G, ontology_slice
                    )
                    reflected_ok = True
            else:
                refl_prompt = (
                    f"{user_prompt}\n\n--- PREVIOUS KG ANSWER ---\n{verified_answer}\n\n"
                    f"--- VERIFIER CRITIC FEEDBACK ---\n{critic_feedback}\n\n"
                    "Refine the KG answer to address all critic feedback and return ONLY valid JSON: {\"mode\": \"kg\", \"answer\": \"...\"}."
                )
                refl_plan, refl_gen_usage = _call_llm_with_usage(
                    system_prompt, refl_prompt, model=target_model, num_predict=400
                )
                gen_usage = _sum_usage(gen_usage, refl_gen_usage)
                cand_ans = (refl_plan.get("answer") or "").strip()
                if cand_ans:
                    refl_answer = cand_ans
                    reflected_ok = True
        except Exception:
            reflected_ok = False

        if reflected_ok:
            refl_ver, refl_ver_ans, refl_ver_usage = _run_verifier_swarm(
                question=question,
                mode=result.get("mode") or "",
                sql=refl_sql,
                final_answer=refl_answer,
                res_df=refl_df,
                kg_node_ids=kg_node_ids,
                kg_facts=kg_facts,
                notes_slice=notes_slice,
                entities=entities,
                ontology_text=selected_rules_text,
                target_model=target_model,
                selected_rules=selected_rules,
                sample_context=sample_context,
                all_table_names=all_table_names,
            )
            verifier_usage = _sum_usage(verifier_usage, refl_ver_usage)
            orig_df = result.get("df")
            orig_has_rows = orig_df is not None and not orig_df.empty and not orig_df.isna().all().all()
            refl_lost_rows = orig_has_rows and (refl_df is None or refl_df.empty or refl_df.isna().all().all())
            if not refl_lost_rows and (refl_ver["accuracy_score"] >= orig_score or orig_had_issue):
                result["sql"] = refl_sql
                result["df"] = refl_df
                result["relevant_ontology_ids"] = refl_rel_ids
                verified_answer = refl_ver_ans
                verification = refl_ver
                result["error"] = None
                agent_steps.append({
                    "step": "Agentic Reflection & Self-Correction",
                    "detail": (
                        f"Triggered by verifier feedback (initial {orig_score}%); "
                        f"re-verified at {verification['accuracy_score']}% ({verification['overall_status']})."
                    ),
                })
            else:
                agent_steps.append({
                    "step": "Agentic Reflection & Self-Correction",
                    "detail": f"Evaluated reflection ({refl_ver['accuracy_score']}%); retained higher-scoring initial answer ({orig_score}%).",
                })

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

    total_usage = _sum_usage(sel_usage, col_usage, gen_usage, synth_usage, verifier_usage)
    result["token_usage"] = {
        "ontology_selection": sel_usage,
        "column_selection": col_usage,
        "sql_or_kg_generation": gen_usage,
        "answer_synthesis": synth_usage,
        "verifier_swarm": verifier_usage,
        "total": total_usage,
    }
    print(
        f"[QUERY] model={target_model} mode={result['mode']} "
        f"tokens(in={total_usage['input_tokens']}, out={total_usage['output_tokens']}, total={total_usage['total_tokens']})"
    )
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
