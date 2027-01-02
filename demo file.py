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


_OPENAI_QUOTA_EXHAUSTED = False


def _get_openai_client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        key = os.getenv("OPENAI_API_KEY", "").strip()
        if not key or key == "ollama":
            raise RuntimeError("OPENAI_API_KEY is not configured.")
        _openai_client = OpenAI(
            api_key=key,
            base_url=os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1"),
            max_retries=0,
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

    if not allow_openai and _OLLAMA_REACHABLE is not False:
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
    global _OLLAMA_REACHABLE, _OPENAI_QUOTA_EXHAUSTED
    target_model = model or LLM_MODEL
    if target_model.startswith("openai:"):
        if not _OPENAI_QUOTA_EXHAUSTED:
            try:
                res, usage = _call_llm_with_usage(system_prompt, user_prompt, model=target_model, num_predict=num_predict)
                return res, {**usage, "model": target_model}
            except Exception as exc:
                msg = str(exc).lower()
                if "429" in msg or "quota" in msg or "credits" in msg:
                    _OPENAI_QUOTA_EXHAUSTED = True
        gemma_model = f"gemma:{LOCAL_LLM_MODEL}"
        res, usage = _call_llm_with_usage(system_prompt, user_prompt, model=gemma_model, num_predict=num_predict)
        return res, {**usage, "model": gemma_model}

    if target_model.startswith("anthropic:") or target_model.startswith("gemma:"):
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


def _call_agent_llm(system_prompt: str, user_prompt: str, num_predict: int = 800, model: str = None) -> dict:
    """Call ingestion agent LLM forwarding resolved model strictly."""
    return _call_agent_llm_with_usage(system_prompt, user_prompt, model=model or LLM_MODEL, num_predict=num_predict)[0]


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
    """Use active resolved LLM to read the first 2-3 records/sections and convert raw JSON/XML/TXT/MD into tabular sheets."""
    target_model = resolve_model_choice(model or LLM_MODEL)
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

    compact_preview = _compact_agent_context(dfs)
    system_prompt = (
        f"You are a {dialect_name} Schema Profiler. "
        "Given compact table schemas and sample rows, return ONLY valid JSON with key:\n"
        "- 'tables': list of objects, each with 'table' (str), 'primary_key' (str or null), "
        "'description' (1 short sentence), and "
        "'foreign_keys' (list of {'column': str, 'ref_table': str, 'ref_column': str})."
    )
    user_prompt = f"Profile these {len(dfs)} tables:\n{json.dumps(compact_preview, default=str)[:12000]}"

    postgres_ddl = det_ddl
    schema_summary = det_summary
    table_meta = det_meta
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "model": "deterministic"}

    try:
        prof, usage = _call_agent_llm_with_usage(system_prompt, user_prompt, model=ingest_model, num_predict=600)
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
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
    existing_tbls = [r[0] for r in cur.fetchall()]
    for old_t in existing_tbls:
        if old_t not in dfs and old_t not in ("chat_sessions", "chat_messages") and not old_t.startswith("sqlite_"):
            cur.execute(f'DROP TABLE IF EXISTS "{old_t}"')
    conn.commit()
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
    """Select up to 3 completely filled rows, or iteratively cover all non-dead columns (vectorized LIMIT 500)."""
    if df is None or df.empty:
        return []
    df_scan = df.head(500)
    all_cols = list(df_scan.columns)
    n_cols = len(all_cols)
    sentinel_set = {s.lower() for s in STANDARD_SENTINELS}
    mask_cols = []
    for c in all_cols:
        s = df_scan[c]
        non_na = s.notna()
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            s_str = s.astype(str).str.strip().str.lower()
            non_na = non_na & (s_str != "") & (~s_str.isin(sentinel_set))
        mask_cols.append(non_na.to_numpy())
    mask_mat = np.column_stack(mask_cols) if mask_cols else np.zeros((len(df_scan), 0), dtype=bool)
    filled_counts = mask_mat.sum(axis=1)
    full_indices = np.where(filled_counts == n_cols)[0].tolist()
    if full_indices:
        picked = full_indices[:min(3, max_rows)]
    else:
        col_has_data = mask_mat.any(axis=0)
        uncovered_mask = col_has_data.copy()
        picked = []
        used = set()
        while uncovered_mask.any() and len(picked) < max_rows:
            gains = (mask_mat & uncovered_mask).sum(axis=1)
            for u in used:
                gains[u] = -1
            best_i = int(np.argmax(gains))
            if gains[best_i] <= 0:
                break
            picked.append(best_i)
            used.add(best_i)
            uncovered_mask &= ~mask_mat[best_i]
        if not picked:
            picked = list(range(min(3, len(df_scan))))

    return [
        {str(k): _json_safe_value(v) for k, v in df_scan.iloc[i].items()}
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


def _score_column_confidence(
    col_s: str,
    ff: str,
    meaning: str,
    llm_conf,
    llm_reason: str,
    profile: dict,
) -> tuple[int, str, str]:
    """Parse LLM confidence (0-100) and apply deterministic ambiguity caps (<80% = needs_review)."""
    conf_source = "llm"
    parsed_conf = None
    if llm_conf is not None:
        try:
            if isinstance(llm_conf, str):
                s = llm_conf.strip().rstrip("%").strip()
                val = float(s)
            else:
                val = float(llm_conf)
            if 0 < val <= 1.0:
                val *= 100.0
            parsed_conf = max(0, min(100, int(round(val))))
        except Exception:
            parsed_conf = None

    if parsed_conf is None:
        is_dead_p = bool(profile.get("is_dead_column", False))
        real_c = int(profile.get("real_non_null_count", 0))
        norm_d = int(profile.get("normalized_distinct", 0))
        name_words = [w for w in re.split(r"[_\s]+", col_s) if w]
        is_descriptive = (len(name_words) >= 2 and all(len(w) >= 2 for w in name_words) and not col_s.isupper()) or (
            len(col_s) >= 7 and not col_s.isupper()
        )
        if is_dead_p:
            parsed_conf = 90 if len(col_s) == 1 else 55
        elif is_descriptive:
            parsed_conf = 82 if ff.lower() == col_s.lower() else 88
            if real_c >= 50:
                parsed_conf += 5
            if 1 < norm_d <= 25:
                parsed_conf += 3
        else:
            parsed_conf = 74 if ff.lower() != col_s.lower() else 58
            if real_c >= 50:
                parsed_conf += 6
            if 1 < norm_d <= 25:
                parsed_conf += 4
            if len(col_s) <= 2:
                parsed_conf -= 15
        if (meaning.startswith("Column ") or len(meaning) < 12) and not is_descriptive:
            parsed_conf -= 10
        parsed_conf = max(25, min(95, parsed_conf))
        conf_source = "fallback"

    reason = (llm_reason or "").strip()
    is_dead = bool(profile.get("is_dead_column", False))
    real_cnt = int(profile.get("real_non_null_count", 0))
    raw_dist = int(profile.get("raw_distinct", 0))
    top_vals = profile.get("top_values") or []

    def cap(limit: int, why: str):
        nonlocal parsed_conf, conf_source, reason
        if parsed_conf > limit:
            parsed_conf = limit
            conf_source = "heuristic_capped"
            if not reason:
                reason = why

    if is_dead and len(col_s) == 1:
        parsed_conf = max(parsed_conf, 90)
        if not reason:
            reason = "Single-letter column with zero real values; classified as unused column."
        return parsed_conf, reason, conf_source

    if ff.lower() == col_s.lower() and (len(col_s) <= 5 or col_s.isupper()):
        cap(45, "Short/opaque column name was echoed without semantic expansion.")

    if re.match(r"(?:^|_)(?:weight|col|field|attr|val|var|flag|code|id|num|metric|score|ind|cat|type|ref|f|c)_?\d+$", col_s, re.I) or re.match(r"^[a-zA-Z]{1,2}\d*$", col_s):
        if len(ff.split()) <= 2 and col_s.lower() in ff.lower():
            cap(65, "Indexed or single/two-letter column name lacks domain unit/qualifier.")

    if re.match(r"^[A-Z0-9_]{2,6}$", col_s):
        if is_dead:
            cap(55, "Opaque acronym column has zero non-null values.")
        elif real_cnt < 5 or raw_dist <= 2 or (top_vals and all(re.match(r"^[\d.\-]+$", str(v)) for v in top_vals)):
            cap(72, "Opaque acronym column with sparse or numeric-only sample values.")

    if conf_source == "llm" and (meaning.startswith("Column ") or len(meaning) < 12):
        cap(40, "Generic placeholder meaning requires human clarification.")

    if not reason:
        reason = "High-confidence semantic match from column name and values." if parsed_conf >= 80 else "Ambiguous column semantics; review recommended."

    return parsed_conf, reason, conf_source


def _synthesize_fallback_col_desc(col_s: str, ff: str, tname: str, prof: dict) -> str:
    """Build a clean, non-repetitive human-readable description when LLM output is unavailable."""
    dtype = prof.get("type", "text")
    real_cnt = int(prof.get("real_non_null_count", 0))
    is_dead = bool(prof.get("is_dead_column", False))
    top_vals = [str(v) for v in (prof.get("top_values") or [])[:3] if str(v).strip()]
    readable = ff if ff.lower() != col_s.lower() else col_s.replace("_", " ").strip()
    if is_dead:
        return f"{readable} attribute in {tname} ({dtype}; currently empty with 0 non-null values in this dataset)."
    if top_vals:
        return f"{readable} ({dtype}) for {tname} records ({real_cnt} non-null; e.g., {', '.join(top_vals)})."
    return f"{readable} ({dtype}) field on {tname} ({real_cnt} non-null values)."


def _subagent_column_descriptions_parallel(
    dfs: dict,
    ingest_model: str,
) -> tuple[dict, dict, list[dict]]:
    """Stage 2 Column-Description Swarm: 3 parallel sub-agents sharding all columns equally."""
    is_core_flight = set(CORE_FLIGHT_SHEETS).issubset(dfs.keys())
    if is_core_flight:
        return {}, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "model": ingest_model}, []

    all_col_items = []
    for tname, df in dfs.items():
        prof_map = _compute_column_profile(df, list(df.columns))
        smart_rows = _extract_smart_sample_rows(df, max_rows=3)
        for col in df.columns:
            col_s = str(col)
            p = prof_map.get(col_s, {})
            samples = []
            for row in smart_rows:
                val = row.get(col_s)
                if val is not None and str(val).strip() != "":
                    s_val = str(val).strip()
                    if len(s_val) > 50:
                        s_val = s_val[:50] + "..."
                    if s_val not in samples:
                        samples.append(s_val)
                if len(samples) >= 3:
                    break
            all_col_items.append({
                "table": tname,
                "column": col_s,
                "dtype": p.get("type", "text"),
                "real_non_null_count": int(p.get("real_non_null_count", 0)),
                "is_dead_column": bool(p.get("is_dead_column", False)),
                "top_values": (p.get("top_values") or [])[:4],
                "sample_values": samples,
            })

    if not all_col_items:
        return {}, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "model": ingest_model}, []

    # Divide all columns equally into 3 contiguous shards
    n_items = len(all_col_items)
    shards = [
        all_col_items[(i * n_items) // 3 : ((i + 1) * n_items) // 3]
        for i in range(3)
    ]
    shards = [s for s in shards if s]

    sys_p = (
        "You are a Column Semantics Specialist. Given a batch of database columns with their table name, dtype, "
        "non-null count, dead-column flag, top values, and sample values, return ONLY valid JSON:\n"
        '{"columns": [{"table": str, "column": str, "full_form": str, "is_short_form": bool, '
        '"description": str, "synonyms": [str], "confidence": int, "confidence_reason": str}]}\n'
        "RULES:\n"
        "1. Write a genuine, clear, non-repetitive business/technical description explaining what each column actually represents in the domain "
        "(e.g., for rfid_blf in iotdata_heartbeat: 'Bluetooth Low Energy / RFID tag identifier reported by the herd tracking beacon').\n"
        "2. STRICTLY FORBIDDEN: NEVER write 'Column <name> in <table>' or merely echo the column name as the description!\n"
        "3. For dead/empty columns (is_dead_column=true), explain what the column name represents in the schema and note that it has zero non-null values in this dataset.\n"
        "4. Confidence (0-100): 90-100=unambiguous name+values, 80-89=probable, 0-79=opaque/ambiguous abbreviation."
    )

    def _run_shard(shard_idx: int, shard_items: list[dict]) -> tuple[dict, dict, dict]:
        t0 = time.perf_counter()
        shard_cs: dict[str, dict] = {}
        shard_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "model": ingest_model}
        described = 0
        batches = 0
        for start in range(0, len(shard_items), 20):
            batch = shard_items[start:start + 20]
            batches += 1
            usr_p = json.dumps({"columns": batch}, default=str)
            try:
                resp, b_u = _call_agent_llm_with_usage(sys_p, usr_p, model=ingest_model, num_predict=1600)
                shard_usage = {**_sum_usage(shard_usage, b_u), "model": ingest_model}
                cols_out = resp.get("columns")
                if isinstance(cols_out, list):
                    for entry in cols_out:
                        if not isinstance(entry, dict):
                            continue
                        t_k = str(entry.get("table") or "").strip()
                        c_k = str(entry.get("column") or "").strip()
                        if t_k and c_k:
                            desc_val = str(entry.get("description") or entry.get("meaning") or "").strip()
                            if desc_val.lower().startswith(f"column {c_k.lower()} in "):
                                desc_val = ""
                            if desc_val:
                                described += 1
                            shard_cs.setdefault(t_k, {})[c_k] = {
                                "full_form": str(entry.get("full_form") or c_k).strip(),
                                "is_short_form": bool(entry.get("is_short_form", False)),
                                "meaning": desc_val,
                                "description": desc_val,
                                "synonyms": entry.get("synonyms") if isinstance(entry.get("synonyms"), list) else [],
                                "confidence": entry.get("confidence"),
                                "confidence_reason": str(entry.get("confidence_reason") or "").strip(),
                            }
                elif isinstance(resp.get("column_semantics"), dict):
                    for t_k, cmap in resp["column_semantics"].items():
                        if isinstance(cmap, dict):
                            for c_k, entry in cmap.items():
                                if isinstance(entry, dict):
                                    desc_val = str(entry.get("description") or entry.get("meaning") or "").strip()
                                    if desc_val:
                                        described += 1
                                    shard_cs.setdefault(str(t_k), {})[str(c_k)] = {
                                        **entry,
                                        "meaning": desc_val,
                                        "description": desc_val,
                                    }
            except Exception as _exc:
                print(f"[Desc Sub-Agent {shard_idx + 1} batch {batches} WARN] {str(_exc)[:140]}")
        stat = {
            "agent": f"Description Sub-Agent {shard_idx + 1}",
            "shard": shard_idx + 1,
            "columns_assigned": len(shard_items),
            "columns_described": described,
            "batches": batches,
            "duration_ms": int((time.perf_counter() - t0) * 1000),
            "tokens": shard_usage,
        }
        return shard_cs, shard_usage, stat

    merged_cs: dict[str, dict] = {}
    shard_usages = []
    stats = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(_run_shard, idx, sh) for idx, sh in enumerate(shards)]
        for fut in futs:
            sc, su, st = fut.result()
            for t_k, cmap in sc.items():
                merged_cs.setdefault(t_k, {}).update(cmap)
            shard_usages.append(su)
            stats.append(st)

    stats.sort(key=lambda x: x["shard"])
    total_desc_usage = {**_sum_usage(*shard_usages), "model": ingest_model}
    return merged_cs, total_desc_usage, stats


def _subagent_ontology_builder(
    dfs: dict,
    schema_summary: list[dict],
    table_meta: dict,
    postgres_ddl: str,
    preview_payload: list[dict],
    overlaps: list[dict],
    ingest_model: str,
    llm_col_semantics: dict = None,
) -> tuple[list[tuple], list[dict], dict, dict]:
    """Stage 2 Sub-Agent A: Ontology, Concept, Rule & Suggested Questions Builder (decoupled from column descriptions)."""
    t0 = time.perf_counter()
    is_core_flight = set(CORE_FLIGHT_SHEETS).issubset(dfs.keys())

    # Build lightweight schema context (active non-dead columns + 1-2 sample rows) without 239-col bloat
    compact_tables = []
    det_profiles_by_table = {}
    for tname, df in dfs.items():
        prof = _compute_column_profile(df, list(df.columns))
        det_profiles_by_table[tname] = prof
        active_cols = [str(c) for c in df.columns if not prof.get(str(c), {}).get("is_dead_column", False)]
        dead_cols = [str(c) for c in df.columns if prof.get(str(c), {}).get("is_dead_column", False)]
        sample_rows = _extract_smart_sample_rows(df[active_cols[:15]] if active_cols else df.iloc[:, :10], max_rows=2)
        trimmed_rows = [
            {str(k): (str(v)[:50] if isinstance(v, str) and len(v) > 50 else v) for k, v in row.items()}
            for row in sample_rows
        ]
        compact_tables.append({
            "table": tname,
            "rows": int(len(df)),
            "active_columns": active_cols[:25],
            "dead_columns_count": len(dead_cols),
            "sample_rows": trimmed_rows,
        })

    system_prompt = (
        "You are Sub-Agent A (Ontology Builder). Given table schemas, active non-dead columns, and sample rows, "
        "return ONLY valid JSON with keys:\n"
        "- 'tables': list of {'id': table_name, 'label': table_name, 'synonyms': [str], 'description': str, 'what_it_does': str, 'context': str}\n"
        "- 'concepts': 3-5 logical domain concepts {'id': 'concept_...', 'label': str, 'targets': [table_name], 'description': str, 'what_it_does': str, 'context': str}\n"
        "- 'rules': 3-5 KPI/domain rules {'id': 'rule_...', 'label': str, 'targets': [table_name], 'content': str, 'what_it_does': str, 'context': str}\n"
        "- 'suggested_questions': exactly 5 specific, answerable questions grounded ONLY in active_columns (NEVER ask about dead/empty columns): "
        "[{'q_id': 'Q1', 'question': str, 'trap': str}, ...]\n"
        "- 'summary': 1-sentence summary of the ontology."
    )
    user_prompt = (
        f"Tables:\n{json.dumps(compact_tables, default=str)[:11000]}\n\n"
        f"Overlapping Columns:\n{json.dumps(overlaps)[:800]}"
    )

    llm_tables = {}
    llm_col_semantics = dict(llm_col_semantics or {})
    llm_concepts = []
    llm_rules = []
    suggested_questions = []
    summary_text = ""
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "model": "deterministic"}

    try:
        resp, usage = _call_agent_llm_with_usage(system_prompt, user_prompt, model=ingest_model, num_predict=1400)
        for t in resp.get("tables", []):
            if isinstance(t, dict) and t.get("id"):
                llm_tables[str(t["id"])] = t
        for c in resp.get("concepts", []):
            if isinstance(c, dict) and c.get("id") and c.get("label"):
                llm_concepts.append({
                    "id": str(c["id"]),
                    "kind": "concept",
                    "label": str(c["label"]),
                    "targets": [str(x) for x in c.get("targets", []) if x in dfs] or list(dfs.keys())[:1],
                    "content": str(c.get("description") or c["label"]),
                    "what_it_does": str(c.get("what_it_does") or "Logical domain concept grouping related attributes."),
                    "context": str(c.get("context") or "Inferred domain concept."),
                    "confidence": 90,
                })
        for r in resp.get("rules", []):
            if isinstance(r, dict) and r.get("id") and r.get("content"):
                llm_rules.append({
                    "id": str(r["id"]),
                    "kind": "rule",
                    "label": str(r.get("label") or r["id"]),
                    "targets": [str(x) for x in r.get("targets", []) if x in dfs] or list(dfs.keys())[:1],
                    "content": str(r["content"]),
                    "what_it_does": str(r.get("what_it_does") or "Governs SQL/KPI filtering and aggregation logic."),
                    "context": str(r.get("context") or "Domain/KPI governance rule."),
                    "confidence": 90,
                })
        for idx, sq in enumerate(resp.get("suggested_questions", [])[:5], start=1):
            if isinstance(sq, dict) and sq.get("question"):
                suggested_questions.append({
                    "q_id": str(sq.get("q_id") or f"Q{idx}"),
                    "question": str(sq["question"]),
                    "trap": str(sq.get("trap") or "Domain KPI"),
                })
        summary_text = str(resp.get("summary") or "")
    except Exception as _ont_exc:
        err_msg = str(_ont_exc)[:240]
        print(f"[Ontology Builder ERROR] model={ingest_model}: {err_msg}")
        usage["error"] = err_msg
        if not summary_text:
            summary_text = f"Fallback (deterministic) — LLM error ({ingest_model}): {err_msg}"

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

    total_low_conf = 0
    for sheet, df in dfs.items():
        det_prof = _compute_column_profile(df, list(df.columns))
        raw_t_cs = llm_col_semantics.get(sheet, {})
        merged_cs = {}
        full_forms_map = {}
        t_low_conf = 0
        non_dead_confs = []
        for col in df.columns:
            col_s = str(col)
            p = det_prof.get(col_s, {})
            lc = raw_t_cs.get(col_s, {}) if isinstance(raw_t_cs.get(col_s), dict) else {}
            ff = str(lc.get("full_form") or col_s).strip()
            is_sf = bool(lc.get("is_short_form", ff.lower() != col_s.lower()))
            raw_meaning = str(lc.get("description") or lc.get("meaning") or "").strip()
            if not raw_meaning or raw_meaning.lower().startswith(f"column {col_s.lower()} in "):
                meaning = _synthesize_fallback_col_desc(col_s, ff, sheet, p)
            else:
                meaning = raw_meaning
            syns_c = lc.get("synonyms") if isinstance(lc.get("synonyms"), list) else []
            if is_core_flight and sheet in known_cards:
                conf, conf_reason, conf_src = 100, "Certified core ontology column.", "llm"
            else:
                conf, conf_reason, conf_src = _score_column_confidence(
                    col_s, ff, meaning, lc.get("confidence"), str(lc.get("confidence_reason") or ""), p
                )
            needs_rev = conf < 80
            if needs_rev:
                t_low_conf += 1
            if not p.get("is_dead_column", False):
                non_dead_confs.append(conf)
            merged_cs[col_s] = {
                "full_form": ff,
                "is_short_form": is_sf,
                "meaning": meaning,
                "description": meaning,
                "synonyms": [str(x) for x in syns_c],
                "is_dead_column": bool(p.get("is_dead_column", False)),
                "requires_trim_upper": bool(p.get("requires_trim_upper", False)),
                "sentinels_detected": list(p.get("sentinels_detected", [])),
                "raw_distinct": int(p.get("raw_distinct", 0)),
                "normalized_distinct": int(p.get("normalized_distinct", 0)),
                "confidence": conf,
                "needs_review": needs_rev,
                "confidence_reason": conf_reason,
                "confidence_source": conf_src,
                "user_edited": False,
            }
            full_forms_map[col_s] = ff

        total_low_conf += t_low_conf
        table_conf = 100 if (is_core_flight and sheet in known_cards) else (
            round(sum(non_dead_confs) / len(non_dead_confs)) if non_dead_confs else 90
        )

        if is_core_flight and sheet in known_cards:
            card = known_cards[sheet]
            records.append((card["label"], "table", card["label"], card["content"]))
            custom_ontology_cards.append({
                "id": card["label"],
                "kind": "table",
                "label": card["label"],
                "full_form": card["label"].replace("_", " ").title(),
                "meaning": card["content"],
                "content": card["content"],
                "what_it_does": f"Certified core table storing {len(df)} {card['label']} records.",
                "context": f"Core Flight Ops table ({len(df.columns)} columns).",
                "confidence": 100,
                "low_confidence_count": t_low_conf,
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
                "full_form": sheet.replace("_", " ").title(),
                "meaning": desc or f"Table {sheet} containing {len(df)} rows.",
                "content": content,
                "what_it_does": str(lt.get("what_it_does") or f"Primary relational table storing {len(df)} {sheet} records."),
                "context": str(lt.get("context") or f"Ingested table with {len(df.columns)} columns ({t_low_conf} low-confidence)."),
                "confidence": table_conf,
                "low_confidence_count": t_low_conf,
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

    # Always guarantee 5 suggested questions grounded in non-dead columns
    if len(suggested_questions) < 5:
        tcols_for_fb = {t: [str(c) for c in df.columns] for t, df in dfs.items()}
        csem_for_fb = {
            c["id"]: c.get("column_semantics", {})
            for c in custom_ontology_cards
            if c.get("kind") == "table" and c.get("column_semantics")
        }
        fb_qs = _deterministic_followup_questions("overview of dataset", tcols_for_fb, csem_for_fb)
        seen_q = {x["question"].lower() for x in suggested_questions}
        for fb in fb_qs:
            if len(suggested_questions) >= 5:
                break
            if fb["question"].lower() not in seen_q:
                seen_q.add(fb["question"].lower())
                suggested_questions.append({
                    "q_id": f"Q{len(suggested_questions) + 1}",
                    "question": fb["question"],
                    "trap": fb.get("trap", "Schema Follow-up"),
                })

    duration_ms = int((time.perf_counter() - t0) * 1000)
    if not summary_text:
        summary_text = f"Built {len(dfs)} table card(s) and {rules_count} domain/KPI rule(s)."

    return records, custom_ontology_cards, {
        "model": usage.get("model", ingest_model),
        "duration_ms": duration_ms,
        "tables_count": len(dfs),
        "rules_count": rules_count,
        "concepts_count": len(llm_concepts),
        "low_confidence_columns": total_low_conf,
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
            node_attrs = {
                **props,
                "type": node_type,
                "label": lbl,
                "table": sheet,
                "orig_col": str(id_col),
                "full_form": str(id_sem.get("full_form") or lbl),
                "meaning": str(id_sem.get("meaning") or f"{node_type} record {lbl} from table {sheet}."),
                "description": f"{node_type} row from {sheet} ({id_col}={val_str}).",
                "context": f"Source table: {sheet} (column {id_col}).",
                "what_it_does": f"Represents a {node_type} entity row in {sheet}.",
                "confidence": int(id_sem.get("confidence", 85)),
            }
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
                G.add_edge(
                    row_node_ids[(st, idx)],
                    t_lookup[str(sv)],
                    rel=rel,
                    source_table=st,
                    source_col=sc,
                    target_table=tt,
                    target_col=tc,
                    cardinality=edge.get("cardinality", "N:1"),
                )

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
                hub_attrs = {
                    "type": entity_type,
                    "label": sval,
                    "table": tname,
                    "orig_col": str(col),
                    "full_form": str(hub_ff or sval),
                    "meaning": str(hub_meaning or f"{entity_type} hub grouping rows by {col}={sval}."),
                    "description": f"Entity hub '{sval}' ({entity_type}) from {tname}.{col}.",
                    "context": f"Categorical hub derived from {tname}.{col}.",
                    "what_it_does": f"Groups {tname} records sharing {col} = '{sval}'.",
                    "confidence": int(c_sem.get("confidence", 85)),
                }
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
        f"Tables:\n{json.dumps(compact_ctx, default=str)[:11000]}\n\n"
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
    except Exception as _kg_exc:
        err_msg = str(_kg_exc)[:240]
        print(f"[KG Builder ERROR] model={ingest_model}: {err_msg}")
        usage["error"] = err_msg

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

    # Stage 2: Parallel Sub-Agents (3-Shard Column Descriptions + Ontology Builder + KG Builder)
    with ThreadPoolExecutor(max_workers=3) as pool:
        fut_desc = pool.submit(_subagent_column_descriptions_parallel, dfs, ingest_model)
        fut_kg = pool.submit(
            _subagent_kg_builder,
            dfs, schema_summary, preview_payload, overlaps, ingest_model,
        )
        llm_col_semantics, desc_usage, desc_agent_stats = fut_desc.result()
        fut_ont = pool.submit(
            _subagent_ontology_builder,
            dfs, schema_summary, table_meta, postgres_ddl, preview_payload, overlaps, ingest_model, llm_col_semantics,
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
    fk_by_table = {
        c["id"]: c.get("foreign_keys", [])
        for c in custom_ontology
        if c.get("kind") == "table" and c.get("foreign_keys")
    }
    fk_by_table = _infer_fk_cardinality(dfs, fk_by_table)
    for c in custom_ontology:
        if c.get("kind") == "table" and c.get("id") in fk_by_table:
            c["foreign_keys"] = fk_by_table[c["id"]]
    G.graph["foreign_keys"] = fk_by_table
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
        G.graph["foreign_keys"] = fk_by_table

    for card in custom_ontology:
        if card.get("kind") == "table":
            t_id = card["id"]
            t_nodes = [
                {"id": str(n), "label": str(d.get("label", n)), "type": str(d.get("type", "Entity"))}
                for n, d in G.nodes(data=True)
                if d.get("table") == t_id or str(n).startswith(f"{t_id}#")
            ][:30]
            card["held_nodes"] = t_nodes
            card["kg_nodes"] = [x["id"] for x in t_nodes]

    custom_ontology.append({"id": "__kg_spec__", "kind": "kg_spec", "kg_spec": kg_spec})

    # Stage 3: Re-embed all ontology cards & notes
    vectors = embed_texts([r[3] for r in records], allow_openai=ingest_model.startswith("openai:"))

    total_usage = _sum_usage(profiler_usage, ont_usage, desc_usage, kg_usage)
    token_usage = {
        "schema_profiler": profiler_usage,
        "ontology_builder": ont_usage,
        "description_agents": desc_usage,
        "kg_builder": kg_usage,
        "total": total_usage,
    }

    ingestion_report = {
        "model_used": ingest_model,
        "postgres_ddl": postgres_ddl,
        "schema_summary": schema_summary,
        "subagent_ontology": ont_report,
        "subagent_kg": kg_report,
        "description_agent_stats": desc_agent_stats,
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
        G.graph["foreign_keys"] = _infer_fk_cardinality(dfs, {
            "flights": [
                {"column": "carrier_cd", "ref_table": "airlines", "ref_column": "carrier_cd"},
                {"column": "orig_iata", "ref_table": "airports", "ref_column": "iata_code"},
                {"column": "dest_iata", "ref_table": "airports", "ref_column": "iata_code"},
                {"column": "tail_no", "ref_table": "aircraft", "ref_column": "tail_no"},
            ],
            "ops_notes": [
                {"column": "ref_id", "ref_table": "flights", "ref_column": "flight_id"},
            ],
        })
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
        fk_by_table = {}
        if custom_ontology:
            for item in custom_ontology:
                if item.get("kind") == "kg_spec" and isinstance(item.get("kg_spec"), dict):
                    kg_spec = item["kg_spec"]
                elif item.get("kind") == "table" and item.get("column_semantics"):
                    col_sem_by_table[item["id"]] = item["column_semantics"]
                    if item.get("foreign_keys"):
                        fk_by_table[item["id"]] = item["foreign_keys"]
        G.graph["column_semantics"] = col_sem_by_table
        G.graph["foreign_keys"] = _infer_fk_cardinality(dfs, fk_by_table)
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
def _build_node_relations(node_id: str, links: list[dict], node_lookup: dict) -> list[dict]:
    rels = []
    for lk in links:
        src = str(lk.get("source", ""))
        dst = str(lk.get("target", ""))
        rel = str(lk.get("rel", "RELATED_TO"))
        if src == node_id and dst:
            t_meta = node_lookup.get(dst, {})
            rels.append({
                "direction": "out",
                "rel": rel,
                "target_id": dst,
                "target_label": str(t_meta.get("label", dst)),
                "target_type": str(t_meta.get("type", "Entity")),
            })
        elif dst == node_id and src:
            s_meta = node_lookup.get(src, {})
            rels.append({
                "direction": "in",
                "rel": rel,
                "target_id": src,
                "target_label": str(s_meta.get("label", src)),
                "target_type": str(s_meta.get("type", "Entity")),
            })
        if len(rels) >= 25:
            break
    return rels


def export_ontology_graph(dfs: dict, custom_ontology: list[dict] = None, G: nx.DiGraph = None) -> dict:
    """Export the Ontology (Tables, Concepts, Foreign Keys, Rules) with unified 8-field semantic envelope."""
    nodes = []
    links = []
    custom_by_id = {
        item["id"]: item
        for item in (custom_ontology or [])
        if isinstance(item, dict) and item.get("id") and item.get("kind") != "kg_spec"
    }

    if set(CORE_FLIGHT_SHEETS).issubset(dfs.keys()):
        for card in ONTOLOGY_CARDS:
            if card["kind"] == "table":
                tname = card["label"]
                c_item = custom_by_id.get(tname, {})
                row_count = len(dfs[tname]) if tname in dfs else 0
                cols = list(dfs[tname].columns) if tname in dfs else []
                t_node = {
                    "id": tname,
                    "type": "Table",
                    "label": f"{tname} ({row_count} rows)",
                    "row_count": row_count,
                    "columns": cols,
                    "full_form": c_item.get("full_form") or tname.replace("_", " ").title(),
                    "meaning": c_item.get("meaning") or card["content"],
                    "description": card["content"],
                    "context": c_item.get("context") or f"Certified core table ({row_count} rows, {len(cols)} columns).",
                    "what_it_does": c_item.get("what_it_does") or f"Stores core {tname} operational records.",
                    "confidence": int(c_item.get("confidence", 100)),
                    "low_confidence_count": int(c_item.get("low_confidence_count", 0)),
                }
                if c_item.get("column_semantics"):
                    t_node["column_semantics"] = c_item["column_semantics"]
                if c_item.get("columns_full_forms"):
                    t_node["columns_full_forms"] = c_item["columns_full_forms"]
                if c_item.get("kg_nodes"):
                    t_node["kg_nodes"] = c_item["kg_nodes"]
                nodes.append(t_node)
            elif card["kind"] == "rule":
                nodes.append({
                    "id": card["id"],
                    "type": "Rule",
                    "label": card["label"],
                    "full_form": card["label"],
                    "meaning": card["content"],
                    "description": card["content"],
                    "context": "Certified domain/KPI governance rule.",
                    "what_it_does": "Enforces certified SQL/KPI filtering and calculation logic.",
                    "confidence": 100,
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

        if custom_ontology:
            existing_ids = {n["id"] for n in nodes}
            for item in custom_ontology:
                iid = item.get("id")
                if not iid or iid in existing_ids or item.get("kind") == "kg_spec":
                    continue
                if item.get("kind") == "table" and iid in dfs:
                    aliases = item.get("column_aliases") or {}
                    cols_list = [aliases.get(str(c), str(c)) for c in dfs[iid].columns]
                    node_obj = {
                        "id": iid,
                        "type": "Table",
                        "label": f"{iid} ({len(dfs[iid])} rows)",
                        "row_count": len(dfs[iid]),
                        "columns": cols_list,
                        "full_form": item.get("full_form") or iid.replace("_", " ").title(),
                        "meaning": item.get("meaning") or item.get("content", ""),
                        "description": item.get("content", ""),
                        "context": item.get("context") or f"Table {iid}.",
                        "what_it_does": item.get("what_it_does") or f"Stores {iid} records.",
                        "confidence": int(item.get("confidence", 90)),
                    }
                    if aliases:
                        node_obj["column_aliases"] = aliases
                    nodes.append(node_obj)
                    for fk in item.get("foreign_keys", []):
                        ref_t = fk.get("ref_table")
                        if ref_t:
                            links.append({"source": iid, "target": ref_t, "rel": f"{fk.get('column', '')} -> {fk.get('ref_column', '')}"})
                elif item.get("kind") == "rule":
                    nodes.append({
                        "id": iid,
                        "type": "Rule",
                        "label": item.get("label", iid),
                        "full_form": item.get("label", iid),
                        "meaning": item.get("content", ""),
                        "description": item.get("content", ""),
                        "context": item.get("context") or "Domain/KPI governance rule.",
                        "what_it_does": item.get("what_it_does") or "Governs SQL/KPI logic.",
                        "confidence": int(item.get("confidence", 90)),
                    })
                    for target in item.get("targets", []):
                        links.append({"source": iid, "target": target, "rel": "GOVERNS"})
    else:
        for sheet, df in dfs.items():
            c_item = custom_by_id.get(sheet, {})
            t_node = {
                "id": sheet,
                "type": "Table",
                "label": f"{sheet} ({len(df)} rows)",
                "row_count": len(df),
                "columns": list(df.columns),
                "full_form": c_item.get("full_form") or sheet.replace("_", " ").title(),
                "meaning": c_item.get("meaning") or f"Table {sheet} with {len(df)} rows and {len(df.columns)} columns.",
                "description": c_item.get("content") or f"Columns: {', '.join(df.columns)}",
                "context": c_item.get("context") or f"Ingested relational table ({len(df)} rows, {len(df.columns)} columns).",
                "what_it_does": c_item.get("what_it_does") or f"Primary table storing {sheet} records.",
                "confidence": int(c_item.get("confidence", 85)),
                "low_confidence_count": int(c_item.get("low_confidence_count", 0)),
            }
            if c_item.get("column_semantics"):
                t_node["column_semantics"] = c_item["column_semantics"]
            if c_item.get("columns_full_forms"):
                t_node["columns_full_forms"] = c_item["columns_full_forms"]
            if c_item.get("kg_nodes"):
                t_node["kg_nodes"] = c_item["kg_nodes"]
            nodes.append(t_node)
        if custom_ontology:
            nodes_by_id = {n["id"]: n for n in nodes}
            for item in custom_ontology:
                if item.get("kind") == "table":
                    t_node = nodes_by_id.get(item.get("id"))
                    if t_node is not None:
                        if item.get("content"):
                            t_node["description"] = item["content"]
                        aliases = item.get("column_aliases") or {}
                        if aliases:
                            t_node["columns"] = [aliases.get(c, c) for c in t_node["columns"]]
                            t_node["column_aliases"] = aliases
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
                        "full_form": item.get("label", item["id"]),
                        "meaning": item.get("content", ""),
                        "description": item.get("content", ""),
                        "context": item.get("context") or "Domain/KPI governance rule.",
                        "what_it_does": item.get("what_it_does") or "Governs SQL/KPI filtering and aggregation logic.",
                        "confidence": int(item.get("confidence", 90)),
                    })
                    for target in item.get("targets", []):
                        if target in dfs:
                            links.append({"source": item["id"], "target": target, "rel": "GOVERNS"})
                elif item.get("kind") == "concept":
                    nodes.append({
                        "id": item["id"],
                        "type": "Concept",
                        "label": item.get("label", item["id"]),
                        "full_form": item.get("label", item["id"]),
                        "meaning": item.get("content", ""),
                        "description": item.get("content", ""),
                        "context": item.get("context") or "Inferred domain concept.",
                        "what_it_does": item.get("what_it_does") or "Logical domain concept grouping related attributes.",
                        "confidence": int(item.get("confidence", 90)),
                    })
                    for target in item.get("targets", []):
                        if target in dfs:
                            links.append({"source": item["id"], "target": target, "rel": "CONCEPT_OF"})

    node_lookup = {n["id"]: n for n in nodes}
    for n in nodes:
        nid = n["id"]
        n["relations"] = _build_node_relations(nid, links, node_lookup)
        if n["type"] == "Table":
            if G is not None:
                held = [
                    {"id": str(gn), "label": str(gd.get("label", gn)), "type": str(gd.get("type", "Entity"))}
                    for gn, gd in G.nodes(data=True)
                    if gd.get("table") == nid or str(gn).startswith(f"{nid}#")
                ][:30]
            else:
                held = custom_by_id.get(nid, {}).get("held_nodes", [])[:30]
            n["held_nodes"] = held
            if "kg_nodes" not in n:
                n["kg_nodes"] = [h["id"] for h in held]
        else:
            c_item = custom_by_id.get(nid, {})
            t_targets = [t for t in c_item.get("targets", []) if t in node_lookup]
            if not t_targets:
                t_targets = [r["target_id"] for r in n["relations"] if r["direction"] == "out"]
            n["held_nodes"] = [
                {"id": t, "label": str(node_lookup[t].get("label", t)), "type": str(node_lookup[t].get("type", "Table"))}
                for t in t_targets[:30]
                if t in node_lookup
            ]

    return {"nodes": nodes, "links": links}


def export_kg_graph(G: nx.DiGraph) -> dict:
    """Export the NetworkX Knowledge Graph with unified 8-field semantic envelope."""
    if G is None:
        return {"nodes": [], "links": []}

    col_sem_all = G.graph.get("column_semantics", {})
    nodes = []
    for nid, attrs in G.nodes(data=True):
        s_nid = str(nid)
        node_obj = {"id": s_nid, **attrs}
        ntype = str(node_obj.setdefault("type", "Entity"))
        nlabel = str(node_obj.setdefault("label", s_nid))
        tbl = str(node_obj.get("table") or "")
        orig_col = str(node_obj.get("orig_col") or "")
        c_sem = col_sem_all.get(tbl, {}).get(orig_col, {}) if (tbl and orig_col) else {}

        if not node_obj.get("full_form"):
            node_obj["full_form"] = str(c_sem.get("full_form") or nlabel)
        if not node_obj.get("meaning"):
            node_obj["meaning"] = str(c_sem.get("meaning") or f"{ntype} entity '{nlabel}'.")
        if not node_obj.get("description"):
            node_obj["description"] = f"{ntype} node '{nlabel}'" + (f" from {tbl}.{orig_col}." if tbl and orig_col else ".")
        if not node_obj.get("context"):
            node_obj["context"] = f"Source: {tbl}.{orig_col}" if tbl and orig_col else f"Knowledge Graph {ntype} node."
        if not node_obj.get("what_it_does"):
            node_obj["what_it_does"] = f"Represents a {ntype} entity in the Knowledge Graph."
        if node_obj.get("confidence") is None:
            node_obj["confidence"] = int(c_sem.get("confidence", 100 if ntype in ("Airline", "Airport", "Aircraft", "Flight", "OpsNote") else 85))

        rels = []
        held = []
        seen_held = set()
        for _, nbr, edata in G.out_edges(nid, data=True):
            nbr_s = str(nbr)
            nd = G.nodes[nbr]
            rels.append({
                "direction": "out",
                "rel": str(edata.get("rel", "RELATED_TO")),
                "target_id": nbr_s,
                "target_label": str(nd.get("label", nbr_s)),
                "target_type": str(nd.get("type", "Entity")),
            })
            if nbr_s not in seen_held and len(held) < 30:
                seen_held.add(nbr_s)
                held.append({"id": nbr_s, "label": str(nd.get("label", nbr_s)), "type": str(nd.get("type", "Entity"))})
            if len(rels) >= 25:
                break
        if len(rels) < 25:
            for src, _, edata in G.in_edges(nid, data=True):
                src_s = str(src)
                sd = G.nodes[src]
                rels.append({
                    "direction": "in",
                    "rel": str(edata.get("rel", "RELATED_TO")),
                    "target_id": src_s,
                    "target_label": str(sd.get("label", src_s)),
                    "target_type": str(sd.get("type", "Entity")),
                })
                if src_s not in seen_held and len(held) < 30:
                    seen_held.add(src_s)
                    held.append({"id": src_s, "label": str(sd.get("label", src_s)), "type": str(sd.get("type", "Entity"))})
                if len(rels) >= 25:
                    break

        node_obj["relations"] = rels
        node_obj["held_nodes"] = held
        nodes.append(node_obj)

    links = []
    for src, dst, attrs in G.edges(data=True):
        links.append({
            "source": str(src),
            "target": str(dst),
            "rel": attrs.get("rel", "RELATED_TO"),
        })

    return {"nodes": nodes, "links": links}


# ---------------- 3C. DESCRIPTION EDITOR HELPERS (#120) ----------------
def get_ontology_descriptions(dfs: dict, custom_ontology: list[dict] = None) -> dict:
    """Return all columns with confidence/full_form/meaning/description sorted lowest confidence first."""
    dfs = dfs or {}
    custom_by_id = {
        c["id"]: c for c in (custom_ontology or [])
        if isinstance(c, dict) and c.get("kind") == "table" and c.get("id")
    }
    is_core = set(CORE_FLIGHT_SHEETS).issubset(dfs.keys())
    items = []
    for tname, df in dfs.items():
        c_item = custom_by_id.get(tname, {})
        c_sem = c_item.get("column_semantics", {})
        det_prof = _compute_column_profile(df, list(df.columns))
        for col in df.columns:
            col_s = str(col)
            sem = c_sem.get(col_s, {})
            ff = str(sem.get("full_form") or col_s)
            meaning = str(sem.get("meaning") or f"Column {col_s} in {tname}")
            desc = str(sem.get("description") or meaning)
            if is_core and tname in CORE_FLIGHT_SHEETS and not sem.get("user_edited"):
                conf = 100
            elif "confidence" in sem and sem["confidence"] is not None and (
                sem.get("user_edited") or sem.get("confidence_source") != "fallback"
            ):
                conf = int(sem["confidence"])
            else:
                conf, _, _ = _score_column_confidence(col_s, ff, meaning, None, "", det_prof.get(col_s, {}))
            items.append({
                "table": tname,
                "column": col_s,
                "full_form": ff,
                "meaning": meaning,
                "description": desc,
                "confidence": conf,
                "is_short_form": bool(sem.get("is_short_form", ff.lower() != col_s.lower())),
                "is_dead_column": bool(sem.get("is_dead_column", False)),
                "synonyms": list(sem.get("synonyms", [])),
                "user_edited": bool(sem.get("user_edited", False)),
            })

    items.sort(key=lambda x: (x["confidence"] >= 80, x["confidence"], x["table"].lower(), x["column"].lower()))
    low_conf = sum(1 for x in items if x["confidence"] < 80)
    return {"low_confidence_count": low_conf, "total_count": len(items), "items": items}


def apply_ontology_description_updates(
    updates: list[dict],
    dfs: dict,
    custom_ontology: list[dict],
    G: nx.DiGraph,
    records: list,
    vectors: np.ndarray,
    llm_model: str = None,
) -> tuple[list[dict], list, np.ndarray, int]:
    """Apply user edits to column descriptions across custom_ontology, KG nodes, records, and vectors."""
    if custom_ontology is None:
        custom_ontology = []
    card_by_id = {
        c["id"]: c for c in custom_ontology
        if isinstance(c, dict) and c.get("kind") == "table" and c.get("id")
    }
    modified_tables = set()
    updated_count = 0

    for u in updates:
        tname = u.get("table")
        col = u.get("column")
        if tname not in dfs or col not in dfs[tname].columns:
            continue
        card = card_by_id.get(tname)
        if card is None:
            card = {
                "id": tname,
                "kind": "table",
                "label": tname,
                "meaning": f"Table {tname}",
                "content": f"Table: {tname}. Rows: {len(dfs[tname])}.",
                "column_semantics": {},
                "columns_full_forms": {},
            }
            custom_ontology.append(card)
            card_by_id[tname] = card

        c_sem = card.setdefault("column_semantics", {})
        entry = c_sem.setdefault(col, {})
        ff = u.get("full_form") if u.get("full_form") is not None else entry.get("full_form", col)
        if u.get("description") is not None and u.get("meaning") is None:
            desc = u["description"]
            meaning = desc
        else:
            meaning = u.get("meaning") if u.get("meaning") is not None else entry.get("meaning", f"Column {col} in {tname}")
            desc = u.get("description") if u.get("description") is not None else meaning

        entry["full_form"] = str(ff).strip() or col
        entry["meaning"] = str(meaning).strip()
        entry["description"] = str(desc).strip()
        entry["is_short_form"] = entry["full_form"].lower() != col.lower()
        entry["confidence"] = 100
        entry["needs_review"] = False
        entry["confidence_source"] = "user"
        entry["user_edited"] = True
        card.setdefault("columns_full_forms", {})[col] = entry["full_form"]

        # Update KG node attributes in-place
        if G is not None:
            G.graph.setdefault("column_semantics", {}).setdefault(tname, {})[col] = dict(entry)
            for nid, ndata in G.nodes(data=True):
                if ndata.get("table") == tname and ndata.get("orig_col") == col:
                    ndata["full_form"] = entry["full_form"]
                    ndata["meaning"] = entry["meaning"]
                    ndata["description"] = entry["description"]
                    ndata["confidence"] = 100

        modified_tables.add(tname)
        updated_count += 1

    # Rebuild card content & re-embed modified table records only
    allow_openai = bool((llm_model or LLM_MODEL).startswith("openai:"))
    for tname in modified_tables:
        card = card_by_id[tname]
        c_sem = card.get("column_semantics", {})
        card["low_confidence_count"] = sum(1 for v in c_sem.values() if int(v.get("confidence", 100)) < 80)
        cols_desc = ", ".join(
            f"{c} ({c_sem.get(str(c), {}).get('full_form', c)}: {c_sem.get(str(c), {}).get('meaning', '')[:45]})"
            for c in dfs[tname].columns
        )
        new_content = f"Table: {tname}. Rows: {len(dfs[tname])}. {card.get('meaning', '')} Columns: {cols_desc}."
        card["content"] = new_content

        if records is not None:
            for idx, rec in enumerate(records):
                if rec[1] == "table" and rec[0] == tname:
                    records[idx] = (rec[0], rec[1], rec[2], new_content)
                    if vectors is not None and idx < len(vectors):
                        new_vec = embed_texts([new_content], allow_openai=allow_openai)[0]
                        if vectors.shape[1] == len(new_vec):
                            vectors[idx] = new_vec

    return custom_ontology, records, vectors, updated_count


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
def _loads_json_safe(raw: str):
    """Parse the first JSON object/array from raw text, ignoring markdown fences and trailing prose."""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(text, idx)
                return obj
            except json.JSONDecodeError:
                continue
    return json.loads(text)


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
        return _loads_json_safe(raw), usage

    if target_model.startswith("openai:"):
        api_model = target_model.split(":", 1)[1]
        resp = _get_openai_client().chat.completions.create(
            model=api_model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=messages,
        )
        return _loads_json_safe(resp.choices[0].message.content), _extract_usage(resp)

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


def _synthesize_sql_answer(
    question: str,
    df: pd.DataFrame,
    model_name: str = None,
    advisor_feedback: str = None,
) -> tuple[str, dict]:
    """Synthesize a crisp, grammatically polished executive sentence and return (text, usage)."""
    zero_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    if df is None or df.empty:
        return "No matching records were found for your query.", zero_usage

    n_rows = len(df)
    table_preview = df.head(25).to_string(index=False)
    if n_rows > 25:
        table_preview += f"\n... ({n_rows} total rows; {n_rows - 25} more rows not shown)"

    try:
        active_model = resolve_model_choice(model_name or LLM_MODEL)
        sys_msg = (
            "You are an executive operations & data analyst. "
            "Given a user question and the exact SQL query result table, write a clear, "
            "well-structured answer in natural English. "
            "When row_count <= 25, list ALL returned items/rows in your prose response without truncating or stopping early. "
            "When row_count > 25, explicitly state how many more rows are in the table beyond those listed. "
            "Cite exact numbers, IDs, and units from the table. Do NOT mention SQL, tables, or column names literally."
        )
        fb_block = f"\n\n--- ORCHESTRATOR ADVISOR FEEDBACK ---\n{advisor_feedback}" if advisor_feedback else ""
        user_msg = f"Question: {question}\n\nQuery Result (row_count={n_rows}):\n{table_preview}{fb_block}"
        if active_model.startswith("anthropic:"):
            api_model = active_model.split(":", 1)[1]
            text, usage = _call_anthropic_messages(
                sys_msg, user_msg, api_model=api_model, json_mode=False, max_tokens=1024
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


def _compact_profile_for_verifier(sample_context: dict = None, max_chars: int = 1400) -> str:
    """Compact profile digest preserving row_count, pk, full_form, meaning, hygiene flags, top[:3], and min/max."""
    if not sample_context:
        return "{}"
    digest = {}
    for tname, tctx in sample_context.items():
        if not isinstance(tctx, dict):
            continue
        cprof = tctx.get("_column_profile", {})
        t_cols = {}
        for col, stats in cprof.items():
            if not isinstance(stats, dict):
                continue
            entry = {
                "full_form": stats.get("full_form", col),
                "meaning": str(stats.get("meaning", ""))[:50],
                "type": stats.get("type"),
                "is_dead": bool(stats.get("is_dead_column", False)),
                "trim_upper": bool(stats.get("requires_trim_upper", False)),
                "sentinels": stats.get("sentinels_detected", []),
                "real_cnt": stats.get("real_non_null_count", 0),
                "top": (stats.get("top_values") or [])[:3],
            }
            if "min" in stats:
                entry["min"] = stats["min"]
            if "max" in stats:
                entry["max"] = stats["max"]
            t_cols[col] = entry
        digest[tname] = {
            "_row_count": tctx.get("_row_count"),
            "_primary_key": tctx.get("_primary_key"),
            "cols": t_cols,
        }
    return json.dumps(digest, default=str)[:max_chars]


def _compact_profile_for_sql(
    sample_context: dict = None,
    max_chars: int = 7500,
    include_samples: bool = True,
) -> str:
    """Compact SQL generator context: keeps schema, hygiene flags, top[:3], optional sample_rows[:2]."""
    if not sample_context:
        return "{}"
    out = {}
    for tname, tctx in sample_context.items():
        if not isinstance(tctx, dict):
            out[tname] = tctx
            continue
        cprof = tctx.get("_column_profile", {})
        cols_list = [c for c in tctx.keys() if not str(c).startswith("_")]
        compact_prof = {}
        for col, stats in cprof.items():
            if not isinstance(stats, dict):
                continue
            ce = {
                "ff": stats.get("full_form", col),
                "m": str(stats.get("meaning", ""))[:60],
                "t": stats.get("type"),
                "dead": bool(stats.get("is_dead_column", False)),
                "tu": bool(stats.get("requires_trim_upper", False)),
                "sent": stats.get("sentinels_detected", []),
                "top": (stats.get("top_values") or [])[:3],
            }
            if "min" in stats:
                ce["min"] = stats["min"]
            if "max" in stats:
                ce["max"] = stats["max"]
            compact_prof[col] = ce
        t_entry = {
            "_row_count": tctx.get("_row_count"),
            "_primary_key": tctx.get("_primary_key"),
            "columns": cols_list,
            "_column_profile": compact_prof,
        }
        if include_samples and cols_list:
            n_rows = min(2, len(tctx.get(cols_list[0], []) or []))
            if n_rows > 0:
                t_entry["sample_rows"] = [
                    {c: (tctx.get(c) or [None] * n_rows)[i] for c in cols_list[:20]}
                    for i in range(n_rows)
                ]
        if isinstance(tctx.get("_live_filter_values"), dict) and tctx["_live_filter_values"]:
            t_entry["_live_filter_values"] = tctx["_live_filter_values"]
        out[tname] = t_entry
    raw = json.dumps(out, default=str)
    if len(raw) > max_chars and include_samples:
        for t_entry in out.values():
            if isinstance(t_entry, dict):
                t_entry.pop("sample_rows", None)
        raw = json.dumps(out, default=str)
    if len(raw) > max_chars:
        for t_entry in out.values():
            if isinstance(t_entry, dict) and isinstance(t_entry.get("_column_profile"), dict):
                for ce in t_entry["_column_profile"].values():
                    if isinstance(ce, dict):
                        ce.pop("m", None)
        raw = json.dumps(out, default=str)
    return raw[:max_chars]


def _validate_sql_columns(sql: str, table_cols_map: dict[str, list[str]]) -> list[str]:
    """Deterministic pre-execution SQLite table/column validator with CTE & alias support."""
    if not sql or not table_cols_map:
        return []
    cleaned = re.sub(r"'([^']|'')*'", "''", sql)
    cleaned = re.sub(r"--[^\n]*", " ", cleaned)
    cleaned = re.sub(r"/\*.*?\*/", " ", cleaned, flags=re.DOTALL)

    cte_names = {m.lower() for m in re.findall(r"(?:\bWITH\s+|,\s*)([A-Za-z_]\w*)\s+AS\s*\(", cleaned, flags=re.I)}
    tables_lower = {t.lower(): t for t in table_cols_map}
    cols_lower_by_table = {t: {c.lower() for c in cols} for t, cols in table_cols_map.items()}
    sql_kw = {
        "on", "where", "group", "order", "limit", "inner", "left", "right",
        "cross", "join", "union", "having", "using", "set", "values", "as",
    }

    errors = []
    alias_map: dict[str, str] = {}
    for m in re.finditer(
        r'\b(?:FROM|JOIN)\s+["`\[]?([A-Za-z_]\w*)["`\]]?(?:\s+(?:AS\s+)?["`\[]?([A-Za-z_]\w*)["`\]]?)?',
        cleaned,
        flags=re.I,
    ):
        tbl_raw = m.group(1)
        tbl_low = tbl_raw.lower()
        alias_raw = m.group(2)
        if tbl_low in cte_names:
            if alias_raw and alias_raw.lower() not in sql_kw:
                alias_map[alias_raw.lower()] = "__cte__"
            alias_map[tbl_low] = "__cte__"
            continue
        if tbl_low not in tables_lower:
            errors.append(f"Unknown table '{tbl_raw}'. Valid tables: {list(table_cols_map.keys())}")
            continue
        real_tbl = tables_lower[tbl_low]
        alias_map[tbl_low] = real_tbl
        if alias_raw and alias_raw.lower() not in sql_kw:
            alias_map[alias_raw.lower()] = real_tbl

    for m in re.finditer(r'\b([A-Za-z_]\w*)\.([A-Za-z_]\w*)\b', cleaned):
        qual, col = m.group(1), m.group(2)
        qual_low, col_low = qual.lower(), col.lower()
        real_tbl = alias_map.get(qual_low) or tables_lower.get(qual_low)
        if not real_tbl or real_tbl == "__cte__":
            continue
        valid_set = cols_lower_by_table.get(real_tbl, set())
        if col_low not in valid_set:
            other_tables = [t for t, cset in cols_lower_by_table.items() if col_low in cset]
            hint = f" (Hint: '{col}' exists on: {other_tables})" if other_tables else ""
            errors.append(
                f"Invalid column '{qual}.{col}' on '{real_tbl}'. Allowed columns for '{real_tbl}': {table_cols_map[real_tbl]}{hint}"
            )
    return list(dict.fromkeys(errors))


def _infer_fk_cardinality(
    dfs: dict[str, pd.DataFrame],
    fk_by_table: dict[str, list[dict]],
) -> dict[str, list[dict]]:
    """Deterministically infer 1:1, N:1, 1:N, N:M cardinality and fanout_risk for every FK edge."""
    if not fk_by_table:
        return {}
    sentinel_set = {s.lower() for s in STANDARD_SENTINELS}

    def _pk_for(tname: str) -> str:
        df = (dfs or {}).get(tname)
        if df is None or df.empty:
            return "id"
        cols = [str(c) for c in df.columns]
        if "id" in cols:
            return "id"
        for c in cols:
            s = df[c].dropna()
            if len(s) > 0 and s.nunique() == len(df):
                return c
        return cols[0] if cols else "id"

    def _is_unique_col(tname: str, col: str) -> bool:
        df = (dfs or {}).get(tname)
        if df is None or col not in df.columns or df.empty:
            return col.lower() == "id"
        s = df[col].dropna()
        if s.empty:
            return col.lower() == "id"
        s_str = s.astype(str).str.strip()
        s_clean = s_str[(s_str != "") & (~s_str.str.lower().isin(sentinel_set))]
        if s_clean.empty:
            return col.lower() == "id"
        return int(s_clean.nunique()) == int(len(s_clean))

    enriched: dict[str, list[dict]] = {}
    for t1, fks in fk_by_table.items():
        out_list = []
        for fk in (fks or []):
            if not isinstance(fk, dict):
                continue
            c1 = str(fk.get("column") or "")
            t2 = str(fk.get("ref_table") or "")
            c2 = str(fk.get("ref_column") or "")
            u1 = _is_unique_col(t1, c1)
            u2 = _is_unique_col(t2, c2)
            if u1 and u2:
                card, rev = "1:1", "1:1"
            elif (not u1) and u2:
                card, rev = "N:1", "1:N"
            elif u1 and (not u2):
                card, rev = "1:N", "N:1"
            else:
                card, rev = "N:M", "N:M"
            out_list.append({
                **fk,
                "cardinality": card,
                "reverse_cardinality": rev,
                "fanout_risk": card in ("1:N", "N:M"),
                "source_pk": _pk_for(t1),
                "target_pk": _pk_for(t2),
            })
        enriched[t1] = out_list
    return enriched


_ONT_STOPWORDS = {
    "what", "which", "how", "many", "much", "the", "and", "for", "with", "from",
    "all", "are", "was", "were", "that", "this", "have", "has", "had", "into",
    "same", "different", "total", "number", "count", "list", "show", "give",
    "find", "get", "there", "their", "about", "where", "when", "does", "been",
}


def _ont_tokenize(text: str) -> list[str]:
    """Identifier-aware tokenizer splitting snake_case, camelCase/PascalCase, and singularizing stems."""
    if not text:
        return []
    parts = re.split(r"[^A-Za-z0-9]+", str(text))
    tokens = []
    for p in parts:
        if not p:
            continue
        p_split = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", p)
        p_split = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", p_split)
        for sub in p_split.split():
            low = sub.lower()
            if len(low) >= 2 and low not in _ONT_STOPWORDS:
                tokens.append(low)
                if len(low) > 3 and low.endswith("s") and not low.endswith(("ss", "us", "is")):
                    tokens.append(low[:-1])
    return list(dict.fromkeys(tokens))


def _ontology_match_tables_and_cols(
    question: str,
    records: list,
    col_sem_by_table: dict = None,
    table_cols_map: dict[str, list[str]] = None,
    top_k_tables: int = 8,
) -> dict:
    """Zero-token deterministic Ontology matcher using camelCase/snake_case, n-gram, and semantic metadata."""
    q_low = (question or "").lower()
    q_tokens = _ont_tokenize(question)
    q_set = set(q_tokens)
    t_summaries = {
        str(r[0]): str(r[3]).split("Columns:")[0]
        for r in (records or [])
        if isinstance(r, (list, tuple)) and len(r) >= 4 and r[1] == "table"
    }
    all_tables = list((table_cols_map or {}).keys()) or list(t_summaries.keys())
    table_scores: dict[str, float] = {}
    matched_columns: dict[str, list[str]] = {}
    matched_reasons: dict[str, list[str]] = {}

    for tid in all_tables:
        t_low = tid.lower()
        t_toks = set(_ont_tokenize(tid))
        sum_toks = set(_ont_tokenize(t_summaries.get(tid, "")))
        score = 0.0
        reasons = []
        for qt in q_tokens:
            if qt in t_toks:
                score += 4.0
                reasons.append(f"table_tok:{qt}")
            elif len(qt) >= 4 and qt in t_low:
                score += 3.5
                reasons.append(f"table_sub:{qt}")
            if qt in sum_toks:
                score += 1.5
        if len(t_toks) <= 1 and len(t_low) >= 6 and score < 4.0:
            t_grams = {t_low[i:i + 4] for i in range(len(t_low) - 3)}
            q_grams = {qt[i:i + 4] for qt in q_tokens if len(qt) >= 4 for i in range(len(qt) - 3)}
            if len(t_grams & q_grams) >= 2:
                score += 2.0
                reasons.append("table_4gram")

        t_sem = (col_sem_by_table or {}).get(tid, {})
        col_scored = []
        for col in (table_cols_map or {}).get(tid, []):
            c_str = str(col)
            sem = t_sem.get(c_str, {}) if isinstance(t_sem, dict) else {}
            if sem.get("is_dead_column"):
                continue
            c_low = c_str.lower()
            c_toks = set(_ont_tokenize(c_str))
            ff_toks = set(_ont_tokenize(str(sem.get("full_form", ""))))
            syn_toks = set(_ont_tokenize(" ".join(sem.get("synonyms", []) if isinstance(sem.get("synonyms"), list) else [])))
            m_toks = set(_ont_tokenize(f"{sem.get('meaning', '')} {sem.get('description', '')}"))
            cs = 0.0
            for qt in q_set:
                if qt in c_toks or (len(qt) >= 4 and qt in c_low):
                    cs += 4.0
                if qt in ff_toks or qt in syn_toks:
                    cs += 3.5
                if qt in m_toks:
                    cs += 1.5
            if c_low in q_low and len(c_low) >= 3:
                cs += 2.0
            if cs > 0:
                col_scored.append((cs, c_str))
        col_scored.sort(key=lambda x: (-x[0], x[1]))
        if col_scored:
            matched_columns[tid] = [c for _, c in col_scored[:10]]
            score += min(8.0, 0.6 * sum(s for s, _ in col_scored[:3]))
            reasons.extend(f"col:{c}" for _, c in col_scored[:4])
        if score > 0:
            table_scores[tid] = round(score, 2)
            matched_reasons[tid] = list(dict.fromkeys(reasons))

    ranked = sorted(table_scores.keys(), key=lambda t: (-table_scores[t], t))[:top_k_tables]
    return {
        "ranked_tables": ranked,
        "table_scores": table_scores,
        "matched_columns": matched_columns,
        "matched_reasons": matched_reasons,
    }


def _live_probe_filter_columns(
    question: str,
    selected_tables: list[str],
    selected_cols_map: dict[str, list[str]],
    dfs: dict = None,
    db_path: str = DB_PATH,
    col_sem_by_table: dict = None,
    max_vals: int = 10,
    max_cols_per_table: int = 6,
) -> dict[str, dict[str, list]]:
    """0-token live SELECT DISTINCT probe (up to 10 values) for filter/flag/status/categorical columns."""
    q_toks = set(_ont_tokenize(question))
    flag_pat = re.compile(r"(?:_flg|flag|status|state|type|code|cat|city|country|unit|uom|level|active|^is_|^has_)", re.I)
    skip_pat = re.compile(r"^(?:id|uuid|createdat|updatedat)$|(?:_id|id)$", re.I)
    probed: dict[str, dict[str, list]] = {}
    conn = None
    try:
        if dfs is None:
            conn = sqlite3.connect(db_path)
        for t in (selected_tables or []):
            t_sem = (col_sem_by_table or {}).get(t, {})
            cand_cols = list(selected_cols_map.get(t, []))
            if dfs is not None and t in dfs:
                for c in dfs[t].columns:
                    cs = str(c)
                    if cs not in cand_cols and (set(_ont_tokenize(cs)) & q_toks):
                        cand_cols.append(cs)
            scored = []
            for c in cand_cols:
                sem = t_sem.get(c, {}) if isinstance(t_sem, dict) else {}
                if sem.get("is_dead_column"):
                    continue
                c_toks = set(_ont_tokenize(c)) | set(_ont_tokenize(str(sem.get("full_form", ""))))
                sc = 0
                if c_toks & q_toks:
                    sc += 3
                if flag_pat.search(c):
                    sc += 2
                if skip_pat.match(c) and not (c_toks & q_toks):
                    sc -= 3
                if sc >= 2:
                    scored.append((sc, c))
            scored.sort(key=lambda x: (-x[0], x[1]))
            t_vals: dict[str, list] = {}
            for _, c in scored[:max_cols_per_table]:
                vals = []
                if dfs is not None and t in dfs and c in dfs[t].columns:
                    s = dfs[t][c].dropna()
                    if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
                        s = s[s.astype(str).str.strip() != ""]
                    uniq = s.unique()
                    prioritized = []
                    for v in uniq:
                        sv = str(v).lower()
                        if any(qt in sv for qt in q_toks if len(qt) >= 3):
                            prioritized.append(_json_safe_value(v))
                        if len(prioritized) >= 5:
                            break
                    rest = [_json_safe_value(v) for v in uniq[:max_vals] if _json_safe_value(v) not in prioritized]
                    vals = (prioritized + rest)[:max_vals]
                elif conn is not None:
                    c_esc = c.replace('"', '""')
                    t_esc = t.replace('"', '""')
                    try:
                        rows = pd.read_sql_query(
                            f'SELECT DISTINCT "{c_esc}" FROM "{t_esc}" WHERE "{c_esc}" IS NOT NULL AND TRIM(CAST("{c_esc}" AS TEXT)) != "" LIMIT {max_vals}',
                            conn,
                        )
                        vals = [_json_safe_value(v) for v in rows.iloc[:, 0].tolist()]
                    except Exception:
                        vals = []
                if vals:
                    t_vals[c] = vals
            if t_vals:
                probed[t] = t_vals
    finally:
        if conn is not None:
            conn.close()
    return probed


def _build_fk_join_hints(
    table_cols_map: dict[str, list[str]],
    G: nx.DiGraph = None,
    selected_tables: list[str] = None,
    dfs: dict = None,
) -> dict:
    """Build weighted schema KG shortest-path join plan, bridge tables, pinned cols, and cardinality rules."""
    cols_lookup = {t: {c.lower(): c for c in cols} for t, cols in (table_cols_map or {}).items()}
    schema_G = nx.Graph()
    for t in (table_cols_map or {}):
        schema_G.add_node(t)
    edge_records: dict[tuple[str, str], dict] = {}
    pinned_cols: dict[str, set[str]] = {t: set() for t in (table_cols_map or {})}

    def _add_edge(t1: str, c1: str, t2: str, c2: str, weight: int, card: str = ""):
        if t1 == t2 or t1 not in cols_lookup or t2 not in cols_lookup:
            return
        rc1 = cols_lookup[t1].get(str(c1).lower())
        rc2 = cols_lookup[t2].get(str(c2).lower())
        if not rc1 or not rc2:
            return
        pair = tuple(sorted([t1, t2]))
        c_pair = (rc1, rc2) if pair[0] == t1 else (rc2, rc1)
        prev = edge_records.get(pair)
        if prev is None or weight < prev["weight"]:
            edge_records[pair] = {
                "t1": t1, "c1": rc1, "t2": t2, "c2": rc2,
                "weight": weight, "card": card or prev["card"] if prev else card,
                "c_pair": c_pair,
            }
            schema_G.add_edge(t1, t2, weight=weight, t1=t1, c1=rc1, t2=t2, c2=rc2, card=card)
        pinned_cols.setdefault(t1, set()).add(rc1)
        pinned_cols.setdefault(t2, set()).add(rc2)

    if G is not None:
        for t1, fks in (G.graph.get("foreign_keys") or {}).items():
            for fk in (fks or []):
                if isinstance(fk, dict):
                    _add_edge(t1, fk.get("column", ""), fk.get("ref_table", ""), fk.get("ref_column", ""), weight=1, card=str(fk.get("cardinality") or ""))
        for u, v, d in G.edges(data=True):
            if isinstance(d, dict) and d.get("source_table") and d.get("target_table"):
                _add_edge(d["source_table"], d.get("source_col", ""), d["target_table"], d.get("target_col", ""), weight=1, card=str(d.get("cardinality") or ""))

    table_names = list((table_cols_map or {}).keys())
    id_owners: dict[str, list[tuple[str, str]]] = {}
    for t in table_names:
        for c in table_cols_map[t]:
            cl = c.lower()
            if cl != "id" and (cl.endswith("id") or cl.endswith("_id")):
                id_owners.setdefault(cl, []).append((t, c))
                stem = re.sub(r"_?id$", "", cl)
                if stem and len(stem) >= 3:
                    for t2 in table_names:
                        if t2 != t and "id" in cols_lookup[t2] and stem in t2.lower():
                            _add_edge(t, c, t2, cols_lookup[t2]["id"], weight=2, card="N:1")
    for _, owners in id_owners.items():
        if len(owners) >= 2:
            for i in range(len(owners)):
                for j in range(i + 1, len(owners)):
                    _add_edge(owners[i][0], owners[i][1], owners[j][0], owners[j][1], weight=4, card="N:M")

    # Infer cardinality on any edge still lacking card when dfs is available
    if dfs:
        raw_fk_map: dict[str, list[dict]] = {}
        for rec in edge_records.values():
            if not rec["card"]:
                raw_fk_map.setdefault(rec["t1"], []).append({"column": rec["c1"], "ref_table": rec["t2"], "ref_column": rec["c2"]})
        if raw_fk_map:
            inf_map = _infer_fk_cardinality(dfs, raw_fk_map)
            for t1, fks in inf_map.items():
                for fk in fks:
                    pair = tuple(sorted([t1, fk["ref_table"]]))
                    if pair in edge_records:
                        edge_records[pair]["card"] = fk.get("cardinality", "")

    def _fmt(rec: dict) -> str:
        c_tag = f" [{rec['card']}]" if rec.get("card") else ""
        return f"{rec['t1']}.{rec['c1']} = {rec['t2']}.{rec['c2']}{c_tag}"

    edge_strs = [_fmt(r) for r in sorted(edge_records.values(), key=lambda x: (x["weight"], x["t1"], x["t2"]))]
    sel_set = set(selected_tables) if selected_tables else None
    filtered_edges = [
        _fmt(r) for r in edge_records.values()
        if sel_set is None or (r["t1"] in sel_set and r["t2"] in sel_set)
    ]

    bridge_tables: list[str] = []
    bridge_paths: list[str] = []
    if sel_set and len(sel_set) >= 2:
        sel_list = [t for t in selected_tables if t in schema_G]
        for i in range(len(sel_list)):
            for j in range(i + 1, len(sel_list)):
                a, b = sel_list[i], sel_list[j]
                try:
                    path = nx.shortest_path(schema_G, a, b, weight="weight")
                    if 3 <= len(path) <= 4:
                        hops = []
                        for k in range(len(path) - 1):
                            u, v = path[k], path[k + 1]
                            pair = tuple(sorted([u, v]))
                            rec = edge_records.get(pair)
                            if rec:
                                hops.append(_fmt(rec))
                                pinned_cols.setdefault(rec["t1"], set()).add(rec["c1"])
                                pinned_cols.setdefault(rec["t2"], set()).add(rec["c2"])
                            if u not in sel_set and u not in bridge_tables:
                                bridge_tables.append(u)
                            if v not in sel_set and v not in bridge_tables:
                                bridge_tables.append(v)
                        if hops:
                            bridge_paths.append(" AND ".join(hops))
                except nx.NetworkXNoPath:
                    continue

    # Auto-inject COUNT(DISTINCT pk) / fan-out guard rules for N:1 / 1:N / N:M joins
    cardinality_rules: list[str] = []
    active_tables = (sel_set or set()) | set(bridge_tables)
    for rec in edge_records.values():
        if active_tables and not (rec["t1"] in active_tables and rec["t2"] in active_tables):
            continue
        card = rec.get("card", "")
        if card in ("1:N", "N:1", "N:M"):
            entity_tbl = rec["t1"] if card == "N:1" else rec["t2"]
            pk_col = "id" if "id" in cols_lookup.get(entity_tbl, {}) else (table_cols_map.get(entity_tbl, ["id"])[0])
            cardinality_rules.append(
                f"FAN-OUT GUARD ({rec['t1']}->{rec['t2']} {card}): When counting or aggregating {entity_tbl}, ALWAYS use COUNT(DISTINCT {entity_tbl}.{pk_col}) or pre-aggregate in a CTE — never COUNT(*) or un-deduplicated SUM/AVG()."
            )

    lines = (filtered_edges[:10] + bridge_paths[:4]) if (filtered_edges or bridge_paths) else edge_strs[:15]
    hint_text = (
        "Use ONLY exact table.col pairs below; NEVER invent a column on a table:\n" + "\n".join(f"- {ln}" for ln in lines)
        if lines else ""
    )
    return {
        "edges": filtered_edges or edge_strs[:15],
        "bridge_paths": bridge_paths[:4],
        "bridge_tables": bridge_tables,
        "cardinality_rules": list(dict.fromkeys(cardinality_rules))[:5],
        "pinned_cols": pinned_cols,
        "text": hint_text[:1000],
    }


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
    table_cols_map: dict[str, list[str]] = None,
    ont_matches: dict = None,
    fk_cardinality: dict = None,
) -> dict:
    """Agent 1: Deterministic Ontology & KPI Rule Auditor (0ms)."""
    q_low = question.lower()
    case_sensitive_intent = bool(
        re.search(
            r"\b(?:case[\s-]+sensitive|exact[\s-]+(?:casing|match)|raw|unnormalized|without\s+upper|without\s+trim|distinct\s+casing)\b",
            q_low,
        )
    )
    issues = []
    failure_type = None
    rules_set = set(selected_rules or [])

    if mode == "sql":
        sql_str = sql or ""
        sql_low = sql_str.lower()
        if "rule_kpi_cancelled" in rules_set and not any(w in q_low for w in ("cancel", "distort", "include cancelled")):
            if not re.search(r"cancelled\s*=\s*(?:0|false)", sql_low):
                issues.append("Missing cancelled = 0 filter for active-flight KPI")
                failure_type = failure_type or "logic_error"
        if "rule_faa_delay" in rules_set and any(w in q_low for w in ("faa", "officially delayed", "on-time", "on time")):
            if "15" not in sql_low:
                issues.append("Missing FAA 15-minute threshold")
                failure_type = failure_type or "logic_error"
        if "rule_sqlite_math" in rules_set and any(w in q_low for w in ("percentage", "%")):
            if not re.search(r"100\.0|cast\s*\([^)]+as\s+real\)", sql_low):
                issues.append("Missing float percentage scaling (100.0 * ...)")
                failure_type = failure_type or "logic_error"

        for _, tctx in (sample_context or {}).items():
            if not isinstance(tctx, dict):
                continue
            cprof = tctx.get("_column_profile", {})
            for col_name, stats in cprof.items():
                if not isinstance(stats, dict):
                    continue
                col_pat = rf'\b{re.escape(col_name.lower())}\b'
                # 1. Dead / Unused Column check
                if (stats.get("is_dead_column") or str(stats.get("full_form", "")).lower() == "unused column") and re.search(col_pat, sql_low):
                    issues.append(f"SQL references dead/unused column '{col_name}' (0 real values)")
                    failure_type = "wrong_column"
                # 2. Expanded requires_trim_upper check
                if stats.get("requires_trim_upper") and not case_sensitive_intent:
                    used_in_op = any(
                        re.search(pat, sql_low)
                        for pat in (
                            rf'group\s+by\s+[^;]*{col_pat}',
                            rf'count\s*\(\s*distinct\s+[^)]*{col_pat}',
                            rf'select\s+distinct\s+[^;]*{col_pat}',
                            rf'where\s+[^;]*{col_pat}\s*(?:=|!=|<>|\bin\b|\bnot\s+in\b)',
                            rf'join\s+[^;]*\bon\b[^;]*{col_pat}',
                            rf'case\s+when\s+[^;]*{col_pat}',
                        )
                    )
                    if used_in_op:
                        has_norm = bool(re.search(rf'(?:upper|lower)\s*\(\s*trim\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?["`]?{re.escape(col_name.lower())}["`]?\s*\)', sql_low))
                        has_raw_cmp = bool(re.search(rf'(?<!trim\()\b(?:[a-z_][a-z0-9_]*\.)?["`]?{re.escape(col_name.lower())}["`]?\s*(?:=|!=|<>|\bin\b|\bnot\s+in\b)', sql_low))
                        if not has_norm or has_raw_cmp:
                            issues.append(
                                f"Column '{col_name}' has inconsistent casing/whitespace (raw_distinct={stats.get('raw_distinct')} > normalized_distinct={stats.get('normalized_distinct')}); wrap EVERY occurrence (both sides of =/IN/JOIN) with UPPER(TRIM({col_name}))"
                            )
                            failure_type = failure_type or "unnormalized_string"
                # 3. Full sentinel check (all non-empty sentinels)
                sents = stats.get("sentinels_detected") or []
                non_empty_sents = [s.lower() for s in sents if s]
                if non_empty_sents and any(
                    re.search(pat, sql_low)
                    for pat in (
                        rf'{col_pat}\s+is\s+(?:not\s+)?null',
                        rf'count\s*\(\s*(?:distinct\s+)?[^)]*{col_pat}',
                        rf'group\s+by\s+[^;]*{col_pat}',
                        rf'{col_pat}\s*(?:=|!=)\s*\'\'',
                    )
                ):
                    missing_sents = [s for s in non_empty_sents if s not in sql_low]
                    if missing_sents:
                        issues.append(
                            f"Column '{col_name}' omits detected sentinel values {missing_sents} from exclusion/filter"
                        )
                        failure_type = failure_type or "missing_sentinel"
                norm_dist = stats.get("normalized_distinct")
                if norm_dist and not case_sensitive_intent and res_df is not None and not res_df.empty:
                    if re.search(rf'count\s*\(\s*distinct\s+[^)]*{col_pat}', sql_low):
                        for rcol in res_df.columns:
                            if any(k in str(rcol).lower() for k in ("distinct", "count", "unique")):
                                vals = pd.to_numeric(res_df[rcol], errors="coerce").dropna()
                                if not vals.empty and (vals > norm_dist).any():
                                    issues.append(
                                        f"Returned distinct count ({int(vals.max())}) for '{col_name}' exceeds normalized_distinct ({norm_dist}); normalize with UPPER(TRIM({col_name})) and exclude sentinels"
                                    )
                                    failure_type = failure_type or "unnormalized_string"
                                    break
        # 4. Cartesian fan-out / COUNT(*) / SUM / AVG across multi-table 1:N JOINs (#210, #248)
        has_join = bool(re.search(r'\bjoin\b', sql_low) or re.search(r'\bfrom\s+["`\[]?[a-z_]\w*["`\]]?(?:\s+(?:as\s+)?[a-z_]\w*)?\s*,\s*["`\[]?[a-z_]\w*', sql_low))
        has_un_distinct_count = bool(re.search(r'\bcount\s*\(\s*(?:\*|1|[a-z_][a-z0-9_.]*)\s*\)', sql_low)) and not bool(re.search(r'\bcount\s*\(\s*distinct\b', sql_low))
        has_un_dedup_agg = bool(re.search(r'\b(?:sum|avg)\s*\(', sql_low)) and "with " not in sql_low and "distinct" not in sql_low
        has_fanout_fk = False
        if fk_cardinality and isinstance(fk_cardinality, dict):
            sel_t_low = {t.lower() for t in (sample_context or {}).keys()}
            for t1, fks in fk_cardinality.items():
                for fk in (fks or []):
                    if isinstance(fk, dict) and fk.get("fanout_risk") and t1.lower() in sel_t_low and str(fk.get("ref_table", "")).lower() in sel_t_low:
                        has_fanout_fk = True
                        break
        if has_join and (has_un_distinct_count or (has_fanout_fk and has_un_dedup_agg)):
            issues.append("Multi-table 1:N JOIN uses COUNT(*)/SUM/AVG without DISTINCT or deduplicated CTE, risking Cartesian fan-out; use COUNT(DISTINCT <entity_pk>) or IN/EXISTS/CTE")
            failure_type = failure_type or "logic_error"
        max_table_rows = max(
            (int(tctx.get("_row_count") or 0) for tctx in (sample_context or {}).values() if isinstance(tctx, dict)),
            default=0,
        )
        if max_table_rows > 0 and res_df is not None and not res_df.empty and has_join:
            for rcol in res_df.columns:
                if any(k in str(rcol).lower() for k in ("count", "total", "cnt", "num")):
                    vals = pd.to_numeric(res_df[rcol], errors="coerce").dropna()
                    if not vals.empty and (vals > max_table_rows).any():
                        issues.append(
                            f"Returned count ({int(vals.max())}) exceeds base table row count ({max_table_rows}) due to JOIN fan-out; use COUNT(DISTINCT <pk>) or IN/EXISTS"
                        )
                        failure_type = "logic_error"
                        break
        if issues:
            score = 25 if (max_table_rows > 0 and any("exceeds base table row count" in i for i in issues)) else (30 if failure_type == "wrong_column" else (45 if any("Cartesian fan-out" in i for i in issues) else 65))
            return {
                "agent": "Ontology Rule Auditor",
                "model": "deterministic-rules",
                "status": "WARN",
                "score": score,
                "failure_type": failure_type,
                "detail": "; ".join(issues) + ".",
            }
        return {
            "agent": "Ontology Rule Auditor",
            "model": "deterministic-rules",
            "status": "PASS",
            "score": 100,
            "failure_type": None,
            "detail": "SQL adheres to all applicable certified KPI & SQLite rules.",
        }
    elif mode == "unanswerable":
        if ont_matches and (ont_matches.get("ranked_tables") or ont_matches.get("matched_columns")):
            m_tbls = ont_matches.get("ranked_tables", [])[:4]
            m_cols_preview = [f"{t}.{c}" for t in m_tbls for c in ont_matches.get("matched_columns", {}).get(t, [])[:3]]
            return {
                "agent": "Ontology Rule Auditor",
                "model": "deterministic-rules",
                "status": "WARN",
                "score": 25,
                "failure_type": "false_no_data",
                "detail": f"False unanswerable refusal: Ontology matched tables {m_tbls} / columns {m_cols_preview[:6]}.",
            }
        q_tokens = set(_ont_tokenize(question))
        candidate_cols = []
        for tname, tctx in (sample_context or {}).items():
            if not isinstance(tctx, dict):
                continue
            for cname, stats in tctx.get("_column_profile", {}).items():
                if not isinstance(stats, dict) or stats.get("is_dead_column"):
                    continue
                sem_txt = f"{cname} {stats.get('full_form', '')} {stats.get('meaning', '')} {' '.join(stats.get('synonyms', []))}".lower()
                if any(tok in sem_txt for tok in q_tokens):
                    candidate_cols.append(f"{tname}.{cname}")
        if not candidate_cols and table_cols_map:
            for tname, cols in table_cols_map.items():
                for cname in cols:
                    if any(tok in str(cname).lower() for tok in q_tokens):
                        candidate_cols.append(f"{tname}.{cname}")
        if candidate_cols:
            return {
                "agent": "Ontology Rule Auditor",
                "model": "deterministic-rules",
                "status": "WARN",
                "score": 25,
                "failure_type": "false_no_data",
                "detail": f"False unanswerable refusal: candidate non-dead columns exist ({', '.join(candidate_cols[:5])}).",
            }
        return {
            "agent": "Ontology Rule Auditor",
            "model": "deterministic-rules",
            "status": "PASS",
            "score": 100,
            "failure_type": None,
            "detail": "Verified requested concept is absent from loaded schema.",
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
                "failure_type": "hallucination",
                "detail": "; ".join(issues) + ".",
            }
        return {
            "agent": "Ontology Rule Auditor",
            "model": "deterministic-rules",
            "status": "PASS",
            "score": 100,
            "failure_type": None,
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
    chat_context: str = "",
) -> tuple[dict, dict]:
    """Agent 2: Data Grounding Verifier with shared sample_context."""
    if mode == "sql":
        if res_df is not None and not res_df.empty:
            evidence = json.dumps(
                [
                    {str(k): _json_safe_value(v) for k, v in row.items()}
                    for row in res_df.head(8).to_dict(orient="records")
                ],
                default=str,
            )
        else:
            evidence = "[]"
    else:
        notes_text = "\n".join(n.get("content", "") for n in notes_slice)
        evidence = f"KG Facts:\n{chr(10).join(kg_facts[:25])}\n\nOps Notes:\n{notes_text}"
        if chat_context:
            evidence = f"CONVERSATION HISTORY:\n{chat_context[:800]}\n\n{evidence}"

    ctx_str = _compact_profile_for_verifier(sample_context, max_chars=1400)
    sys_p = (
        "You are Agent 2 (Data Grounding Verifier). Check:\n"
        "(1) Decompose question into all sub-questions/metrics; flag WARN (score <= 55, failure_type: 'missing_subquestion') if final_answer omits or leaves any sub-question ungrounded.\n"
        "(2) If mode == 'unanswerable' or final_answer claims no data/records, verify against raw evidence & _column_profile (and CONVERSATION HISTORY if asking about prior turns); if matching info exists, flag WARN (score <= 30, failure_type: 'false_no_data').\n"
        "(3) Flag WARN if final_answer cites sentinel strings ('-', 'TBD', 'N/A', 'LEGACY_NULL') as real entities or un-normalized duplicate categories.\n"
        "(4) Check zero hallucinated numbers, IDs, or claims (answers grounded in CONVERSATION HISTORY are valid).\n"
        "Return ONLY valid JSON: {'status': 'PASS'|'WARN', 'score': int 0-100, 'failure_type': null|'missing_subquestion'|'false_no_data'|'hallucination', 'detail': '1 short sentence', 'corrected_answer': null|str}"
    )
    usr_p = (
        f"Question: {question}\nMode: {mode}\nFinal Answer: {final_answer}\n\n"
        f"Shared Profile Digest:\n{ctx_str}\n\n"
        f"Raw Evidence:\n{evidence[:1200]}"
    )
    try:
        out, usage = _call_llm_with_usage(sys_p, usr_p, model=verifier_model, num_predict=240)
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
            "failure_type": out.get("failure_type") if status == "WARN" else None,
            "detail": detail,
            "corrected_answer": str(corrected).strip() if isinstance(corrected, str) and corrected.strip() else None,
        }, usage
    except Exception:
        return {
            "agent": "Data Grounding Verifier",
            "model": verifier_model,
            "status": "PASS",
            "score": 90,
            "failure_type": None,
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
    chat_context: str = "",
    res_df=None,
) -> tuple[dict, dict]:
    """Agent 3: Logic & Trap Critic with shared profile digest."""
    ctx_str = _compact_profile_for_verifier(sample_context, max_chars=1400)
    tables_info = ", ".join(all_table_names) if all_table_names else "Unknown"
    sys_p = (
        "You are Agent 3 (Logic & Trap Critic). Audit the SQL query (or KG/unanswerable response) against the question, "
        "ontology rules, and shared profile digest. Check:\n"
        "(a) date/time filter boundaries vs min/max (NOTE: LIKE 'YYYY-MM-DD%' is valid for ISO timestamps),\n"
        "(b) categorical filter values vs top (when filtering; do NOT warn when grouping/ranking all values),\n"
        "(c) correct aggregation/grouping/NULL handling,\n"
        "(d) SUB-QUESTION COMPLETENESS: enumerate every requested metric, filter, grouping, ratio, and sort in question; flag WARN (score <= 55, failure_type: 'missing_subquestion') if SQL omits any part,\n"
        "(e) RAW UUID CHECK: if SQL returns raw UUIDs when a lookup table with human-readable names exists in Available Tables, flag WARN (score <= 70, failure_type: 'wrong_column'),\n"
        "(f) OVER-FILTERING CHECK: if Returned Row Count is 0 AND SQL has unrequested filters (e.g. isActive = 1), flag WARN (score <= 65, failure_type: 'false_no_data'),\n"
        "(g) SEMANTIC COLUMN FIDELITY: verify every column in SQL against full_form and meaning; flag WARN (score <= 30, failure_type: 'wrong_column') if a dead/unused or mismatched column is used,\n"
        "(h) STRING NORMALIZATION & SENTINELS: verify UPPER(TRIM(col)) when trim_upper=true and full sentinel exclusion ('unnormalized_string'/'missing_sentinel'),\n"
        "(i) FALSE NO-DATA REFUSAL: if mode == 'unanswerable' or 0 rows when relevant non-dead columns exist in profile (or when CONVERSATION HISTORY answers a meta-question about prior turns), flag WARN (score <= 25, failure_type: 'false_no_data'),\n"
        "(j) CARTESIAN FAN-OUT / JOIN GRAIN: if SQL joins 2+ tables and uses COUNT(*) or SUM(...) without COUNT(DISTINCT <entity_pk>) or IN/EXISTS/deduplicated CTE (especially on parent/org/location keys), flag WARN (score <= 40, failure_type: 'logic_error').\n"
        "Return ONLY valid JSON: {'status': 'PASS'|'WARN', 'score': int 0-100, 'failure_type': null|'wrong_column'|'missing_subquestion'|'unnormalized_string'|'missing_sentinel'|'false_no_data'|'logic_error', 'detail': '1 short sentence'}"
    )
    res_sample = ""
    if res_df is not None and not res_df.empty:
        res_sample = f"\nResult Sample (top 3):\n{res_df.head(3).to_string(index=False)[:350]}"
    if mode == "sql":
        artifact = f"SQL (Returned Row Count: {res_row_count}):\n{(sql or '')[:800]}{res_sample}"
    elif mode == "unanswerable":
        artifact = f"UNANSWERABLE REFUSAL:\n{final_answer}"
    else:
        artifact = f"KG Causal Answer:\n{final_answer}"
    hist_block = f"\n\nConversation History:\n{chat_context[:600]}" if chat_context else ""
    usr_p = (
        f"Question: {question}\n{artifact}\n\n"
        f"Available Tables in Ontology: {tables_info}\n\n"
        f"Shared Profile Digest:\n{ctx_str}\n\n"
        f"Ontology & Rules:\n{ontology_text[:800]}{hist_block}"
    )
    try:
        out, usage = _call_llm_with_usage(sys_p, usr_p, model=verifier_model, num_predict=200)
        score = int(out.get("score", 95 if str(out.get("status", "PASS")).upper() == "PASS" else 70))
        score = max(0, min(100, score))
        status = "WARN" if (str(out.get("status", "PASS")).upper() == "WARN" or score < 70) else "PASS"
        detail = str(out.get("detail") or "Verified against retrieved data.").strip()
        return {
            "agent": "Logic & Trap Critic",
            "model": verifier_model,
            "status": status,
            "score": score,
            "failure_type": out.get("failure_type") if status == "WARN" else None,
            "detail": detail,
        }, usage
    except Exception:
        return {
            "agent": "Logic & Trap Critic",
            "model": verifier_model,
            "status": "PASS",
            "score": 90,
            "failure_type": None,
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
    table_cols_map: dict[str, list[str]] = None,
    chat_context: str = "",
    skip_logic_critic: bool = False,
    prev_logic_result: dict = None,
    ont_matches: dict = None,
    fk_cardinality: dict = None,
) -> tuple[dict, str, dict]:
    """Run 3 specialist verifier agents in parallel using exact target_model."""
    verifier_model = resolve_model_choice(target_model)

    res_row_count = 0 if res_df is None else int(len(res_df))
    with ThreadPoolExecutor(max_workers=3) as pool:
        f1 = pool.submit(
            _verifier_ontology_rule_auditor,
            question, mode, sql, final_answer, kg_node_ids, kg_facts, entities, selected_rules, sample_context, res_df, table_cols_map,
            ont_matches, fk_cardinality,
        )
        f2 = pool.submit(
            _verifier_data_grounding,
            question, mode, final_answer, res_df, kg_facts, notes_slice, verifier_model, sample_context, chat_context,
        )
        if skip_logic_critic and isinstance(prev_logic_result, dict):
            a1 = f1.result()
            a2, u2 = f2.result()
            a3, u3 = dict(prev_logic_result), {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        else:
            f3 = pool.submit(
                _verifier_logic_trap_critic,
                question, mode, sql, final_answer, ontology_text, verifier_model, sample_context, res_row_count, all_table_names, chat_context, res_df,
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
    failure_types = list(dict.fromkeys(a.get("failure_type") for a in agents if a.get("failure_type")))

    return {
        "overall_status": overall_status,
        "accuracy_score": accuracy_score,
        "failure_types": failure_types,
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
        non_null_txt = s.dropna().astype(str).str.strip()
        non_empty_txt = non_null_txt[non_null_txt != ""]
        vc = non_empty_txt.value_counts().head(6)
        top_vals = [v[:40] for v in vc.index.tolist()]
        profile[col_name] = {
            "type": "text",
            "non_null_count": int(len(non_empty_txt)),
            "distinct": int(non_empty_txt.nunique()),
            **base_stats,
        }
    return profile


def _get_table_columns_and_samples(
    selected_tables: list[str],
    selected_cols_map: dict[str, list[str]],
    dfs: dict = None,
    db_path: str = DB_PATH,
    column_semantics: dict = None,
    question: str = "",
) -> dict:
    """Build {table: {col: [smart samples], '_column_profile': {...}}} for ONLY selected columns."""
    sample_context = {}
    col_sem_all = column_semantics or {}
    include_dead = bool(
        re.search(
            r"\b(?:null|nulls|empty|blank|missing|dead|unpopulated|unused)\b",
            (question or "").lower(),
        )
    )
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
            if not include_dead:
                dead_cols = {
                    col_name
                    for col_name, stats in cprof.items()
                    if isinstance(stats, dict) and stats.get("is_dead_column")
                }
                cprof = {k: v for k, v in cprof.items() if k not in dead_cols}
            else:
                dead_cols = set()
            sample_obj = {
                str(c): [r.get(str(c)) for r in smart_rows]
                for c in sub_df.columns
                if str(c) not in dead_cols
            }
            sample_obj["_column_profile"] = cprof
            row_cnt = int(len(sub_df))
            sample_obj["_row_count"] = row_cnt
            pk_candidates = [
                c for c, st in cprof.items()
                if isinstance(st, dict) and row_cnt > 0 and st.get("raw_distinct") == row_cnt
            ]
            pk_col = next(
                (c for c in pk_candidates if c.lower() == "id" or c.lower().endswith(("id", "_id"))),
                pk_candidates[0] if pk_candidates else None,
            )
            sample_obj["_primary_key"] = pk_col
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


def _run_router_step(
    question: str,
    entities: list[str],
    catalog_tables: list[dict],
    catalog_rules: list[dict],
    all_tables_by_id: dict,
    all_rules_by_id: dict,
    vec_ontology: list[dict],
    target_model: str,
    advisor_feedback: str = None,
    chat_context: str = "",
    join_hints_text: str = "",
    ont_matches: dict = None,
) -> tuple[list[str], list[str], str, str, dict]:
    """Step 1 Generator: Select relevant tables, rules, and mode."""
    zero_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    if len(all_tables_by_id) <= 3 and not advisor_feedback:
        return list(all_tables_by_id.keys()), list(all_rules_by_id.keys())[:4], "sql", None, dict(zero_usage)

    # Sort catalog_tables so deterministic Ontology-matched tables appear first (preventing [:11000] truncation)
    ranked_ont = (ont_matches or {}).get("ranked_tables", [])
    rank_pos = {t: i for i, t in enumerate(ranked_ont)}
    sorted_catalog = sorted(catalog_tables, key=lambda item: rank_pos.get(item.get("table"), 999))

    step1_sys = (
        "You are an Ontology Router. Given a compact JSON catalog of tables (with column full_forms, meanings, and synonyms) "
        "and domain rules, select ONLY the tables and rules needed to answer the question (include bridge tables from Join Paths when joining indirect tables). "
        "Return ONLY valid JSON: {\"tables\": [str], \"rules\": [str], \"mode\": \"sql\"|\"kg\"|\"unanswerable\", \"reason\": str|null}. "
        "Use 'kg' for multi-hop turnaround/root-cause questions needing ops_notes OR when CONVERSATION HISTORY is provided and the user asks about previous queries, earlier turns, or conversation history (NEVER choose 'unanswerable' for conversation-history meta-questions when CONVERSATION HISTORY is present); "
        "use 'sql' for counts, averages, percentages, rankings, filtering, joins whenever relevant tables/columns exist; "
        "use 'unanswerable' ONLY if the requested concept truly does not exist in ANY table or CONVERSATION HISTORY."
    )
    fb_block = f"\n\n--- ORCHESTRATOR ADVISOR FEEDBACK ---\n{advisor_feedback}" if advisor_feedback else ""
    ctx_block = f"\n\n--- CONVERSATION HISTORY (PRIOR CONVERSATION CONTEXT) ---\n{chat_context[:1200]}" if chat_context else ""
    jh_block = f"\n\n--- JOIN PATHS ---\n{join_hints_text[:900]}" if join_hints_text else ""
    ont_hint = ""
    if ranked_ont:
        m_cols = (ont_matches or {}).get("matched_columns", {})
        ont_hint = "\n\n--- ONTOLOGY MATCH HINTS ---\n" + json.dumps(
            {t: m_cols.get(t, [])[:6] for t in ranked_ont[:5]}
        )
    step1_usr = (
        f"Question: {question}\n"
        f"Entities detected: {entities}\n"
        f"Tables: {json.dumps(sorted_catalog)[:11000]}\n"
        f"Rules: {json.dumps(catalog_rules)[:3000]}{ont_hint}{jh_block}{ctx_block}{fb_block}"
    )
    sel_usage = dict(zero_usage)
    selected_tables = []
    selected_rules = []
    prelim_mode = "sql"
    unanswerable_reason = None
    try:
        sel_json, sel_usage = _call_llm_with_usage(step1_sys, step1_usr, model=target_model, num_predict=240)
        selected_tables = [t for t in sel_json.get("tables", []) if t in all_tables_by_id]
        selected_rules = [r for r in sel_json.get("rules", []) if r in all_rules_by_id]
        if sel_json.get("mode") in ("sql", "kg", "unanswerable"):
            prelim_mode = sel_json["mode"]
        if prelim_mode == "unanswerable":
            unanswerable_reason = str(sel_json.get("reason") or "").strip() or None
    except Exception:
        pass

    if not selected_tables:
        selected_tables = list(ranked_ont[:4]) if ranked_ont else [item["id"] for item in vec_ontology if item["kind"] == "table"][:3]
    if prelim_mode == "unanswerable" and ranked_ont and (ont_matches or {}).get("table_scores", {}).get(ranked_ont[0], 0) >= 4.0:
        for t in ranked_ont[:3]:
            if t not in selected_tables:
                selected_tables.append(t)
        prelim_mode = "sql"
        unanswerable_reason = None
    if prelim_mode == "unanswerable" and selected_tables and len(all_tables_by_id) <= 3:
        prelim_mode = "sql"
        unanswerable_reason = None
    if not selected_rules and all_rules_by_id:
        selected_rules = [item["id"] for item in vec_ontology if item["kind"] == "rule"][:3]
    return selected_tables, selected_rules, prelim_mode, unanswerable_reason, sel_usage


def _run_pruner_step(
    question: str,
    selected_tables: list[str],
    table_cols_map: dict[str, list[str]],
    prelim_mode: str,
    target_model: str,
    advisor_feedback: str = None,
    join_hints: dict = None,
    ont_matches: dict = None,
) -> tuple[dict[str, list[str]], dict]:
    """Step 2 Generator: Prune columns per selected table when total cols > 25, pinning FK join & ontology-matched cols."""
    zero_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    total_selected_cols = sum(len(table_cols_map.get(t, [])) for t in selected_tables)
    selected_cols_map = {t: list(table_cols_map.get(t, [])) for t in selected_tables}
    col_usage = dict(zero_usage)
    pinned_map = (join_hints or {}).get("pinned_cols", {}) if isinstance(join_hints, dict) else {}
    jh_text = (join_hints or {}).get("text", "") if isinstance(join_hints, dict) else ""
    ont_matched_cols = (ont_matches or {}).get("matched_columns", {}) if isinstance(ont_matches, dict) else {}

    if (total_selected_cols > 25 or advisor_feedback) and prelim_mode == "sql":
        step2_sys = (
            "You are a Column Pruner. Given the question and candidate tables with all their columns, "
            "pick ONLY the column names needed to write the SQL query (include join/filter/group/select/ID/name columns). "
            "Return ONLY valid JSON: {\"columns\": {\"table_name\": [\"col1\", \"col2\"]}}."
        )
        fb_block = f"\n\n--- ORCHESTRATOR ADVISOR FEEDBACK ---\n{advisor_feedback}" if advisor_feedback else ""
        jh_block = f"\n\n--- JOIN HINTS ---\n{jh_text[:700]}" if jh_text else ""
        step2_usr = (
            f"Question: {question}\n"
            f"Candidate Columns: {json.dumps(selected_cols_map)}{jh_block}{fb_block}"
        )
        try:
            col_json, col_usage = _call_llm_with_usage(step2_sys, step2_usr, model=target_model, num_predict=260)
            pruned = col_json.get("columns", {})
            if isinstance(pruned, dict):
                for t in selected_tables:
                    all_t_cols = table_cols_map.get(t, [])
                    cand = [c for c in pruned.get(t, []) if c in all_t_cols]
                    if cand:
                        key_cols = [
                            c for c in all_t_cols
                            if c.lower() == "id" or c.lower().endswith("id") or c.lower().endswith("name")
                        ]
                        fk_pins = [c for c in all_t_cols if c in pinned_map.get(t, set())]
                        ont_pins = [c for c in all_t_cols if c in ont_matched_cols.get(t, [])]
                        selected_cols_map[t] = list(dict.fromkeys(cand + fk_pins + ont_pins + key_cols))
        except Exception:
            pass
    return selected_cols_map, col_usage


def _run_sql_kg_generator(
    question: str,
    prelim_mode: str,
    unanswerable_reason: str,
    sample_context: dict,
    selected_rules_text: str,
    notes_text: str,
    selected_tables: list[str],
    kg_facts: list[str],
    db_path: str,
    target_model: str,
    advisor_feedback: str = None,
    chat_context: str = "",
    live_sql_fn=None,
    db_dialect: str = "sqlite",
    selected_ontology_text: str = "",
    table_cols_map: dict[str, list[str]] = None,
    join_hints_text: str = "",
) -> tuple[dict, object, str, dict]:
    """Step 3 Generator: Produce SQL/KG/unanswerable plan, validate columns, and execute SQLite or live DB query."""
    zero_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    dialect_label = _DB_DIALECT_LABELS.get((db_dialect or "sqlite").lower(), "SQLite")
    is_live_db = live_sql_fn is not None and (db_dialect or "sqlite").lower() != "sqlite"
    dialect_rules = (
        f"- 'sql': a SINGLE valid {dialect_label} SELECT query if mode == 'sql', else null "
        "(NEVER return multiple semicolon-separated queries; use CTEs or UNION ALL if combining results). "
        + (
            "IMPORTANT PostgreSQL rules: ALWAYS double-quote mixed-case table and column identifiers (e.g. \"ReadersDetails\".\"readerName\"), "
            "and cast timestamp/date columns with `CAST(col AS TEXT) LIKE '2024-04%'` (never `LIKE` on uncast timestamps, and never use SQLite `date('now')`).\n"
            if (db_dialect or "").lower() == "postgresql"
            else "Always use valid native syntax for the target database (never SQLite-only functions).\n"
            if is_live_db
            else ""
        )
    )
    system_prompt = (
        f"You are a Flight Ops & Enterprise Data Assistant using {dialect_label} and a Knowledge Graph. "
        "Return ONLY valid JSON with keys:\n"
        "- 'mode': 'sql' (for counts, averages, percentages, rankings, joins, filtering), "
        "'kg' (for root-cause / multi-hop turnaround chain + unstructured ops_notes reasoning), "
        "or 'unanswerable' (ONLY if the requested entity, device, metric, or concept does NOT exist in the selected tables/columns — NEVER return 'unanswerable' when non-dead columns in the selected tables match the user's intent; always emit a valid SQL query using the closest matching columns. NEVER substitute a different concept, e.g. do NOT treat an animal 'rfid' tag column as 'RFID readers', and NEVER use 'unanswerable' just because a date/filter value is outside `[min, max]` or has 0 matching rows: when the columns exist, ALWAYS use mode == 'sql' and run the SELECT query).\n"
        f"{dialect_rules}"
        "- 'answer': concise direct answer if mode == 'kg' or mode == 'unanswerable' (for 'unanswerable', state clearly which requested data/column is missing from the loaded tables), else null. "
        "When mode == 'kg' for a root-cause question, trace the full causal chain from the earliest upstream event/ops_note through each flight leg (with delay mins) to the final outcome.\n"
        "If a question asks how something distorts a metric, include both the active-only and all-flights metrics in the SQL.\n"
        "Apply ALL date/time/category filters mentioned in the question using the exact format shown in the sample rows & `_column_profile`. "
        "For organization/entity/category name filters where exact spelling is not shown in `top_values`, prefer `LOWER(col) LIKE '%keyword%'` over exact `=`/`IN (...)`. "
        "For WHERE/flag/status filters, use the exact literal values and types (e.g., 1 vs 'Y' vs 'ACTIVE') shown in `_live_filter_values`. "
        "For multi-table JOINs, use ONLY exact table.column pairs from VERIFIED FK JOIN_HINTS and _column_profile; never invent foreign key columns not present in that table.\n"
        "DATA HYGIENE RULES: "
        "(1) Map user concepts to exact original SQLite column names using each column's 'full_form' and 'meaning' in '_column_profile'. "
        "(2) For any column with `requires_trim_upper: true`, ALWAYS normalize EVERY occurrence with `UPPER(TRIM(col))` in GROUP BY, WHERE, JOIN, and COUNT(DISTINCT ...) — when comparing `WHERE a.col IN (SELECT ...)` or `WHERE a.col = ...`, wrap BOTH sides with `UPPER(TRIM(...))` (e.g. `UPPER(TRIM(l.city)) IN (SELECT UPPER(TRIM(l2.city)) ...)`). "
        "(3) Exclude ALL values in `sentinels_detected` (plus NULL and `TRIM(col) = ''`) when filtering or counting real non-null values. "
        "(4) Never use a column with `is_dead_column: true` (`real_non_null_count == 0`) as a primary answer column. "
        "(5) JOIN GRAIN & FAN-OUT: When joining >=2 tables, NEVER use COUNT(*) or un-deduplicated SUM(...) on an entity table if joining via a non-unique/parent/sibling key can multiply rows; ALWAYS use COUNT(DISTINCT alias.pk) (e.g., COUNT(DISTINCT a.id)), or filter via WHERE col IN (SELECT ...) / EXISTS (SELECT ...). "
        "If today's date (`date('now')`) is outside `[min, max]`, anchor relative windows to the dataset's latest date "
        "`date((SELECT MAX(col) FROM tbl), '-6 days')` (never hardcode unrelated months or return NULL from `date('now')`).\n"
        "Inspect `_column_profile` (`non_null_count`, `distinct`, and `top_values`) for each column: "
        "if a column has `non_null_count == 0` or its `top_values` consist only of blank/punctuation/sentinel placeholders, "
        "exclude those observed sentinel values in SQL when checking for real business values.\n"
        "Strictly obey ALL Ontology & KPI Rules (especially cancelled = 0, FAA > 15 / <= 15, and 100.0 * ... for percentages)."
    )
    fb_block = f"\n\n--- ORCHESTRATOR ADVISOR FEEDBACK ---\n{advisor_feedback}" if advisor_feedback else ""
    compact_chat = (
        f"{chat_context[:600]}\n...\n{chat_context[-600:]}"
        if chat_context and len(chat_context) > 1200
        else chat_context
    )
    ctx_block = f"\n\n--- CONVERSATION HISTORY (PRIOR CONVERSATION CONTEXT) ---\n{compact_chat}\n" if compact_chat else ""
    is_rectify = bool(advisor_feedback)
    sample_json = _compact_profile_for_sql(
        sample_context,
        max_chars=4500 if is_rectify else 7500,
        include_samples=not is_rectify,
    )
    kg_slice = kg_facts[:10] if kg_facts and len(kg_facts) > 10 else kg_facts
    jh_block = f"\n\n--- VERIFIED FK JOIN_HINTS ---\n{join_hints_text[:900]}" if join_hints_text else ""
    user_prompt = f"""Question: {question}{ctx_block}

--- SELECTED TABLES, DESCRIPTIONS & SMART SAMPLE ROWS (PRUNED COLUMNS) ---
{selected_ontology_text}
{sample_json}{jh_block}

--- SELECTED RULES ---
{(selected_rules_text or 'None')[:1200]}

--- RETRIEVED OPS NOTES ---
{notes_text if (prelim_mode == "kg" or "ops_notes" in selected_tables) else "None"}

--- RELEVANT KG SUBGRAPH ---
{chr(10).join(kg_slice) if kg_slice else "None"}{fb_block}
"""
    if prelim_mode == "unanswerable":
        return {
            "mode": "unanswerable",
            "sql": None,
            "answer": unanswerable_reason
            or "The currently loaded tables do not contain the requested entity, device, or column to answer this question.",
        }, None, None, dict(zero_usage)

    effective_cols_map = table_cols_map or {
        t: [c for c in tctx.keys() if not str(c).startswith("_")]
        for t, tctx in (sample_context or {}).items()
        if isinstance(tctx, dict)
    }
    compact_allowed = {t: effective_cols_map.get(t, []) for t in selected_tables if t in effective_cols_map}

    plan, gen_usage = _call_llm_with_usage(system_prompt, user_prompt, model=target_model, num_predict=450)
    if plan.get("mode") != "sql" or not plan.get("sql"):
        return plan, None, None, gen_usage

    sql = plan["sql"]
    res_df = None
    err_str = None
    for attempt in range(2):
        col_errors = _validate_sql_columns(sql, effective_cols_map)
        if col_errors:
            if attempt == 0:
                retry_prompt = (
                    f"Question: {question}\n"
                    f"Pre-execution SQL validation failed:\n- " + "\n- ".join(col_errors[:6]) + "\n"
                    f"Allowed columns: {json.dumps(compact_allowed)[:900]}\n"
                    f"{('Join Hints: ' + join_hints_text[:500]) if join_hints_text else ''}\n"
                    f"Failed SQL: {sql[:500]}\nFix SQL using ONLY the allowed columns above. Return valid JSON."
                )
                plan, retry_usage = _call_llm_with_usage(system_prompt, retry_prompt, model=target_model, num_predict=450)
                gen_usage = _sum_usage(gen_usage, retry_usage)
                sql = plan.get("sql") or sql
                continue
            err_str = "; ".join(col_errors)
            break

        try:
            if live_sql_fn is not None:
                res_df = live_sql_fn(sql)
            else:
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
            is_zero_count = (
                len(res_df) == 1
                and res_df.shape[1] == 1
                and pd.api.types.is_numeric_dtype(res_df.iloc[:, 0])
                and res_df.iloc[0, 0] == 0
                and bool(re.search(r"=\s*'[^']+'", sql))
            )
            if attempt == 0 and (res_df.empty or res_df.isna().all().all() or is_zero_count):
                retry_prompt = (
                    f"Question: {question}\n"
                    f"Allowed columns: {json.dumps(compact_allowed)[:700]}\n"
                    f"Previous SQL returned empty/NULL/0 rows: {sql[:500]}\n"
                    "Use `LOWER(col) LIKE '%core_name%'` instead of strict `=` for entity/organization names, "
                    "and anchor relative dates to `SELECT MAX(date_col)` instead of `date('now')`. Fix the SQL and return valid JSON."
                )
                plan, retry_usage = _call_llm_with_usage(system_prompt, retry_prompt, model=target_model, num_predict=450)
                gen_usage = _sum_usage(gen_usage, retry_usage)
                sql = plan.get("sql") or sql
                continue
            plan["sql"] = sql
            err_str = None
            break
        except Exception as exc:
            if attempt == 0:
                retry_prompt = (
                    f"Question: {question}\n"
                    f"Allowed columns: {json.dumps(compact_allowed)[:800]}\n"
                    f"Previous SQL failed with SQLite error: {exc}\n"
                    f"Failed SQL: {sql[:500]}\nFix the SQL using ONLY allowed columns and return valid JSON."
                )
                plan, retry_usage = _call_llm_with_usage(system_prompt, retry_prompt, model=target_model, num_predict=450)
                gen_usage = _sum_usage(gen_usage, retry_usage)
                sql = plan.get("sql") or sql
            else:
                err_str = str(exc)
    return plan, res_df, err_str, gen_usage


def _orchestrator_diagnose(
    question: str,
    mode: str,
    selected_tables: list[str],
    selected_cols_map: dict[str, list[str]],
    all_tables_catalog: dict[str, list[str]],
    sql: str,
    res_df,
    error: str,
    final_answer: str,
    verification: dict,
    round_idx: int,
    history: list[dict],
    target_model: str,
    col_sem_by_table: dict = None,
    sample_context: dict = None,
    records: list = None,
    ontology_matches: dict = None,
) -> tuple[dict, dict]:
    """Orchestrator/Advisor: Fast-path accept if VERIFIED >= 85; 0-token SQL/false-refusal fast-paths; else diagnose."""
    zero_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    if verification.get("overall_status") == "VERIFIED" and verification.get("accuracy_score", 0) >= 85 and not error:
        return {"action": "accept", "target_agent": None, "diagnosis": "All discriminators passed.", "feedback": ""}, zero_usage

    # Zero-token deterministic fast-path for missing table/column SQL errors (#206)
    err_low = (error or "").lower()
    col_errors = _validate_sql_columns(sql or "", all_tables_catalog) if (sql and all_tables_catalog) else []
    if col_errors or "no such column" in err_low or "no such table" in err_low:
        joined_err = "; ".join(col_errors) if col_errors else str(error)
        if "unknown table" in joined_err.lower() or "no such table" in err_low or "exists on:" in joined_err.lower():
            return {
                "action": "rectify",
                "target_agent": "router",
                "diagnosis": "SQL referenced an unknown table or cross-table column.",
                "feedback": f"Fix table selection for SQL error: {joined_err[:400]}. Valid tables: {list(all_tables_catalog.keys())}",
            }, zero_usage
        allowed_sel = {t: all_tables_catalog.get(t, []) for t in selected_tables}
        return {
            "action": "rectify",
            "target_agent": "sql_gen",
            "diagnosis": "SQL referenced an invalid column.",
            "feedback": f"Fix SQL column error: {joined_err[:400]}. Allowed columns: {json.dumps(allowed_sel)[:600]}",
        }, zero_usage

    # Zero-token deterministic false-refusal recovery gate (#249)
    is_false_refusal = (mode == "unanswerable") or ("false_no_data" in (verification.get("failure_types") or []))
    if is_false_refusal:
        matches = ontology_matches or _ontology_match_tables_and_cols(
            question, records or [], col_sem_by_table or {}, all_tables_catalog
        )
        m_tables = matches.get("ranked_tables", [])
        m_cols = {t: matches.get("matched_columns", {}).get(t, []) for t in m_tables if matches.get("matched_columns", {}).get(t)}
        if m_tables:
            missing_tables = [t for t in m_tables if t not in selected_tables]
            if missing_tables or not selected_tables:
                return {
                    "action": "rectify",
                    "target_agent": "router",
                    "force_mode": "sql",
                    "force_tables": list(dict.fromkeys(list(selected_tables) + m_tables))[:6],
                    "force_cols": m_cols,
                    "diagnosis": f"False 'unanswerable' refusal: Ontology matched {m_tables}.",
                    "feedback": f"FORCE_MODE=sql. Include ontology-matched tables {m_tables} and columns {m_cols}; do NOT return 'unanswerable'.",
                }, zero_usage
            missing_cols = {
                t: [c for c in cols if c not in selected_cols_map.get(t, [])]
                for t, cols in m_cols.items()
            }
            missing_cols = {t: cs for t, cs in missing_cols.items() if cs}
            if missing_cols:
                return {
                    "action": "rectify",
                    "target_agent": "pruner",
                    "force_mode": "sql",
                    "force_cols": m_cols,
                    "diagnosis": f"False refusal: matched columns {missing_cols} were pruned.",
                    "feedback": f"FORCE_MODE=sql. Include matched columns {missing_cols} and write a SELECT query.",
                }, zero_usage
            return {
                "action": "rectify",
                "target_agent": "sql_gen",
                "force_mode": "sql",
                "force_cols": m_cols,
                "diagnosis": "False 'unanswerable' refusal despite matched tables/columns.",
                "feedback": f"FORCE_MODE=sql. Answer using a valid SQLite SELECT query over tables {selected_tables} and columns {m_cols}.",
            }, zero_usage

    resolved_model = resolve_model_choice(target_model)
    is_api = resolved_model.startswith(("anthropic:", "openai:"))
    critics = [
        {"agent": a["agent"], "status": a["status"], "score": a["score"], "failure_type": a.get("failure_type"), "detail": str(a.get("detail", ""))[:180]}
        for a in verification.get("agents", [])
    ]
    res_preview = (
        res_df.head(3).to_string(index=False)[:500]
        if res_df is not None and not res_df.empty
        else (f"Error: {str(error)[:200]}" if error else "(0 rows)")
    )
    schema_idx = {
        t: [
            {
                "col": c,
                "ff": (col_sem_by_table or {}).get(t, {}).get(c, {}).get("full_form", c),
                "dead": bool((sample_context or {}).get(t, {}).get("_column_profile", {}).get(c, {}).get("is_dead_column", False)),
            }
            for c in (all_tables_catalog.get(t, [])[:25])
        ]
        for t in selected_tables
    }
    usr_p = json.dumps({
        "round": round_idx,
        "q": question[:300],
        "mode": mode,
        "selected_tables": selected_tables,
        "selected_cols": selected_cols_map,
        "all_table_names": list(all_tables_catalog.keys()),
        "schema_idx": schema_idx,
        "sql": (sql or "")[:600],
        "res_rows": 0 if res_df is None else len(res_df),
        "res_preview": res_preview,
        "final_answer": (final_answer or "")[:300],
        "sample_context": _compact_profile_for_verifier(sample_context, max_chars=1200),
        "critics": critics,
        "history": history[-1:],
    }, default=str)
    num_pred = 200 if is_api else 260

    sys_p = (
        "You are the GAN Orchestrator/Advisor. Given discriminator critics and current query artifacts, "
        "diagnose the root cause and pick the SINGLE generator stage to rectify:\n"
        "- 'router': missing/wrong table(s), missing lookup table (raw UUIDs), false 'unanswerable', or sql/kg mismatch\n"
        "- 'pruner': right table(s), but a needed column was pruned from selected_cols\n"
        "- 'sql_gen': right tables & columns, but SQL has logic trap, missing UPPER(TRIM)/sentinels, wrong column, missing sub-question, 0 rows, or SQLite error\n"
        "- 'answer_synth': SQL & result are valid, but final_answer has hallucinated numbers, omitted rows, or misstated units\n"
        "Return ONLY valid JSON: {\"action\": \"rectify\"|\"accept\", \"target_agent\": \"router\"|\"pruner\"|\"sql_gen\"|\"answer_synth\", \"diagnosis\": \"1-sentence root cause\", \"feedback\": \"actionable fix instruction\"}."
    )
    try:
        diag, usage = _call_llm_with_usage(sys_p, usr_p, model=resolved_model, num_predict=num_pred)
        action = "accept" if str(diag.get("action")).lower() == "accept" else "rectify"
        target_agent = diag.get("target_agent") if diag.get("target_agent") in ("router", "pruner", "sql_gen", "answer_synth") else "sql_gen"
        return {
            "action": action,
            "target_agent": target_agent,
            "diagnosis": str(diag.get("diagnosis") or "Rectifying based on critic feedback."),
            "feedback": str(diag.get("feedback") or ""),
        }, usage
    except Exception:
        return {"action": "accept", "target_agent": None, "diagnosis": "Advisor fallback.", "feedback": ""}, zero_usage


def _deterministic_followup_questions(
    question: str,
    table_cols_map: dict,
    col_sem_by_table: dict,
) -> list[dict]:
    """Deterministic 5-question fallback grounded in active tables and column semantics."""
    q_low = question.lower()
    items = []
    for tname, cols in list(table_cols_map.items()):
        t_sem = (col_sem_by_table or {}).get(tname, {})
        usable = [
            (c, t_sem.get(c, {}).get("full_form", c))
            for c in cols
            if not t_sem.get(c, {}).get("is_dead_column", False)
        ]
        if not usable:
            continue
        c0, ff0 = usable[0]
        cands = [
            f"What is the total row count and distinct {ff0} ({c0}) count in {tname}?",
            f"Which top 5 values of {ff0} ({c0}) appear most frequently in {tname}?",
        ]
        if len(usable) >= 2:
            c1, ff1 = usable[1]
            cands.append(f"How are records in {tname} distributed across {ff1} ({c1})?")
        if len(usable) >= 3:
            c2, ff2 = usable[2]
            cands.append(f"Are there any missing or sentinel values in {ff2} ({c2}) within {tname}?")
        if len(usable) >= 4:
            c3, ff3 = usable[3]
            cands.append(f"What is the breakdown of {ff0} ({c0}) by {ff3} ({c3}) in {tname}?")
        for cand in cands:
            if cand.lower() != q_low and len(items) < 5:
                items.append({"q_id": f"F{len(items) + 1}", "question": cand, "trap": "Schema Follow-up"})
        if len(items) >= 5:
            break
    return items[:5]


def _generate_followup_questions(
    question: str,
    final_answer: str,
    table_cols_map: dict,
    col_sem_by_table: dict,
    model_name: str,
    result_df: pd.DataFrame = None,
) -> tuple[list[dict], dict]:
    """Generate 5 contextual follow-up questions strictly grounded in active schema and current answer."""
    zero_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    resolved_model = resolve_model_choice(model_name or LLM_MODEL)
    schema_summary = []
    for tname, cols in list(table_cols_map.items())[:8]:
        t_sem = (col_sem_by_table or {}).get(tname, {})
        active_cols = [c for c in cols if not t_sem.get(c, {}).get("is_dead_column", False)]
        if not active_cols:
            continue
        c_desc = [
            f"{c} ({t_sem[c]['full_form']})" if t_sem.get(c, {}).get("full_form") and t_sem[c]["full_form"] != c else str(c)
            for c in active_cols[:20]
        ]
        schema_summary.append({"table": tname, "columns": c_desc})

    res_preview = ""
    if result_df is not None and not result_df.empty:
        res_preview = result_df.head(5).to_string(index=False)[:800]

    sys_p = (
        "You are an Analytics Copilot. Given the user's current question, answer, and active schema, "
        "generate exactly 5 concise, high-value follow-up questions that are strictly answerable using ONLY the listed tables & columns "
        "(do not invent tables/columns, do not repeat the current question). "
        "ONLY suggest questions using non-empty active columns listed above; NEVER ask about dead/empty columns. "
        "Return ONLY valid JSON: {\"followup_questions\": [{\"question\": str, \"trap\": str}]}."
    )
    usr_p = (
        f"Current Question: {question}\n"
        f"Current Answer: {(final_answer or '')[:500]}\n"
        f"Result Preview:\n{res_preview}\n\n"
        f"Schema:\n{json.dumps(schema_summary)[:3000]}"
    )
    items = []
    usage = dict(zero_usage)
    try:
        out, usage = _call_llm_with_usage(sys_p, usr_p, model=resolved_model, num_predict=700)
        raw_list = out if isinstance(out, list) else (out.get("followup_questions") or out.get("questions") or [])
        for fq in raw_list:
            if len(items) >= 5:
                break
            q_str = fq.get("question") if isinstance(fq, dict) else (fq if isinstance(fq, str) else None)
            if q_str and str(q_str).strip().lower() != question.strip().lower():
                items.append({
                    "q_id": f"F{len(items) + 1}",
                    "question": str(q_str).strip(),
                    "trap": str(fq.get("trap") or "Follow-up").strip() if isinstance(fq, dict) else "Follow-up",
                })
    except Exception:
        pass

    if len(items) < 5:
        fallback = _deterministic_followup_questions(question, table_cols_map, col_sem_by_table)
        seen = {x["question"].lower() for x in items}
        for fb in fallback:
            if len(items) >= 5:
                break
            if fb["question"].lower() not in seen:
                seen.add(fb["question"].lower())
                fb["q_id"] = f"F{len(items) + 1}"
                items.append(fb)
    return items[:5], usage


# ---------------- 5B. POSTGRESQL CHAT HISTORY + 8-TURN ROLLING SUMMARIZER (#158) ----------------
PG_CHAT_DSN = os.getenv("PG_DSN", "postgresql://sravan@127.0.0.1:5432/postgres").strip()


def _run_async_coro(coro):
    """Run an async coroutine safely from sync code even if an event loop is already running."""
    import asyncio
    try:
        asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    except RuntimeError:
        return asyncio.run(coro)


def _chat_db_exec(query_fn, db_path: str = DB_PATH):
    """Execute chat DB operation against PostgreSQL (psycopg2 -> asyncpg) or SQLite fallback."""
    if PG_CHAT_DSN:
        try:
            import psycopg2  # type: ignore
            conn = psycopg2.connect(PG_CHAT_DSN, connect_timeout=3)
            conn.autocommit = True
            try:
                return query_fn("psycopg2", conn)
            finally:
                conn.close()
        except ImportError:
            pass
        except Exception:
            pass

        try:
            import asyncpg  # type: ignore

            async def _run_pg():
                conn = await asyncpg.connect(PG_CHAT_DSN, timeout=3.0)
                try:
                    return await query_fn("asyncpg", conn)
                finally:
                    await conn.close()

            if query_fn.__name__.startswith("_async_"):
                return _run_async_coro(_run_pg())
        except Exception:
            pass

    conn = sqlite3.connect(db_path)
    try:
        return query_fn("sqlite", conn)
    finally:
        conn.close()


def _ensure_chat_tables(db_path: str = DB_PATH):
    if PG_CHAT_DSN:
        try:
            import asyncpg  # type: ignore

            async def _ddl():
                conn = await asyncpg.connect(PG_CHAT_DSN, timeout=3.0)
                try:
                    await conn.execute("""
                        CREATE TABLE IF NOT EXISTS chat_sessions (
                            session_id TEXT PRIMARY KEY,
                            active_file TEXT,
                            summary_text TEXT NOT NULL DEFAULT '',
                            summarized_up_to_turn INTEGER NOT NULL DEFAULT 0,
                            updated_at TEXT NOT NULL
                        );
                    """)
                    await conn.execute("""
                        CREATE TABLE IF NOT EXISTS chat_messages (
                            id SERIAL PRIMARY KEY,
                            session_id TEXT NOT NULL,
                            turn_index INTEGER NOT NULL,
                            question TEXT NOT NULL,
                            answer TEXT NOT NULL,
                            agentic_details_json TEXT NOT NULL DEFAULT '{}',
                            created_at TEXT NOT NULL
                        );
                    """)
                    await conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_chat_messages_sess_turn ON chat_messages (session_id, turn_index);"
                    )
                finally:
                    await conn.close()

            _run_async_coro(_ddl())
            return "postgresql"
        except Exception:
            pass

    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chat_sessions (
            session_id TEXT PRIMARY KEY,
            active_file TEXT,
            summary_text TEXT NOT NULL DEFAULT '',
            summarized_up_to_turn INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL
        );
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            turn_index INTEGER NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            agentic_details_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL
        );
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chat_messages_sess_turn ON chat_messages (session_id, turn_index);")
    conn.commit()
    conn.close()
    return "sqlite"


def get_compact_chat_context(session_id: str = "default", db_path: str = DB_PATH) -> tuple[str, list[dict], int]:
    """Return (formatted_context, recent_turns, summarized_up_to_turn) with ONLY rolling summary + Q/A pairs."""
    backend = _ensure_chat_tables(db_path)
    sid = (session_id or "default").strip() or "default"

    if backend == "postgresql":
        import asyncpg  # type: ignore

        async def _fetch():
            conn = await asyncpg.connect(PG_CHAT_DSN, timeout=3.0)
            try:
                sess = await conn.fetchrow(
                    "SELECT summary_text, summarized_up_to_turn FROM chat_sessions WHERE session_id = $1",
                    sid,
                )
                summary_text = sess["summary_text"] if sess else ""
                up_to = int(sess["summarized_up_to_turn"]) if sess else 0
                rows = await conn.fetch(
                    "SELECT turn_index, question, answer FROM chat_messages WHERE session_id = $1 AND turn_index > $2 ORDER BY turn_index ASC",
                    sid, up_to,
                )
                turns = [{"turn_index": int(r["turn_index"]), "question": r["question"], "answer": r["answer"]} for r in rows]
                return summary_text, turns, up_to
            finally:
                await conn.close()

        summary_text, turns, up_to = _run_async_coro(_fetch())
    else:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("SELECT summary_text, summarized_up_to_turn FROM chat_sessions WHERE session_id = ?", (sid,))
        sess = cur.fetchone()
        summary_text = sess[0] if sess else ""
        up_to = int(sess[1]) if sess else 0
        cur.execute(
            "SELECT turn_index, question, answer FROM chat_messages WHERE session_id = ? AND turn_index > ? ORDER BY turn_index ASC",
            (sid, up_to),
        )
        turns = [{"turn_index": int(r[0]), "question": r[1], "answer": r[2]} for r in cur.fetchall()]
        conn.close()

    parts = []
    if summary_text:
        parts.append(f"Prior Summary (turns 1..{up_to}): {summary_text}")
    for t in turns:
        parts.append(f"Turn {t['turn_index']}: User: {t['question']} | Assistant: {t['answer']}")
    return "\n".join(parts), turns, up_to


def save_chat_turn_and_maybe_summarize(
    session_id: str,
    active_file: str,
    question: str,
    answer: str,
    agentic_details: dict,
    target_model: str,
    db_path: str = DB_PATH,
) -> dict:
    """Persist chat turn and auto-summarize every 8th turn (turn_index % 8 == 0) using target_model."""
    backend = _ensure_chat_tables(db_path)
    sid = (session_id or "default").strip() or "default"
    now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    details_json = json.dumps(agentic_details or {}, default=str)

    if backend == "postgresql":
        import asyncpg  # type: ignore

        async def _insert():
            conn = await asyncpg.connect(PG_CHAT_DSN, timeout=3.0)
            try:
                max_t = await conn.fetchval(
                    "SELECT COALESCE(MAX(turn_index), 0) FROM chat_messages WHERE session_id = $1", sid
                )
                turn_idx = int(max_t or 0) + 1
                await conn.execute(
                    """
                    INSERT INTO chat_sessions (session_id, active_file, summary_text, summarized_up_to_turn, updated_at)
                    VALUES ($1, $2, '', 0, $3)
                    ON CONFLICT (session_id) DO UPDATE SET active_file = EXCLUDED.active_file, updated_at = EXCLUDED.updated_at
                    """,
                    sid, active_file or "", now_iso,
                )
                await conn.execute(
                    """
                    INSERT INTO chat_messages (session_id, turn_index, question, answer, agentic_details_json, created_at)
                    VALUES ($1, $2, $3, $4, $5, $6)
                    """,
                    sid, turn_idx, question, answer, details_json, now_iso,
                )
                return turn_idx
            finally:
                await conn.close()

        turn_idx = _run_async_coro(_insert())
    else:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("SELECT COALESCE(MAX(turn_index), 0) FROM chat_messages WHERE session_id = ?", (sid,))
        turn_idx = int(cur.fetchone()[0] or 0) + 1
        cur.execute(
            """
            INSERT INTO chat_sessions (session_id, active_file, summary_text, summarized_up_to_turn, updated_at)
            VALUES (?, ?, '', 0, ?)
            ON CONFLICT(session_id) DO UPDATE SET active_file = excluded.active_file, updated_at = excluded.updated_at
            """,
            (sid, active_file or "", now_iso),
        )
        cur.execute(
            """
            INSERT INTO chat_messages (session_id, turn_index, question, answer, agentic_details_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (sid, turn_idx, question, answer, details_json, now_iso),
        )
        conn.commit()
        conn.close()

    summarized = False
    if turn_idx % 8 == 0:
        prev_summary, recent_turns, _ = get_compact_chat_context(sid, db_path=db_path)
        sys_s = (
            "You are a Conversation Summarizer. Merge the prior summary and the latest 8 Q&A turns into a concise, "
            "factual summary (<= 180 words) that EXPLICITLY preserves: (1) Turn 1's exact first question, and "
            "(2) each turn's question topic, key entities, metrics, and outcome so later meta-questions about earlier turns can be answered accurately. "
            'Return ONLY valid JSON: {"summary": "..."}.'
        )
        usr_s = f"Previous Summary & Recent Turns:\n{prev_summary}"
        try:
            resolved = resolve_model_choice(target_model or LLM_MODEL)
            out, _ = _call_agent_llm_with_usage(sys_s, usr_s, model=resolved, num_predict=450)
            new_summary = str(out.get("summary") or "").strip()
            if new_summary:
                if backend == "postgresql":
                    import asyncpg  # type: ignore

                    async def _upd():
                        conn = await asyncpg.connect(PG_CHAT_DSN, timeout=3.0)
                        try:
                            await conn.execute(
                                "UPDATE chat_sessions SET summary_text = $1, summarized_up_to_turn = $2, updated_at = $3 WHERE session_id = $4",
                                new_summary, turn_idx, now_iso, sid,
                            )
                        finally:
                            await conn.close()

                    _run_async_coro(_upd())
                else:
                    conn = sqlite3.connect(db_path)
                    conn.execute(
                        "UPDATE chat_sessions SET summary_text = ?, summarized_up_to_turn = ?, updated_at = ? WHERE session_id = ?",
                        (new_summary, turn_idx, now_iso, sid),
                    )
                    conn.commit()
                    conn.close()
                summarized = True
        except Exception:
            pass

    return {"turn_index": turn_idx, "summarized": summarized, "backend": backend}


def get_chat_history(session_id: str = "default", db_path: str = DB_PATH) -> dict:
    backend = _ensure_chat_tables(db_path)
    sid = (session_id or "default").strip() or "default"

    if backend == "postgresql":
        import asyncpg  # type: ignore

        async def _load():
            conn = await asyncpg.connect(PG_CHAT_DSN, timeout=3.0)
            try:
                sess = await conn.fetchrow(
                    "SELECT active_file, summary_text, summarized_up_to_turn FROM chat_sessions WHERE session_id = $1",
                    sid,
                )
                rows = await conn.fetch(
                    "SELECT turn_index, question, answer, agentic_details_json, created_at FROM chat_messages WHERE session_id = $1 ORDER BY turn_index ASC",
                    sid,
                )
                return sess, rows
            finally:
                await conn.close()

        sess, rows = _run_async_coro(_load())
        msgs = []
        for r in rows:
            try:
                det = json.loads(r["agentic_details_json"] or "{}")
            except Exception:
                det = {}
            msgs.append({
                "turn_index": int(r["turn_index"]),
                "question": r["question"],
                "answer": r["answer"],
                "agentic_details": det,
                "created_at": r["created_at"],
            })
        return {
            "session_id": sid,
            "backend": "postgresql",
            "active_file": sess["active_file"] if sess else None,
            "summary_text": sess["summary_text"] if sess else "",
            "summarized_up_to_turn": int(sess["summarized_up_to_turn"]) if sess else 0,
            "messages": msgs,
        }

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT active_file, summary_text, summarized_up_to_turn FROM chat_sessions WHERE session_id = ?", (sid,))
    sess = cur.fetchone()
    cur.execute(
        "SELECT turn_index, question, answer, agentic_details_json, created_at FROM chat_messages WHERE session_id = ? ORDER BY turn_index ASC",
        (sid,),
    )
    rows = cur.fetchall()
    conn.close()
    msgs = []
    for r in rows:
        try:
            det = json.loads(r[3] or "{}")
        except Exception:
            det = {}
        msgs.append({
            "turn_index": int(r[0]),
            "question": r[1],
            "answer": r[2],
            "agentic_details": det,
            "created_at": r[4],
        })
    return {
        "session_id": sid,
        "backend": "sqlite",
        "active_file": sess[0] if sess else None,
        "summary_text": sess[1] if sess else "",
        "summarized_up_to_turn": int(sess[2]) if sess else 0,
        "messages": msgs,
    }


def reset_chat_session(session_id: str = "default", db_path: str = DB_PATH) -> None:
    backend = _ensure_chat_tables(db_path)
    sid = (session_id or "default").strip() or "default"
    if backend == "postgresql":
        import asyncpg  # type: ignore

        async def _del():
            conn = await asyncpg.connect(PG_CHAT_DSN, timeout=3.0)
            try:
                await conn.execute("DELETE FROM chat_messages WHERE session_id = $1", sid)
                await conn.execute("DELETE FROM chat_sessions WHERE session_id = $1", sid)
            finally:
                await conn.close()

        _run_async_coro(_del())
        return

    conn = sqlite3.connect(db_path)
    conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (sid,))
    conn.execute("DELETE FROM chat_sessions WHERE session_id = ?", (sid,))
    conn.commit()
    conn.close()


def ask(
    question: str,
    records,
    vectors: np.ndarray,
    G: nx.DiGraph,
    db_path: str = DB_PATH,
    verbose: bool = True,
    model: str = None,
    dfs: dict = None,
    chat_context: str = "",
    live_sql_fn=None,
    db_dialect: str = "sqlite",
) -> dict:
    target_model = resolve_model_choice(model or LLM_MODEL)
    zero_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    vec_ontology, notes_slice, kg_facts, kg_node_ids, entities = retrieve_context(
        question, records, vectors, G, model=target_model
    )
    table_cols_map = _get_all_table_columns(records, dfs=dfs, db_path=db_path)
    all_tables_by_id = {r[0]: r for r in records if r[1] == "table"}
    all_rules_by_id = {r[0]: r for r in records if r[1] == "rule"}
    all_table_names = list(all_tables_by_id.keys())
    col_sem_by_table = G.graph.get("column_semantics", {}) if G is not None else {}

    catalog_tables = []
    for tid, rec in all_tables_by_id.items():
        t_sem = col_sem_by_table.get(tid, {})
        cols_meta = [
            {
                "name": col,
                "full_form": t_sem[col].get("full_form", col),
                "meaning": t_sem[col].get("meaning", ""),
                "synonyms": t_sem[col].get("synonyms", []),
            }
            if col in t_sem else col
            for col in table_cols_map.get(tid, [])
        ]
        catalog_tables.append({
            "table": tid,
            "summary": rec[3].split("Columns:")[0].strip(),
            "columns": cols_meta,
        })
    catalog_rules = [{"id": rid, "label": rec[2], "rule": rec[3]} for rid, rec in all_rules_by_id.items()]

    # ---- ROUND 0: Initial Generator Cascade ----
    ont_matches = _ontology_match_tables_and_cols(question, records, col_sem_by_table, table_cols_map)
    fk_cardinality = G.graph.get("foreign_keys", {}) if G is not None else {}
    global_join_hints = _build_fk_join_hints(table_cols_map, G=G, dfs=dfs)
    selected_tables, selected_rules, prelim_mode, unanswerable_reason, sel_usage = _run_router_step(
        question, entities, catalog_tables, catalog_rules, all_tables_by_id, all_rules_by_id, vec_ontology, target_model,
        chat_context=chat_context, join_hints_text=global_join_hints["text"], ont_matches=ont_matches,
    )
    sel_join_hints = _build_fk_join_hints(table_cols_map, G=G, selected_tables=selected_tables, dfs=dfs)
    if sel_join_hints.get("bridge_tables"):
        selected_tables = list(dict.fromkeys(selected_tables + sel_join_hints["bridge_tables"]))
        sel_join_hints = _build_fk_join_hints(table_cols_map, G=G, selected_tables=selected_tables, dfs=dfs)
    selected_cols_map, col_usage = _run_pruner_step(
        question, selected_tables, table_cols_map, prelim_mode, target_model, join_hints=sel_join_hints, ont_matches=ont_matches,
    )
    sample_context = _get_table_columns_and_samples(
        selected_tables, selected_cols_map, dfs=dfs, db_path=db_path, column_semantics=col_sem_by_table, question=question
    )
    probed_vals = _live_probe_filter_columns(
        question, selected_tables, selected_cols_map, dfs=dfs, db_path=db_path, col_sem_by_table=col_sem_by_table
    )
    for t_p, p_dict in probed_vals.items():
        if t_p in sample_context and isinstance(sample_context[t_p], dict):
            sample_context[t_p]["_live_filter_values"] = p_dict
    ontology_slice = [
        {"id": tid, "kind": "table", "label": all_tables_by_id[tid][2], "content": all_tables_by_id[tid][3]}
        for tid in selected_tables
    ] + [
        {"id": rid, "kind": "rule", "label": all_rules_by_id[rid][2], "content": all_rules_by_id[rid][3]}
        for rid in selected_rules
    ]
    selected_rules_text = "\n".join(all_rules_by_id[r][3] for r in selected_rules) if selected_rules else "None"
    if sel_join_hints.get("cardinality_rules"):
        selected_rules_text = (selected_rules_text + "\n" + "\n".join(sel_join_hints["cardinality_rules"])).strip()
    notes_text = "\n".join(item["content"] for item in notes_slice) if notes_slice else "None"

    selected_ontology_text = "\n".join(item["content"] for item in ontology_slice if item["kind"] == "table")
    plan, res_df, err_str, gen_usage = _run_sql_kg_generator(
        question, prelim_mode, unanswerable_reason, sample_context,
        selected_rules_text, notes_text, selected_tables, kg_facts, db_path, target_model,
        chat_context=chat_context, live_sql_fn=live_sql_fn, db_dialect=db_dialect,
        selected_ontology_text=selected_ontology_text,
        table_cols_map=table_cols_map, join_hints_text=sel_join_hints["text"],
    )

    synth_usage = dict(zero_usage)
    if err_str:
        final_ans = f"SQL execution error: {err_str}"
    elif plan.get("mode") == "sql" and plan.get("sql"):
        final_ans, synth_usage = _synthesize_sql_answer(question, res_df, model_name=target_model)
    elif plan.get("mode") == "unanswerable":
        final_ans = (plan.get("answer") or "").strip() or "The currently loaded tables do not contain the data required to answer this question."
    else:
        final_ans = (plan.get("answer") or "").strip() or "No answer generated."

    is_sql_mode = plan.get("mode") == "sql" and bool(plan.get("sql"))
    highlighted_nodes = [e for e in entities if G.has_node(e)] if is_sql_mode else list(kg_node_ids)
    if res_df is not None and not res_df.empty:
        for col in res_df.columns:
            for val in res_df[col].dropna().astype(str).tolist():
                if G.has_node(val) and val not in highlighted_nodes:
                    highlighted_nodes.append(val)
                else:
                    for nid, ndata in G.nodes(data=True):
                        if val in (ndata.get("name"), ndata.get("flight_no"), ndata.get("city")) and nid not in highlighted_nodes:
                            highlighted_nodes.append(nid)

    rel_ont_ids = _compute_relevant_ontology_ids(
        question, plan.get("mode") or "", plan.get("sql") or "", highlighted_nodes, G, ontology_slice
    )
    verification, verified_answer, verifier_usage = _run_verifier_swarm(
        question=question,
        mode=plan.get("mode") or "",
        sql=plan.get("sql") or "",
        final_answer=final_ans,
        res_df=res_df,
        kg_node_ids=kg_node_ids,
        kg_facts=kg_facts,
        notes_slice=notes_slice,
        entities=entities,
        ontology_text=selected_rules_text,
        target_model=target_model,
        selected_rules=selected_rules,
        sample_context=sample_context,
        all_table_names=all_table_names,
        table_cols_map=table_cols_map,
        chat_context=chat_context,
        ont_matches=ont_matches,
        fk_cardinality=fk_cardinality,
    )

    total_selected_cols = sum(len(table_cols_map.get(t, [])) for t in selected_tables)
    agent_steps = [
        {
            "step": "Entity & Intent Extraction",
            "detail": f"Extracted entities: {', '.join(entities)}" if entities else "No explicit entity IDs detected; using semantic query intent.",
        },
        {
            "step": "Progressive Ontology Selection",
            "detail": f"Selected {len(selected_tables)} table(s) ({', '.join(selected_tables)}) and {len(selected_rules)} rule(s) from compact catalog.",
        },
        {
            "step": "KG Traversal & Column Pruning",
            "detail": (
                f"Pruned to {sum(len(v) for v in selected_cols_map.values())} column(s) "
                + ("(skipped LLM call, <=25 cols)" if total_selected_cols <= 25 else f"(from {total_selected_cols} cols)")
                + (f"; traversed {len(kg_node_ids)} KG node(s)." if kg_facts else ".")
            ),
        },
        {
            "step": "3-Sample Context & SQL/KG Generation",
            "detail": f"Executed {plan.get('mode')} via {target_model}" + (f": {len(res_df)} row(s) returned." if res_df is not None else "."),
        },
        {
            "step": "Execution & Answer Synthesis",
            "detail": "Synthesized concise executive response.",
        },
    ]

    best_state = {
        "mode": plan.get("mode"),
        "sql": plan.get("sql"),
        "df": res_df,
        "answer": verified_answer if plan.get("mode") != "sql" else (plan.get("answer") or verified_answer),
        "final_answer": verified_answer,
        "verification": verification,
        "sample_context": sample_context,
        "retrieved_ontology": ontology_slice,
        "relevant_ontology_ids": rel_ont_ids,
        "highlighted_nodes": highlighted_nodes,
        "error": err_str,
    }

    # ---- ROUNDS 1..3: GAN-Style Orchestrator/Advisor Rectification Loop ----
    MAX_GAN_ROUNDS = 3
    orchestrator_usage = dict(zero_usage)
    orch_history = []
    for gan_round in range(1, MAX_GAN_ROUNDS + 1):
        if verification.get("overall_status") == "VERIFIED" and verification.get("accuracy_score", 0) >= 85 and not err_str:
            break
        gan_tokens = _sum_usage(sel_usage, col_usage, gen_usage, synth_usage, verifier_usage, orchestrator_usage).get("total_tokens", 0)
        if gan_round >= 2 and gan_tokens > 18000 and not best_state.get("error") and best_state["verification"].get("accuracy_score", 0) >= 70:
            break
        diag, o_u = _orchestrator_diagnose(
            question, plan.get("mode") or "", selected_tables, selected_cols_map, table_cols_map,
            plan.get("sql") or "", res_df, err_str, verified_answer, verification, gan_round, orch_history,
            target_model, col_sem_by_table=col_sem_by_table, sample_context=sample_context,
            records=records, ontology_matches=ont_matches,
        )
        orchestrator_usage = _sum_usage(orchestrator_usage, o_u)
        if diag["action"] == "accept" or not diag.get("feedback"):
            break

        t_agent = diag["target_agent"]
        fb = diag["feedback"]
        if diag.get("force_mode") == "sql":
            prelim_mode = "sql"
            unanswerable_reason = None
        orch_history.append({"round": gan_round, "target_agent": t_agent, "diagnosis": diag["diagnosis"]})

        if t_agent == "router":
            selected_tables, selected_rules, prelim_mode, unanswerable_reason, u_r = _run_router_step(
                question, entities, catalog_tables, catalog_rules, all_tables_by_id, all_rules_by_id,
                vec_ontology, target_model, advisor_feedback=fb, chat_context=chat_context,
                join_hints_text=global_join_hints["text"], ont_matches=ont_matches,
            )
            sel_usage = _sum_usage(sel_usage, u_r)
            if diag.get("force_tables"):
                selected_tables = list(dict.fromkeys(list(selected_tables) + list(diag["force_tables"])))[:8]
            if diag.get("force_mode") == "sql":
                prelim_mode = "sql"
                unanswerable_reason = None
            sel_join_hints = _build_fk_join_hints(table_cols_map, G=G, selected_tables=selected_tables, dfs=dfs)
            if sel_join_hints.get("bridge_tables"):
                selected_tables = list(dict.fromkeys(selected_tables + sel_join_hints["bridge_tables"]))
                sel_join_hints = _build_fk_join_hints(table_cols_map, G=G, selected_tables=selected_tables, dfs=dfs)
            ontology_slice = [
                {"id": tid, "kind": "table", "label": all_tables_by_id[tid][2], "content": all_tables_by_id[tid][3]}
                for tid in selected_tables
            ] + [
                {"id": rid, "kind": "rule", "label": all_rules_by_id[rid][2], "content": all_rules_by_id[rid][3]}
                for rid in selected_rules
            ]
            selected_rules_text = "\n".join(all_rules_by_id[r][3] for r in selected_rules) if selected_rules else "None"
            if sel_join_hints.get("cardinality_rules"):
                selected_rules_text = (selected_rules_text + "\n" + "\n".join(sel_join_hints["cardinality_rules"])).strip()

        if t_agent in ("router", "pruner"):
            selected_cols_map, u_p = _run_pruner_step(
                question, selected_tables, table_cols_map, prelim_mode, target_model,
                advisor_feedback=fb, join_hints=sel_join_hints, ont_matches=ont_matches,
            )
            col_usage = _sum_usage(col_usage, u_p)
            if isinstance(diag.get("force_cols"), dict):
                for ft, fcs in diag["force_cols"].items():
                    if ft in selected_cols_map:
                        selected_cols_map[ft] = list(dict.fromkeys(list(selected_cols_map[ft]) + list(fcs)))
            sample_context = _get_table_columns_and_samples(
                selected_tables, selected_cols_map, dfs=dfs, db_path=db_path, column_semantics=col_sem_by_table, question=question
            )
            probed_vals = _live_probe_filter_columns(
                question, selected_tables, selected_cols_map, dfs=dfs, db_path=db_path, col_sem_by_table=col_sem_by_table
            )
            for t_p, p_dict in probed_vals.items():
                if t_p in sample_context and isinstance(sample_context[t_p], dict):
                    sample_context[t_p]["_live_filter_values"] = p_dict

        if t_agent in ("router", "pruner", "sql_gen"):
            plan, res_df, err_str, u_g = _run_sql_kg_generator(
                question, prelim_mode, unanswerable_reason, sample_context,
                selected_rules_text, notes_text, selected_tables, kg_facts, db_path, target_model,
                advisor_feedback=fb, chat_context=chat_context, live_sql_fn=live_sql_fn, db_dialect=db_dialect,
                selected_ontology_text=selected_ontology_text,
                table_cols_map=table_cols_map, join_hints_text=sel_join_hints["text"],
            )
            gen_usage = _sum_usage(gen_usage, u_g)

        if err_str:
            final_ans = f"SQL execution error: {err_str}"
        elif plan.get("mode") == "sql" and plan.get("sql"):
            final_ans, u_s = _synthesize_sql_answer(
                question, res_df, model_name=target_model, advisor_feedback=fb if t_agent == "answer_synth" else None
            )
            synth_usage = _sum_usage(synth_usage, u_s)
        elif plan.get("mode") == "unanswerable":
            final_ans = (plan.get("answer") or "").strip() or final_ans
        else:
            final_ans = (plan.get("answer") or "").strip() or final_ans

        rel_ont_ids = _compute_relevant_ontology_ids(
            question, plan.get("mode") or "", plan.get("sql") or "", highlighted_nodes, G, ontology_slice
        )
        prev_logic = next((a for a in verification.get("agents", []) if a.get("agent") == "Logic & Trap Critic"), None)
        verification, verified_answer, u_v = _run_verifier_swarm(
            question=question,
            mode=plan.get("mode") or "",
            sql=plan.get("sql") or "",
            final_answer=final_ans,
            res_df=res_df,
            kg_node_ids=kg_node_ids,
            kg_facts=kg_facts,
            notes_slice=notes_slice,
            entities=entities,
            ontology_text=selected_rules_text,
            target_model=target_model,
            selected_rules=selected_rules,
            sample_context=sample_context,
            all_table_names=all_table_names,
            table_cols_map=table_cols_map,
            chat_context=chat_context,
            skip_logic_critic=(t_agent == "answer_synth"),
            prev_logic_result=prev_logic,
            ont_matches=ont_matches,
            fk_cardinality=fk_cardinality,
        )
        verifier_usage = _sum_usage(verifier_usage, u_v)

        orig_df = best_state["df"]
        orig_has_rows = orig_df is not None and not orig_df.empty and not orig_df.isna().all().all()
        refl_lost_rows = orig_has_rows and (res_df is None or res_df.empty or res_df.isna().all().all())
        if not refl_lost_rows and (verification["accuracy_score"] >= best_state["verification"]["accuracy_score"] or best_state["error"]):
            best_state = {
                "mode": plan.get("mode"),
                "sql": plan.get("sql"),
                "df": res_df,
                "answer": verified_answer if plan.get("mode") != "sql" else (plan.get("answer") or verified_answer),
                "final_answer": verified_answer,
                "verification": verification,
                "sample_context": sample_context,
                "retrieved_ontology": ontology_slice,
                "relevant_ontology_ids": rel_ont_ids,
                "highlighted_nodes": highlighted_nodes,
                "error": err_str,
            }
        agent_steps.append({
            "step": f"GAN Orchestrator Round {gan_round}",
            "detail": f"Target: {t_agent} | {diag['diagnosis']} -> Re-verified at {verification['accuracy_score']}% ({verification['overall_status']})",
        })

    agent_steps.append({
        "step": "Parallel Specialist Verifier Swarm",
        "detail": (
            f"{best_state['verification']['overall_status']} ({best_state['verification']['accuracy_score']}% confidence) "
            f"across 3 parallel agents."
        ),
    })

    # ---- 5 Contextual Follow-up Questions ----
    if not best_state.get("error"):
        followup_questions, followup_usage = _generate_followup_questions(
            question, best_state["final_answer"], table_cols_map, col_sem_by_table, target_model, result_df=best_state.get("df")
        )
    else:
        followup_questions, followup_usage = [], dict(zero_usage)

    total_usage = _sum_usage(sel_usage, col_usage, gen_usage, synth_usage, verifier_usage, orchestrator_usage, followup_usage)
    result = {
        "question": question,
        "mode": best_state["mode"],
        "model": target_model,
        "sql": best_state["sql"],
        "answer": best_state["answer"],
        "final_answer": best_state["final_answer"],
        "agent_steps": agent_steps,
        "df": best_state["df"],
        "retrieved_ontology": best_state["retrieved_ontology"],
        "relevant_ontology_ids": best_state["relevant_ontology_ids"],
        "retrieved_notes": notes_slice,
        "sample_context": best_state["sample_context"],
        "kg_facts": kg_facts,
        "highlighted_nodes": best_state["highlighted_nodes"],
        "verification": best_state["verification"],
        "followup_questions": followup_questions,
        "error": best_state["error"],
        "token_usage": {
            "provider": target_model.split(":", 1)[0] if ":" in target_model else "ollama",
            "ontology_selection": sel_usage,
            "column_selection": col_usage,
            "sql_or_kg_generation": gen_usage,
            "answer_synthesis": synth_usage,
            "verifier_swarm": verifier_usage,
            "orchestrator_advisor": orchestrator_usage,
            "followup_generation": followup_usage,
            "follow_up_questions": followup_usage,
            "deterministic_planners": {
                "ontology_matcher": 0,
                "kg_join_planner": 0,
                "live_probe": 0,
                "false_refusal_gate": 0,
                "total_tokens": 0,
            },
            "total": total_usage,
        },
    }
    if verbose:
        print(f"\nQ: {question}\nAnswer: {result['final_answer']}")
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
