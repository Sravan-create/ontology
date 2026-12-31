import os
import re
import math
import time
import json
import queue
import shutil
import sqlite3
import threading
import importlib.util
from typing import Optional
import pandas as pd
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from mcp_db_server import EMBEDDED_MCP_SERVER, McpClientManager, get_internal_mcp_auth_header
import nlp_db_onboarding as mcp_db

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
STATIC_DIR = os.path.join(BASE_DIR, "static")
STATE_FILE = os.path.join(BASE_DIR, "active_state.json")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

# Import core engine from "demo file.py"
_spec = importlib.util.spec_from_file_location("demo_engine", os.path.join(BASE_DIR, "demo file.py"))
engine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(engine)

app = FastAPI(title="Flight Ops Ontology & Knowledge Graph Studio")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# In-memory application state
STATE_LOCK = threading.RLock()
STATE = {
    "excel_path": engine.DEFAULT_EXCEL_PATH,
    "source_paths": [engine.DEFAULT_EXCEL_PATH],
    "pending_upload_paths": [],
    "pending_model_choice": None,
    "live_db": None,
    "ontology_undo_stack": [],
    "dfs": None,
    "records": None,
    "vectors": None,
    "G": None,
    "custom_ontology": None,
    "sample_questions": [],
}


def _refresh_state(
    sources,
    use_agents: bool = False,
    saved_custom_ontology=None,
    saved_sample_questions=None,
    model_choice: Optional[str] = None,
):
    paths = [sources] if isinstance(sources, str) else list(sources)
    ingestion_report = None
    custom_ontology = saved_custom_ontology
    if use_agents:
        dfs, records, vectors, G, custom_ontology, ingestion_report = engine.load_workbook_with_agents(
            paths, engine.DB_PATH, model_choice=model_choice
        )
    else:
        dfs, records, vectors = engine.load_workbook(paths, engine.DB_PATH)
        G = engine.build_kg(dfs, custom_ontology=saved_custom_ontology)

    _, sample_questions = engine._read_sources_to_dfs(paths)
    if not sample_questions:
        if ingestion_report:
            sample_questions = ingestion_report.get("suggested_questions", [])[:5]
        elif saved_sample_questions:
            sample_questions = saved_sample_questions

    STATE["excel_path"] = paths[0]
    STATE["source_paths"] = paths
    STATE["live_db"] = None
    STATE["ontology_undo_stack"] = []
    STATE["dfs"] = dfs
    STATE["records"] = records
    STATE["vectors"] = vectors
    STATE["G"] = G
    STATE["custom_ontology"] = custom_ontology
    STATE["sample_questions"] = sample_questions

    if use_agents:
        try:
            with open(STATE_FILE, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "source_paths": paths,
                        "sample_questions": sample_questions,
                        "custom_ontology": custom_ontology,
                    },
                    f,
                    indent=2,
                )
        except Exception:
            pass
    return ingestion_report


mcp_db.bind_ontology_runtime(STATE, engine)


@app.on_event("startup")
def startup_event():
    # Clear stale persisted state on fresh server startup while preserving chat history (DB_PATH) and saved MCP connections.
    if STATE_FILE and os.path.exists(STATE_FILE):
        try:
            os.remove(STATE_FILE)
        except Exception:
            pass
    if STATE["excel_path"] and os.path.exists(STATE["excel_path"]):
        _refresh_state(STATE["excel_path"])
    else:
        print(f"[Startup] Default workbook not found ({STATE['excel_path']}); starting with empty state ready for MCP Database or Upload.")


class AskRequest(BaseModel):
    question: str
    model: Optional[str] = None
    session_id: Optional[str] = "default"


class ChatResetRequest(BaseModel):
    session_id: Optional[str] = "default"


class ModelRequest(BaseModel):
    model: str


class UpdateRequest(BaseModel):
    excel_path: Optional[str] = None
    model_choice: Optional[str] = None
    async_mode: Optional[bool] = False


UPDATE_JOB_LOCK = threading.Lock()
UPDATE_JOB: dict = {
    "status": "idle",
    "job_id": None,
    "stage": "",
    "started_at": None,
    "result": None,
    "error": None,
}


def _state_payload():
    with STATE_LOCK:
        dfs = STATE["dfs"] or {}
        G = STATE["G"]
        src_paths = [p for p in (STATE.get("source_paths") or [STATE["excel_path"]]) if p]
        pending = list(STATE.get("pending_upload_paths") or [])
        live_db = dict(STATE.get("live_db") or {}) if STATE.get("live_db") else None
        custom_ont = STATE.get("custom_ontology")
        sample_qs = list(STATE.get("sample_questions") or [])
    if not dfs and not any(p.startswith("mcp://") or os.path.exists(p) for p in src_paths):
        file_name_label = "None (Upload or Connect DB)"
    else:
        file_name_label = ", ".join(os.path.basename(p) if not p.startswith("mcp://") else p for p in src_paths) or "None"
    return {
        "file_name": file_name_label,
        "pending_file_name": ", ".join(os.path.basename(p) for p in pending) if pending else None,
        "pending_file_names": [os.path.basename(p) for p in pending],
        "llm_model": engine.LLM_MODEL,
        "available_models": list(engine.ALLOWED_MODELS),
        "anthropic_configured": engine.is_anthropic_configured(),
        "openai_configured": engine.is_openai_configured(),
        "embed_model": engine.EMBED_MODEL,
        "tables": (
            live_db["row_counts"]
            if live_db and live_db.get("row_counts")
            else {name: int(len(df)) for name, df in dfs.items()}
        ),
        "kg_nodes": int(G.number_of_nodes()) if G is not None else 0,
        "kg_edges": int(G.number_of_edges()) if G is not None else 0,
        "low_confidence_count": engine.get_ontology_descriptions(dfs, custom_ont)["low_confidence_count"],
        "sample_questions": sample_qs,
        "active_mcp_connections": list(mcp_db._load_saved_connections().keys()),
    }


def _serialize_df_rows(df: pd.DataFrame) -> list[list]:
    rows = []
    for row in df.itertuples(index=False, name=None):
        clean_row = []
        for v in row:
            if v is None or pd.isna(v):
                clean_row.append(None)
                continue
            if hasattr(v, "item"):
                v = v.item()
            if isinstance(v, float) and not math.isfinite(v):
                clean_row.append(None)
            elif hasattr(v, "isoformat"):
                clean_row.append(v.isoformat())
            else:
                clean_row.append(v)
        rows.append(clean_row)
    return rows


@app.get("/")
def index():
    return FileResponse(
        os.path.join(STATIC_DIR, "index.html"),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.get("/api/state")
def get_state():
    return _state_payload()


@app.get("/api/tables")
def list_tables():
    dfs = STATE["dfs"] or {}
    return {
        "tables": [
            {
                "name": name,
                "rows": int(len(df)),
                "columns": [str(c) for c in df.columns],
            }
            for name, df in dfs.items()
        ]
    }


@app.get("/api/table/{table_name}")
def get_table_rows(table_name: str, limit: int = 200):
    with STATE_LOCK:
        dfs = STATE["dfs"] or {}
        if table_name not in dfs:
            raise HTTPException(status_code=404, detail=f"Table '{table_name}' not found.")
        df = dfs[table_name]
        live_info = dict(STATE.get("live_db") or {}) if STATE.get("live_db") else None
        custom_ontology = list(STATE.get("custom_ontology") or [])

    safe_limit = max(1, min(limit, 1000))
    if live_info and live_info.get("integration_id"):
        eng = str(live_info.get("engine") or "").lower()
        total_rows = int((live_info.get("row_counts") or {}).get(table_name, len(df)))
        try:
            q_tbl = f"[{table_name}]" if eng == "mssql" else (f"`{table_name}`" if eng == "mysql" else f'"{table_name}"')
            live_sql = (
                f"SELECT TOP {safe_limit} * FROM {q_tbl}"
                if eng == "mssql"
                else f"SELECT * FROM {q_tbl} FETCH FIRST {safe_limit} ROWS ONLY"
                if eng == "oracle"
                else f"SELECT * FROM {q_tbl} LIMIT {safe_limit}"
            )
            live_df = mcp_db.execute_live_select(live_info["integration_id"], live_sql)
            if live_df is not None:
                df = live_df
        except Exception:
            pass
    else:
        total_rows = int(len(df))
    alias_map = {}
    for item in custom_ontology:
        if item.get("kind") == "table" and str(item.get("id", "")).lower() == table_name.lower():
            alias_map = dict(item.get("column_aliases") or {})
            break

    return {
        "name": table_name,
        "total_rows": total_rows,
        "columns": [alias_map.get(str(c), str(c)) for c in df.columns],
        "rows": _serialize_df_rows(df.head(safe_limit)),
    }


@app.post("/api/model")
def set_model(req: ModelRequest):
    model = req.model.strip()
    if model not in engine.ALLOWED_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported model '{model}'. Allowed: {list(engine.ALLOWED_MODELS)}",
        )
    engine.LLM_MODEL = model
    return {
        "status": "updated",
        "llm_model": engine.LLM_MODEL,
        "state": _state_payload(),
    }


@app.post("/api/ask")
def ask_question(req: AskRequest):
    q = req.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    target_model = None
    if req.model and req.model.strip():
        try:
            target_model = engine.resolve_model_choice(req.model)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    with STATE_LOCK:
        if STATE.get("pending_upload_paths"):
            raise HTTPException(
                status_code=409,
                detail="Uploaded file(s) are pending. Please wait for 'Update Ontology & KG' to finish before asking.",
            )
        records_snap = STATE["records"]
        vectors_snap = STATE["vectors"]
        G_snap = STATE["G"]
        dfs_snap = STATE["dfs"]
        excel_src = str(STATE.get("excel_path") or "")
        live_info = dict(STATE.get("live_db") or {}) if STATE.get("live_db") else None
        has_undo_stack = bool(STATE.get("ontology_undo_stack"))
        custom_ont_snap = [dict(x) for x in (STATE.get("custom_ontology") or [])]

    sid = (req.session_id or "default").strip() or "default"
    chat_context, _, _ = engine.get_compact_chat_context(sid, db_path=engine.DB_PATH)

    is_db_source = excel_src.startswith("mcp://")
    is_ontology_undo = bool(
        has_undo_stack
        and re.search(
            r"\b(remake\s+it(?:\s+back)?|make\s+(?:that|it)\s+back|undo|revert|change\s+(?:that|it)\s+back|restore\s+it|roll\s*back|back\s+to\s+original)\b",
            q,
            re.I,
        )
    )
    if is_ontology_undo:
        with STATE_LOCK:
            if not STATE.get("ontology_undo_stack"):
                raise HTTPException(status_code=409, detail="No ontology change to undo.")
            prev_records, prev_custom_ont = STATE["ontology_undo_stack"].pop()
        new_vectors = engine.embed_texts([r[3] for r in prev_records])
        with STATE_LOCK:
            STATE["records"] = prev_records
            STATE["custom_ontology"] = prev_custom_ont
            STATE["vectors"] = new_vectors
            dfs_for_ont = STATE["dfs"] or {}
            custom_ont_out = STATE.get("custom_ontology")
            state_out = _state_payload()
        undo_msg = "Reverted the previous ontology change (restored previous column names/descriptions; database untouched)."
        undo_steps = [{"step": "Ontology Undo", "detail": "Restored previous ontology snapshot from undo stack."}]
        turn_meta = engine.save_chat_turn_and_maybe_summarize(
            session_id=sid,
            active_file=os.path.basename(excel_src) if excel_src else "",
            question=q,
            answer=undo_msg,
            agentic_details={"mode": "kg", "model": target_model or engine.LLM_MODEL, "agent_steps": undo_steps},
            target_model=target_model or engine.LLM_MODEL,
            db_path=engine.DB_PATH,
        )
        return {
            "question": q,
            "mode": "kg",
            "model": target_model or engine.LLM_MODEL,
            "source_type": "db" if is_db_source else "file",
            "sql": None,
            "columns": [],
            "rows": [],
            "answer": undo_msg,
            "final_answer": undo_msg,
            "agent_steps": undo_steps,
            "verification": None,
            "error": None,
            "ontologyUpdated": True,
            "ontologyOnly": True,
            "session_id": sid,
            "turn_index": turn_meta["turn_index"],
            "state": state_out,
            "ontology": engine.export_ontology_graph(dfs_for_ont, custom_ontology=custom_ont_out),
            "kg": None,
        }

    is_ontology_edit = bool(
        re.search(r"\b(ontology|data\s*sheet|datasheet|description|alias|meaning)\b", q, re.I)
        and re.search(r"\b(rename|update|change|set|add|edit|modify|describe)\b", q, re.I)
    )
    if is_ontology_edit and records_snap:
        try:
            records = list(records_snap)
            dfs_ref = dfs_snap or {}
            table_cards = [
                {
                    "table": r[0],
                    "columns": [str(c) for c in dfs_ref.get(r[0], pd.DataFrame()).columns],
                    "content": r[3],
                }
                for r in records
                if r[1] == "table"
            ]
            sys_p = (
                "You are an Ontology Metadata Editor. The user wants to update column aliases or descriptions "
                "ONLY in the semantic ontology (WITHOUT modifying the underlying database). "
                "Return ONLY valid JSON: "
                "{\"table\": str, \"table_description\": str|null, "
                "\"aliases\": [{\"column\": \"<existing DB column name>\", \"alias\": \"<new ontology alias>\", \"description\": str}], \"summary\": str}. "
                "CRITICAL: 'column' MUST be an existing column from the table's 'columns' list, and 'alias' MUST be the new name."
            )
            usr_p = f"Request: {q}\n\nCurrent Ontology Table Cards:\n{json.dumps(table_cards)[:12000]}"
            edit_plan, edit_usage = engine._call_agent_llm_with_usage(
                sys_p, usr_p, model=target_model or engine.LLM_MODEL, num_predict=500
            )
            target_tbl = str(edit_plan.get("table") or "").strip()
            aliases = edit_plan.get("aliases") or []
            new_desc = edit_plan.get("table_description")
            updated_flag = False

            # Resolve exact table name (fallback to matching any table name mentioned in q or target_tbl)
            table_names_avail = [r[0] for r in records if r[1] == "table"]
            matched_tbl = next((t for t in table_names_avail if t.lower() == target_tbl.lower()), None)
            if not matched_tbl:
                matched_tbl = next(
                    (t for t in sorted(table_names_avail, key=len, reverse=True) if re.search(rf"\b{re.escape(t)}\b", f"{target_tbl} {q}", re.I)),
                    None,
                )
            if matched_tbl:
                target_tbl = matched_tbl

            # Resolve exact DB column casing (and auto-correct if LLM swapped column/alias)
            real_cols = list(dfs_ref[target_tbl].columns) if target_tbl in dfs_ref else []
            if not real_cols:
                for tname, tdf in dfs_ref.items():
                    if tname.lower() == target_tbl.lower():
                        target_tbl = tname
                        real_cols = list(tdf.columns)
                        break
            real_cols_low = {str(c).lower(): str(c) for c in real_cols}

            # Existing aliases on this table (so renaming an alias back to original or another name works)
            existing_aliases_tbl = {}
            for item in custom_ont_snap:
                if item.get("kind") == "table" and str(item.get("id", "")).lower() == target_tbl.lower():
                    existing_aliases_tbl = dict(item.get("column_aliases") or {})
                    break
            alias_to_real = {str(v).lower(): str(k) for k, v in existing_aliases_tbl.items()}

            # Deterministic override if user explicitly wrote "rename [column] X to Y"
            m_ren = re.search(r"\brename\s+(?:the\s+)?(?:column\s+)?([a-zA-Z0-9_]+)\s+to\s+([a-zA-Z0-9_]+)", q, re.I)
            if m_ren:
                src_low = m_ren.group(1).lower()
                dst_raw = m_ren.group(2)
                if src_low in alias_to_real:
                    aliases = [{"column": alias_to_real[src_low], "alias": dst_raw, "description": ""}]
                elif src_low in real_cols_low:
                    aliases = [{"column": real_cols_low[src_low], "alias": dst_raw, "description": ""}]

            alias_notes = []
            alias_map = {}
            for a in aliases:
                if isinstance(a, dict) and a.get("column") and a.get("alias"):
                    c_raw = str(a["column"]).strip()
                    al_raw = str(a["alias"]).strip()
                    if c_raw.lower() in alias_to_real:
                        c_exact = alias_to_real[c_raw.lower()]
                        al_exact = al_raw
                    elif c_raw.lower() in real_cols_low:
                        c_exact = real_cols_low[c_raw.lower()]
                        al_exact = al_raw
                    elif al_raw.lower() in real_cols_low:
                        c_exact = real_cols_low[al_raw.lower()]
                        al_exact = c_raw
                    else:
                        c_exact, al_exact = c_raw, al_raw
                    desc_part = f" ({a['description']})" if a.get("description") else ""
                    alias_notes.append(f"{c_exact} -> {al_exact}{desc_part}")
                    alias_map[c_exact] = al_exact

            for idx, r in enumerate(records):
                if r[1] == "table" and r[0].lower() == target_tbl.lower():
                    content = r[3]
                    if new_desc:
                        cols_idx = content.find("Columns:")
                        cols_tail = content[cols_idx:] if cols_idx != -1 else ""
                        content = f"Table: {r[0]}. {new_desc} {cols_tail}".strip()
                    if alias_notes:
                        content = f"{content} Semantic Aliases: {'; '.join(alias_notes)}."
                    records[idx] = (r[0], r[1], r[2], content)
                    updated_flag = True
                    break

            state_out = None
            dfs_for_ont = {}
            custom_ont_out = None
            if updated_flag:
                new_vectors = engine.embed_texts([r[3] for r in records])
                with STATE_LOCK:
                    STATE.setdefault("ontology_undo_stack", []).append(
                        (
                            list(STATE["records"] or []),
                            [dict(x) for x in (STATE.get("custom_ontology") or [])],
                        )
                    )
                    STATE["records"] = records
                    if STATE.get("custom_ontology") is None:
                        STATE["custom_ontology"] = []
                    matched_item = None
                    for item in STATE["custom_ontology"]:
                        if item.get("kind") == "table" and str(item.get("id", "")).lower() == target_tbl.lower():
                            matched_item = item
                            break
                    updated_content = next((r[3] for r in records if r[1] == "table" and r[0].lower() == target_tbl.lower()), "")
                    if matched_item is None:
                        matched_item = {"id": target_tbl, "kind": "table", "label": target_tbl, "content": updated_content}
                        STATE["custom_ontology"].append(matched_item)
                    else:
                        matched_item["content"] = updated_content
                    if alias_map:
                        existing_aliases = dict(matched_item.get("column_aliases") or {})
                        existing_aliases.update(alias_map)
                        matched_item["column_aliases"] = existing_aliases
                    STATE["vectors"] = new_vectors
                    dfs_for_ont = STATE["dfs"] or {}
                    custom_ont_out = STATE.get("custom_ontology")
                    state_out = _state_payload()

            summary_msg = (
                (str(edit_plan.get("summary") or "").strip() or f"Updated ontology metadata for '{target_tbl}' (database was NOT modified).")
                if updated_flag
                else f"Could not find table '{target_tbl}' in the current ontology."
            )
            ont_steps = [
                {"step": "Ontology-Only Update", "detail": f"Updated ontology card for '{target_tbl}' without modifying the database."},
            ]
            ont_model = edit_usage.get("model") or target_model or engine.LLM_MODEL
            turn_meta = engine.save_chat_turn_and_maybe_summarize(
                session_id=sid,
                active_file=os.path.basename(excel_src) if excel_src else "",
                question=q,
                answer=summary_msg,
                agentic_details={"mode": "kg", "model": ont_model, "agent_steps": ont_steps},
                target_model=ont_model,
                db_path=engine.DB_PATH,
            )
            return {
                "question": q,
                "mode": "kg",
                "model": ont_model,
                "source_type": "db" if is_db_source else "file",
                "sql": None,
                "columns": [],
                "rows": [],
                "answer": summary_msg,
                "final_answer": summary_msg,
                "agent_steps": ont_steps,
                "verification": None,
                "error": None,
                "ontologyUpdated": updated_flag,
                "ontologyOnly": True,
                "session_id": sid,
                "turn_index": turn_meta["turn_index"],
                "state": state_out,
                "ontology": engine.export_ontology_graph(dfs_for_ont, custom_ontology=custom_ont_out) if updated_flag else None,
                "kg": None,
            }
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    is_dba_mutation = bool(
        is_db_source
        and re.search(
            r"\b(rename\s+(?:the\s+)?(?:column|table|schema|index)|alter\s+table|add\s+(?:a\s+)?column|drop\s+(?:the\s+)?(?:column|table)|change\s+column|modify\s+column|update\s+\S+\s+set|insert\s+into|delete\s+from|truncate\s+table|create\s+table)\b",
            q,
            re.I,
        )
    )
    if is_dba_mutation:
        integ_id = excel_src.split("mcp://", 1)[1]
        saved_conn = mcp_db._load_saved_connections().get(integ_id)
        if not saved_conn:
            raise HTTPException(status_code=400, detail=f"Saved connection '{integ_id}' not found.")
        try:
            text, has_mutation, executed_stmts = mcp_db._execute_sql_for_integration_with_meta(
                saved_conn, q, [], model_choice=target_model
            )
            ont_res = None
            if has_mutation:
                ont_res = mcp_db.build_ontology_from_connected_db(integ_id, model_choice=target_model)
            dba_sql = ";\n".join(executed_stmts) if executed_stmts else None
            dba_steps = [
                {"step": "MCP DBA Execution", "detail": f"Executed {len(executed_stmts)} statement(s) on {saved_conn.get('engine')}."},
                {"step": "Ontology & KG Sync", "detail": "Rebuilt Ontology & Knowledge Graph from updated DB." if has_mutation else "No schema/data mutation."},
            ]
            dba_model = target_model or engine.LLM_MODEL
            turn_meta = engine.save_chat_turn_and_maybe_summarize(
                session_id=sid,
                active_file=os.path.basename(excel_src) if excel_src else "",
                question=q,
                answer=text,
                agentic_details={
                    "mode": "sql",
                    "model": dba_model,
                    "sql": dba_sql,
                    "agent_steps": dba_steps,
                },
                target_model=dba_model,
                db_path=engine.DB_PATH,
            )
            return {
                "question": q,
                "mode": "sql",
                "model": dba_model,
                "source_type": "db",
                "db_engine": saved_conn.get("engine") or "postgresql",
                "sql": dba_sql,
                "columns": [],
                "rows": [],
                "answer": text,
                "final_answer": text,
                "agent_steps": dba_steps,
                "verification": None,
                "error": None,
                "ontologyUpdated": has_mutation,
                "session_id": sid,
                "turn_index": turn_meta["turn_index"],
                "summarized": turn_meta.get("summarized", False),
                "state": _state_payload() if has_mutation else None,
                "ontology": ont_res.get("ontology") if ont_res else None,
                "kg": ont_res.get("kg") if ont_res else None,
                "ingestion_report": ont_res.get("ingestion_report") if ont_res else None,
            }
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    live_sql_fn = (
        (lambda sql: mcp_db.execute_live_select(live_info["integration_id"], sql))
        if live_info and live_info.get("integration_id")
        else None
    )
    db_dialect = (live_info.get("engine") if live_info else None) or "sqlite"

    try:
        res = engine.ask(
            q,
            records_snap,
            vectors_snap,
            G_snap,
            db_path=engine.DB_PATH,
            verbose=False,
            model=target_model,
            dfs=dfs_snap,
            chat_context=chat_context,
            live_sql_fn=live_sql_fn,
            db_dialect=db_dialect,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    columns = []
    rows = []
    if res.get("df") is not None:
        df = res["df"]
        columns = [str(c) for c in df.columns]
        rows = _serialize_df_rows(df)

    is_db_source = excel_src.startswith("mcp://")
    db_engine = None
    if is_db_source:
        integ_id = excel_src.split("mcp://", 1)[1]
        saved_conn = mcp_db._load_saved_connections().get(integ_id, {})
        db_engine = saved_conn.get("engine") or "postgresql"

    payload = {
        "question": res["question"],
        "mode": res["mode"],
        "model": res.get("model", engine.LLM_MODEL),
        "source_type": "db" if is_db_source else "file",
        "db_engine": db_engine,
        "sql": res["sql"],
        "columns": columns,
        "rows": rows,
        "answer": res["answer"],
        "final_answer": res.get("final_answer", ""),
        "agent_steps": res.get("agent_steps", []),
        "verification": res.get("verification"),
        "followup_questions": res.get("followup_questions", []),
        "token_usage": res.get("token_usage"),
        "sample_context": res.get("sample_context", {}),
        "error": res.get("error"),
        "retrieved_ontology": res.get("retrieved_ontology", []),
        "relevant_ontology_ids": res.get("relevant_ontology_ids", []),
        "retrieved_notes": res.get("retrieved_notes", []),
        "kg_facts": res.get("kg_facts", []),
        "highlighted_nodes": res.get("highlighted_nodes", []),
    }

    turn_meta = engine.save_chat_turn_and_maybe_summarize(
        session_id=sid,
        active_file=os.path.basename(excel_src) if excel_src else "",
        question=q,
        answer=payload["final_answer"],
        agentic_details={
            "mode": payload["mode"],
            "model": payload["model"],
            "sql": payload["sql"],
            "columns": payload["columns"],
            "rows": payload["rows"],
            "agent_steps": payload["agent_steps"],
            "verification": payload["verification"],
            "token_usage": payload["token_usage"],
            "sample_context": payload["sample_context"],
            "retrieved_ontology": payload["retrieved_ontology"],
            "relevant_ontology_ids": payload["relevant_ontology_ids"],
            "retrieved_notes": payload["retrieved_notes"],
            "kg_facts": payload["kg_facts"],
            "highlighted_nodes": payload["highlighted_nodes"],
        },
        target_model=payload["model"],
        db_path=engine.DB_PATH,
    )
    payload["session_id"] = sid
    payload["turn_index"] = turn_meta["turn_index"]
    payload["summarized"] = turn_meta["summarized"]
    return payload


@app.get("/api/chat/history")
def api_chat_history(session_id: str = "default"):
    return engine.get_chat_history(session_id, db_path=engine.DB_PATH)


@app.post("/api/chat/reset")
def api_chat_reset(req: Optional[ChatResetRequest] = None):
    sid = (req.session_id if req and req.session_id else "default").strip() or "default"
    engine.reset_chat_session(sid, db_path=engine.DB_PATH)
    return {"status": "reset", "session_id": sid}


@app.get("/api/graph/ontology")
def get_ontology_graph():
    return engine.export_ontology_graph(
        STATE["dfs"] or {},
        custom_ontology=STATE.get("custom_ontology"),
        G=STATE.get("G"),
    )


class DescriptionUpdateItem(BaseModel):
    table: str
    column: str
    full_form: Optional[str] = None
    meaning: Optional[str] = None
    description: Optional[str] = None


class DescriptionUpdateRequest(BaseModel):
    updates: list[DescriptionUpdateItem]


@app.get("/api/ontology/descriptions")
def get_descriptions():
    return engine.get_ontology_descriptions(STATE["dfs"] or {}, STATE.get("custom_ontology"))


@app.post("/api/ontology/descriptions")
def update_descriptions(req: DescriptionUpdateRequest):
    dfs = STATE["dfs"] or {}
    for u in req.updates:
        if u.table not in dfs:
            raise HTTPException(status_code=404, detail=f"Table '{u.table}' not found.")
        if u.column not in dfs[u.table].columns:
            raise HTTPException(status_code=400, detail=f"Column '{u.column}' not found in '{u.table}'.")

    custom_ont, records, vectors, updated_count = engine.apply_ontology_description_updates(
        [u.model_dump() if hasattr(u, "model_dump") else u.dict() for u in req.updates],
        dfs,
        STATE.get("custom_ontology"),
        STATE.get("G"),
        STATE.get("records"),
        STATE.get("vectors"),
        llm_model=engine.LLM_MODEL,
    )
    STATE["custom_ontology"] = custom_ont
    STATE["records"] = records
    STATE["vectors"] = vectors

    try:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "source_paths": STATE.get("source_paths") or [STATE["excel_path"]],
                    "sample_questions": STATE.get("sample_questions") or [],
                    "custom_ontology": custom_ont,
                },
                f,
                indent=2,
            )
    except Exception:
        pass

    desc_payload = engine.get_ontology_descriptions(dfs, custom_ont)
    return {
        "status": "updated",
        "updated_count": updated_count,
        "low_confidence_count": desc_payload["low_confidence_count"],
        "items": desc_payload["items"],
    }


@app.get("/api/graph/kg")
def get_kg_graph():
    if STATE["G"] is None:
        return {"nodes": [], "links": []}
    return engine.export_kg_graph(STATE["G"])


@app.post("/api/upload")
async def upload_excel(
    files: Optional[list[UploadFile]] = File(None),
    file: Optional[UploadFile] = File(None),
    model_choice: Optional[str] = Form(None),
):
    incoming = list(files or []) + ([file] if file else [])
    if not incoming:
        raise HTTPException(status_code=400, detail="No files provided.")

    resolved_mc = None
    if model_choice and model_choice.strip():
        try:
            resolved_mc = engine.resolve_model_choice(model_choice)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    saved_paths = []
    saved_names = []
    for f in incoming:
        if not f.filename or not f.filename.lower().endswith(
            (".xlsx", ".xls", ".csv", ".json", ".txt", ".xml", ".md", ".markdown")
        ):
            raise HTTPException(
                status_code=400,
                detail="Supported formats: .xlsx, .xls, .csv, .json, .txt, .xml, .md, .markdown",
            )
        safe_name = os.path.basename(f.filename)
        dest_path = os.path.join(UPLOAD_DIR, safe_name)
        with open(dest_path, "wb") as out:
            shutil.copyfileobj(f.file, out)
        saved_paths.append(dest_path)
        saved_names.append(safe_name)

    STATE["pending_upload_paths"] = saved_paths
    STATE["pending_model_choice"] = resolved_mc
    joined_names = ", ".join(saved_names)
    return {
        "status": "uploaded",
        "pending_file_name": joined_names,
        "pending_file_names": saved_names,
        "model_choice": resolved_mc,
        "message": f"Uploaded '{joined_names}'. Click 'Update Ontology & KG' to process and rebuild.",
    }


@app.get("/api/update/status")
def get_update_status():
    with UPDATE_JOB_LOCK:
        return dict(UPDATE_JOB)


@app.post("/api/update")
def update_ontology_and_kg(req: Optional[UpdateRequest] = None):
    if req and req.excel_path:
        target_paths = [req.excel_path]
    elif STATE.get("pending_upload_paths"):
        target_paths = list(STATE["pending_upload_paths"])
    else:
        target_paths = list(STATE.get("source_paths") or [STATE["excel_path"]])

    raw_mc = (req.model_choice if req and req.model_choice else None) or STATE.get("pending_model_choice")
    resolved_mc = None
    if raw_mc:
        try:
            resolved_mc = engine.resolve_model_choice(raw_mc)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    def _run_update_sync():
        ingestion_report = _refresh_state(target_paths, use_agents=True, model_choice=resolved_mc)
        with STATE_LOCK:
            STATE["pending_upload_paths"] = []
            STATE["pending_model_choice"] = None
            return {
                "status": "updated",
                "state": _state_payload(),
                "ontology": engine.export_ontology_graph(
                    STATE["dfs"], custom_ontology=STATE.get("custom_ontology"), G=STATE.get("G")
                ),
                "kg": engine.export_kg_graph(STATE["G"]),
                "ingestion_report": ingestion_report,
            }

    if req and req.async_mode:
        with UPDATE_JOB_LOCK:
            if UPDATE_JOB.get("status") == "running":
                return {"status": "running", "job_id": UPDATE_JOB.get("job_id")}
            job_id = str(int(time.time() * 1000))
            UPDATE_JOB.update({
                "status": "running",
                "job_id": job_id,
                "stage": "Running Schema Profiler, Ontology Builder, KG Builder & 3 Parallel Description Sub-Agents...",
                "started_at": time.time(),
                "result": None,
                "error": None,
            })

        def _bg_worker():
            try:
                payload = _run_update_sync()
                with UPDATE_JOB_LOCK:
                    UPDATE_JOB["status"] = "done"
                    UPDATE_JOB["stage"] = "Completed"
                    UPDATE_JOB["result"] = payload
            except Exception as exc:
                with UPDATE_JOB_LOCK:
                    UPDATE_JOB["status"] = "error"
                    UPDATE_JOB["stage"] = "Failed"
                    UPDATE_JOB["error"] = str(exc)

        threading.Thread(target=_bg_worker, daemon=True).start()
        return {"status": "accepted", "job_id": job_id}

    try:
        return _run_update_sync()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


class McpDbChatRequest(BaseModel):
    message: str
    draftId: Optional[str] = None
    draftConnection: Optional[dict] = None
    connectedIntegrationId: Optional[str] = None
    history: Optional[list[dict]] = None
    model_choice: Optional[str] = None


class McpDbOntologyRequest(BaseModel):
    integrationId: str
    tableNames: Optional[list[str]] = None
    model_choice: Optional[str] = None


@app.get("/api/mcp")
def mcp_discovery():
    return {
        "protocolVersion": "2024-11-05",
        "serverInfo": {"name": "Ontology-Embedded-MCP-Server", "version": "1.0.0"},
        "tools": EMBEDDED_MCP_SERVER.list_tools(),
    }


@app.post("/api/mcp")
async def mcp_rpc_endpoint(request: Request):
    payload = await request.json()
    auth = request.headers.get("authorization") or request.headers.get("Authorization")
    return EMBEDDED_MCP_SERVER.handle_jsonrpc(payload, auth)


@app.get("/api/mcp/db/catalog")
def get_mcp_db_catalog():
    return {
        "databases": mcp_db.SUPPORTED_MCP_DATABASES,
        "greeting": mcp_db.get_available_mcp_databases_prompt(),
    }


@app.post("/api/mcp/db/chat")
def mcp_db_chat(req: McpDbChatRequest):
    try:
        return mcp_db.handle_nlp_db_turn(
            message=req.message,
            draft_id=req.draftId,
            draft_connection=req.draftConnection,
            connected_integration_id=req.connectedIntegrationId,
            history=req.history,
            model_choice=req.model_choice,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


class McpDbSyncRequest(BaseModel):
    model_choice: Optional[str] = None


@app.get("/api/mcp/db/drift")
def mcp_db_drift():
    with STATE_LOCK:
        live_info = dict(STATE.get("live_db") or {}) if STATE.get("live_db") else None
        dfs_snap = dict(STATE.get("dfs") or {})
    if not live_info or not live_info.get("integration_id"):
        return {
            "connected": False,
            "has_drift": False,
            "total_changes": 0,
            "added_tables": [],
            "dropped_tables": [],
            "modified_tables": {},
            "drifted_table_ids": [],
        }
    try:
        return mcp_db.detect_schema_drift(
            live_info["integration_id"],
            dfs_snap,
            live_info.get("row_counts"),
            live_info.get("pg_stats"),
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/mcp/db/sync")
def mcp_db_sync(req: Optional[McpDbSyncRequest] = None):
    with STATE_LOCK:
        live_info = dict(STATE.get("live_db") or {}) if STATE.get("live_db") else None
        state_snap = {
            "dfs": dict(STATE.get("dfs") or {}),
            "live_db": live_info,
            "records": list(STATE.get("records") or []) if STATE.get("records") is not None else None,
            "vectors": STATE.get("vectors"),
            "G": STATE.get("G"),
            "custom_ontology": [dict(x) for x in (STATE.get("custom_ontology") or [])] if STATE.get("custom_ontology") is not None else None,
        }
    if not live_info or not live_info.get("integration_id"):
        raise HTTPException(status_code=400, detail="No active live MCP database connection.")
    try:
        mc = req.model_choice if req and req.model_choice else None
        prev_vectors = state_snap["vectors"]
        result = mcp_db.sync_ontology_incremental(
            live_info["integration_id"],
            state_snap,
            model_choice=mc,
        )
        with STATE_LOCK:
            if state_snap.get("vectors") is not prev_vectors:
                for k in ("dfs", "records", "vectors", "G", "custom_ontology", "live_db"):
                    STATE[k] = state_snap[k]
            result["state"] = _state_payload()
        result["drift"] = {
            "connected": True,
            "has_drift": False,
            "total_changes": 0,
            "added_tables": [],
            "dropped_tables": [],
            "modified_tables": {},
            "drifted_table_ids": [],
        }
        return result
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/mcp/db/ontology/stream")
def mcp_db_build_ontology_stream(req: McpDbOntologyRequest):
    q: queue.Queue = queue.Queue()

    def _worker():
        try:
            result = mcp_db.build_ontology_from_connected_db(
                req.integrationId,
                table_names=req.tableNames,
                model_choice=req.model_choice,
                progress_cb=lambda msg: q.put({"type": "progress", "message": msg}),
            )
            with STATE_LOCK:
                result["state"] = _state_payload()
            q.put({"type": "done", "result": result})
        except Exception as exc:
            q.put({"type": "error", "detail": str(exc)})
        finally:
            q.put(None)

    threading.Thread(target=_worker, daemon=True).start()

    def _event_gen():
        while True:
            item = q.get()
            if item is None:
                break
            yield json.dumps(item) + "\n"

    return StreamingResponse(_event_gen(), media_type="application/x-ndjson")


@app.post("/api/mcp/db/ontology")
def mcp_db_build_ontology(req: McpDbOntologyRequest):
    try:
        manager = McpClientManager.get_instance(EMBEDDED_MCP_SERVER)
        if not any(t["serverId"] == req.integrationId for t in manager.list_all_available_tools()):
            manager.register_server(
                req.integrationId,
                f"DB MCP ({req.integrationId})",
                "/api/mcp",
                get_internal_mcp_auth_header(),
            )
        res = manager.execute_tool(
            req.integrationId,
            "mcp_db_build_ontology",
            {"integrationId": req.integrationId, "tableNames": req.tableNames, "modelChoice": req.model_choice},
        )
        text = "\n".join(c.get("text", "") for c in res.get("content", []))
        if res.get("isError"):
            raise RuntimeError(text)
        import json as _json
        result = _json.loads(text)
        result["state"] = _state_payload()
        return result
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
