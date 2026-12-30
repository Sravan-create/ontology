import os
import math
import time
import json
import shutil
import sqlite3
import threading
import importlib.util
from typing import Optional
import pandas as pd
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Request
from fastapi.responses import FileResponse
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
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            saved_paths = [p for p in saved.get("source_paths", []) if os.path.exists(p)]
            if saved_paths:
                _refresh_state(
                    saved_paths,
                    use_agents=False,
                    saved_custom_ontology=saved.get("custom_ontology"),
                    saved_sample_questions=saved.get("sample_questions"),
                )
                return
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
    dfs = STATE["dfs"] or {}
    G = STATE["G"]
    src_paths = STATE.get("source_paths") or [STATE["excel_path"]]
    pending = STATE.get("pending_upload_paths") or []
    return {
        "file_name": ", ".join(os.path.basename(p) for p in src_paths),
        "pending_file_name": ", ".join(os.path.basename(p) for p in pending) if pending else None,
        "pending_file_names": [os.path.basename(p) for p in pending],
        "llm_model": engine.LLM_MODEL,
        "available_models": list(engine.ALLOWED_MODELS),
        "anthropic_configured": engine.is_anthropic_configured(),
        "openai_configured": engine.is_openai_configured(),
        "embed_model": engine.EMBED_MODEL,
        "tables": {name: int(len(df)) for name, df in dfs.items()},
        "kg_nodes": int(G.number_of_nodes()) if G is not None else 0,
        "kg_edges": int(G.number_of_edges()) if G is not None else 0,
        "low_confidence_count": engine.get_ontology_descriptions(dfs, STATE.get("custom_ontology"))["low_confidence_count"],
        "sample_questions": STATE["sample_questions"],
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
    safe_limit = max(1, min(limit, 1000))
    with STATE_LOCK:
        dfs = STATE["dfs"] or {}
        if table_name in dfs:
            df = dfs[table_name]
            return {
                "name": table_name,
                "total_rows": int(len(df)),
                "columns": [str(c) for c in df.columns],
                "rows": _serialize_df_rows(df.head(safe_limit)),
            }

    # Validated sqlite_master fallback when STATE["dfs"] was refreshed/reloaded
    try:
        conn = sqlite3.connect(engine.DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name = ?", (table_name,))
        row = cur.fetchone()
        if not row:
            conn.close()
            raise HTTPException(status_code=404, detail=f"Table '{table_name}' not found.")
        df = pd.read_sql_query(f'SELECT * FROM "{table_name}" LIMIT ?', conn, params=(safe_limit,))
        total_rows = int(conn.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()[0])
        conn.close()
        return {
            "name": table_name,
            "total_rows": total_rows,
            "columns": [str(c) for c in df.columns],
            "rows": _serialize_df_rows(df),
        }
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=404, detail=f"Table '{table_name}' not found.")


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

    sid = (req.session_id or "default").strip() or "default"
    chat_context, _, _ = engine.get_compact_chat_context(sid, db_path=engine.DB_PATH)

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


class McpDbOntologyRequest(BaseModel):
    integrationId: str
    tableNames: Optional[list[str]] = None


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
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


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
            {"integrationId": req.integrationId, "tableNames": req.tableNames},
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
