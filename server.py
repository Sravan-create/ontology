import os
import shutil
import importlib.util
from typing import Optional
import pandas as pd
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from mcp_db_server import EMBEDDED_MCP_SERVER, McpClientManager, get_internal_mcp_auth_header
import nlp_db_onboarding as mcp_db

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
STATIC_DIR = os.path.join(BASE_DIR, "static")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

# Import core engine from "demo file.py"
_spec = importlib.util.spec_from_file_location("demo_engine", os.path.join(BASE_DIR, "demo file.py"))
engine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(engine)

app = FastAPI(title="Flight Ops Ontology & Knowledge Graph Studio")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# In-memory application state
STATE = {
    "excel_path": engine.DEFAULT_EXCEL_PATH,
    "pending_upload_path": None,
    "dfs": None,
    "records": None,
    "vectors": None,
    "G": None,
    "custom_ontology": None,
    "sample_questions": [],
}


def _refresh_state(excel_path: str, use_agents: bool = False):
    ingestion_report = None
    custom_ontology = None
    if use_agents:
        dfs, records, vectors, G, custom_ontology, ingestion_report = engine.load_workbook_with_agents(
            excel_path, engine.DB_PATH
        )
    else:
        dfs, records, vectors = engine.load_workbook(excel_path, engine.DB_PATH)
        G = engine.build_kg(dfs)

    sample_questions = []
    try:
        xls = pd.ExcelFile(excel_path)
        if "eval_questions" in xls.sheet_names:
            qdf = pd.read_excel(xls, sheet_name="eval_questions", na_filter=False)
            for _, row in qdf.iterrows():
                sample_questions.append({
                    "q_id": str(row.get("q_id", "")),
                    "question": str(row.get("question", "")),
                    "trap": str(row.get("trap_tested", "")),
                })
    except Exception:
        pass

    STATE["excel_path"] = excel_path
    STATE["dfs"] = dfs
    STATE["records"] = records
    STATE["vectors"] = vectors
    STATE["G"] = G
    STATE["custom_ontology"] = custom_ontology
    STATE["sample_questions"] = sample_questions
    return ingestion_report


mcp_db.bind_ontology_runtime(STATE, engine)


@app.on_event("startup")
def startup_event():
    if STATE["excel_path"] and os.path.exists(STATE["excel_path"]):
        _refresh_state(STATE["excel_path"])
    else:
        print(f"[Startup] Default workbook not found ({STATE['excel_path']}); starting with empty state ready for MCP Database or Upload.")


class AskRequest(BaseModel):
    question: str
    model: Optional[str] = None


class ModelRequest(BaseModel):
    model: str


class UpdateRequest(BaseModel):
    excel_path: Optional[str] = None


def _state_payload():
    dfs = STATE["dfs"] or {}
    G = STATE["G"]
    return {
        "file_name": os.path.basename(STATE["excel_path"]),
        "pending_file_name": os.path.basename(STATE["pending_upload_path"]) if STATE["pending_upload_path"] else None,
        "llm_model": engine.LLM_MODEL,
        "available_models": list(engine.ALLOWED_MODELS),
        "openai_configured": engine.is_openai_configured(),
        "embed_model": engine.EMBED_MODEL,
        "tables": {name: int(len(df)) for name, df in dfs.items()},
        "kg_nodes": int(G.number_of_nodes()) if G is not None else 0,
        "kg_edges": int(G.number_of_edges()) if G is not None else 0,
        "sample_questions": STATE["sample_questions"],
    }


def _serialize_df_rows(df: pd.DataFrame) -> list[list]:
    return [
        [None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in row]
        for row in df.itertuples(index=False, name=None)
    ]


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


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
    dfs = STATE["dfs"] or {}
    if table_name not in dfs:
        raise HTTPException(status_code=404, detail=f"Table '{table_name}' not found.")
    df = dfs[table_name]
    safe_limit = max(1, min(limit, 1000))
    return {
        "name": table_name,
        "total_rows": int(len(df)),
        "columns": [str(c) for c in df.columns],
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

    target_model = req.model.strip() if req.model else None
    if target_model and target_model not in engine.ALLOWED_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported model '{target_model}'. Allowed: {list(engine.ALLOWED_MODELS)}",
        )

    res = engine.ask(
        q,
        STATE["records"],
        STATE["vectors"],
        STATE["G"],
        db_path=engine.DB_PATH,
        verbose=False,
        model=target_model,
    )

    columns = []
    rows = []
    if res.get("df") is not None:
        df = res["df"]
        columns = [str(c) for c in df.columns]
        rows = _serialize_df_rows(df)

    return {
        "question": res["question"],
        "mode": res["mode"],
        "model": res.get("model", engine.LLM_MODEL),
        "sql": res["sql"],
        "columns": columns,
        "rows": rows,
        "answer": res["answer"],
        "final_answer": res.get("final_answer", ""),
        "agent_steps": res.get("agent_steps", []),
        "verification": res.get("verification"),
        "error": res.get("error"),
        "retrieved_ontology": res.get("retrieved_ontology", []),
        "relevant_ontology_ids": res.get("relevant_ontology_ids", []),
        "retrieved_notes": res.get("retrieved_notes", []),
        "kg_facts": res.get("kg_facts", []),
        "highlighted_nodes": res.get("highlighted_nodes", []),
    }


@app.get("/api/graph/ontology")
def get_ontology_graph():
    return engine.export_ontology_graph(STATE["dfs"] or {}, custom_ontology=STATE.get("custom_ontology"))


@app.get("/api/graph/kg")
def get_kg_graph():
    if STATE["G"] is None:
        return {"nodes": [], "links": []}
    return engine.export_kg_graph(STATE["G"])


@app.post("/api/upload")
async def upload_excel(file: UploadFile = File(...)):
    if not file.filename.lower().endswith((".xlsx", ".xls")):
        raise HTTPException(status_code=400, detail="Please upload an Excel file (.xlsx or .xls).")

    safe_name = os.path.basename(file.filename)
    dest_path = os.path.join(UPLOAD_DIR, safe_name)
    with open(dest_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    STATE["pending_upload_path"] = dest_path
    return {
        "status": "uploaded",
        "pending_file_name": safe_name,
        "message": f"Uploaded '{safe_name}'. Click 'Update Ontology & KG' to process and rebuild.",
    }


@app.post("/api/update")
def update_ontology_and_kg(req: Optional[UpdateRequest] = None):
    target_path = (
        (req.excel_path if req and req.excel_path else None)
        or STATE["pending_upload_path"]
        or STATE["excel_path"]
    )
    if not os.path.exists(target_path):
        raise HTTPException(status_code=404, detail=f"Workbook not found: {target_path}")

    ingestion_report = _refresh_state(target_path, use_agents=True)
    STATE["pending_upload_path"] = None
    return {
        "status": "updated",
        "state": _state_payload(),
        "ontology": engine.export_ontology_graph(STATE["dfs"], custom_ontology=STATE.get("custom_ontology")),
        "kg": engine.export_kg_graph(STATE["G"]),
        "ingestion_report": ingestion_report,
    }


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
