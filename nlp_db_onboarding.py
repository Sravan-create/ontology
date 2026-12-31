"""
NLP-driven MCP Database Onboarding, Permission Discovery, Unified DBA Operations,
and Automatic Ontology & Knowledge Graph Generation for Ontology Studio.
"""

import json
import os
import re
import time
import uuid
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, unquote, urlparse

import pandas as pd

from mcp_db_server import (
    EMBEDDED_MCP_SERVER,
    McpClientManager,
    McpToolDef,
    get_internal_mcp_auth_header,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONNECTIONS_FILE = os.path.join(BASE_DIR, "mcp_db_connections.json")

SUPPORTED_MCP_DATABASES: list[dict[str, Any]] = [
    {
        "id": "postgresql",
        "name": "PostgreSQL",
        "shortLabel": "Postgres",
        "defaultPort": 5432,
        "requiredFields": ["host", "database", "username", "password"],
        "examplePrompt": "Connect to PostgreSQL at localhost port 5432 database postgres as user postgres with password ...",
    },
    {
        "id": "mssql",
        "name": "Microsoft SQL Server",
        "shortLabel": "MSSQL",
        "defaultPort": 1433,
        "requiredFields": ["host", "database", "username", "password"],
        "examplePrompt": "Connect to MSSQL at localhost port 1433 database master as user sa with password ...",
    },
    {
        "id": "mysql",
        "name": "MySQL / MariaDB",
        "shortLabel": "MySQL",
        "defaultPort": 3306,
        "requiredFields": ["host", "database", "username", "password"],
        "examplePrompt": "Connect to MySQL at localhost port 3306 database orders_db as user root with password ...",
    },
    {
        "id": "oracle",
        "name": "Oracle Database",
        "shortLabel": "Oracle",
        "defaultPort": 1521,
        "requiredFields": ["host", "database", "username", "password"],
        "examplePrompt": "Connect to Oracle at localhost port 1521 database ORCLPDB1 as user system with password ...",
    },
    # Future database integrations:
    # mongodb, snowflake, bigquery, sqlite
]

_DRAFTS: dict[str, tuple[dict[str, Any], float]] = {}
_DRAFT_TTL_SEC = 15 * 60
_STATE_REF: Optional[dict[str, Any]] = None
_ENGINE_REF: Any = None


def bind_ontology_runtime(state_ref: dict[str, Any], engine_mod: Any) -> None:
    """Bind server.py STATE and demo_engine so MCP tools can rebuild Ontology & KG."""
    global _STATE_REF, _ENGINE_REF
    _STATE_REF = state_ref
    _ENGINE_REF = engine_mod


def get_available_mcp_databases_prompt() -> str:
    lines = [
        f"{i + 1}. **{d['name']}** (`{d['shortLabel']}`)"
        for i, d in enumerate(SUPPORTED_MCP_DATABASES)
    ]
    return (
        "Here are the available databases you can connect via MCP:\n"
        + "\n".join(lines)
        + "\n\nWhich database would you like to connect? Describe your connection details in natural language, "
        + "perform DBA operations, and click **Build Ontology & KG** to generate an ontology from your database."
    )


def mask_sensitive_input(raw: str) -> str:
    if not raw:
        return ""
    masked = re.sub(r"([a-zA-Z+]+://[^:\s/@]+:)([^@\s]+)(@)", r"\1••••••\3", raw)
    masked = re.sub(
        r"\b(password|passwd|pwd|secret|token|auth\s*header)\b(\s+(?:(?:is|=|:)\s*)?|\s*[=:]\s*)([\"']?)([^\s,;'\"]+)\3",
        r"\1\2\3••••••\3",
        masked,
        flags=re.IGNORECASE,
    )
    return masked


def _load_saved_connections() -> dict[str, dict[str, Any]]:
    if not os.path.exists(CONNECTIONS_FILE):
        return {}
    try:
        with open(CONNECTIONS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_connection(integration_id: str, record: dict[str, Any]) -> None:
    all_conns = _load_saved_connections()
    all_conns[integration_id] = record
    with open(CONNECTIONS_FILE, "w", encoding="utf-8") as f:
        json.dump(all_conns, f, indent=2)


def _call_llm(system_prompt: str, user_prompt: str, temperature: float = 0.0, model_choice: Optional[str] = None) -> str:
    """Use Gemini (if configured), else engine's active LLM (with Gemma fallback on OpenAI 429)."""
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if gemini_key:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=gemini_key)
            resp = client.models.generate_content(
                model=os.getenv("NLP_DB_EXTRACTION_MODEL", "gemini-2.5-flash"),
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                ),
            )
            if resp and getattr(resp, "text", None):
                return resp.text.strip()
        except Exception:
            pass

    if _ENGINE_REF is not None:
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        target = model_choice or getattr(_ENGINE_REF, "LLM_MODEL", "")
        if str(target).startswith("openai:") and not getattr(_ENGINE_REF, "_OPENAI_QUOTA_EXHAUSTED", False):
            try:
                api_model = str(target).split(":", 1)[1]
                resp = _ENGINE_REF._get_openai_client().chat.completions.create(
                    model=api_model,
                    temperature=temperature,
                    messages=msgs,
                )
                return (resp.choices[0].message.content or "").strip()
            except Exception as exc:
                msg = str(exc).lower()
                if "429" in msg or "quota" in msg or "credits" in msg:
                    _ENGINE_REF._OPENAI_QUOTA_EXHAUSTED = True

        # Fallback / direct vLLM Gemma
        try:
            vllm_model = str(target).split(":", 1)[1] if str(target).startswith("gemma:") else _ENGINE_REF.LOCAL_LLM_MODEL
            resp = _ENGINE_REF.vllm_client.chat.completions.create(
                model=vllm_model,
                temperature=temperature,
                messages=msgs,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception:
            pass
    return ""


def _parse_uri(text: str) -> dict[str, Any]:
    m = re.search(
        r"\b(?:postgres(?:ql)?|mysql|mssql|sqlserver|oracle):\/\/[^\s\"'`]+",
        text,
        re.IGNORECASE,
    )
    if not m:
        return {}
    uri = m.group(0)
    try:
        parsed = urlparse(uri)
        proto = (parsed.scheme or "").lower()
        engine = (
            "postgresql" if proto in ("postgres", "postgresql")
            else "mysql" if proto == "mysql"
            else "mssql" if proto in ("mssql", "sqlserver")
            else "oracle" if proto == "oracle"
            else None
        )
        if not engine:
            return {}
        qs = {k.lower(): v[0] for k, v in parse_qs(parsed.query).items() if v}
        out = {
            "engine": engine,
            "connectionUri": uri,
            "host": parsed.hostname,
            "port": parsed.port,
            "database": unquote(parsed.path.lstrip("/")) or None,
            "username": unquote(parsed.username) if parsed.username else None,
            "password": unquote(parsed.password) if parsed.password else None,
        }
        if qs.get("sslmode"):
            out["sslmode"] = qs["sslmode"]
        elif qs.get("ssl") in ("1", "true", "require"):
            out["sslmode"] = "require"
        return out
    except Exception:
        return {}


def _extract_deterministic_fields(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    lower = text.lower()
    if re.search(r"\b(postgres|postgresql|pg)\b", lower):
        out["engine"] = "postgresql"
    elif re.search(r"\b(mysql|mariadb)\b", lower):
        out["engine"] = "mysql"
    elif re.search(r"\b(mssql|sql\s*server)\b", lower):
        out["engine"] = "mssql"
    elif re.search(r"\boracle\b", lower):
        out["engine"] = "oracle"

    host_match = re.search(
        r"(?:\b(?:at|on|host|hostname|server)\b\s*(?:is|=|:)?\s*)([a-zA-Z0-9.-]+(?:\.[a-zA-Z0-9.-]+)+|localhost|\d{1,3}(?:\.\d{1,3}){3})(?::(\d{2,5}))?",
        text,
        re.IGNORECASE,
    )
    if host_match:
        out["host"] = host_match.group(1)
        if host_match.group(2):
            out["port"] = int(host_match.group(2))

    port_match = re.search(r"\bport\b\s*(?:is|=|:)?\s*(\d{2,5})\b", text, re.IGNORECASE)
    if port_match and "port" not in out:
        out["port"] = int(port_match.group(1))

    db_match = re.search(
        r"\b(?:database|dbname|db)\b\s*(?:is|=|:)?\s*[\"']?([a-zA-Z0-9_.-]+)[\"']?",
        text,
        re.IGNORECASE,
    )
    if db_match and not re.match(r"^(is|at|on|port|user|as)$", db_match.group(1), re.I):
        out["database"] = db_match.group(1)

    user_match = re.search(
        r"\b(?:username|user)\b\s*(?:is|=|:)?\s*[\"']?([a-zA-Z0-9_@.-]+)[\"']?",
        text,
        re.IGNORECASE,
    )
    if user_match and not re.match(r"^(is|with|password|pwd)$", user_match.group(1), re.I):
        out["username"] = user_match.group(1)

    pass_match = re.search(
        r"\b(?:password|passwd|pwd)\b\s*(?:is|=|:)?\s*[\"']?([^\s,;'\"]+)[\"']?",
        text,
        re.IGNORECASE,
    )
    if pass_match and not re.match(r"^\.{2,}$", pass_match.group(1)):
        out["password"] = pass_match.group(1)

    mcp_match = re.search(r"\bhttps?://[^\s\"'`]+", text, re.IGNORECASE)
    if mcp_match:
        out["mcpEndpointUrl"] = mcp_match.group(0)

    return out


def extract_nlp_db_connection(
    message: str,
    draft_connection: Optional[dict[str, Any]] = None,
    history: Optional[list[dict[str, str]]] = None,
) -> dict[str, Any]:
    uri_parsed = _parse_uri(message)
    det = _extract_deterministic_fields(message)

    if (
        draft_connection
        and len(draft_connection.get("missingFields") or []) == 1
        and not uri_parsed
        and "mcpEndpointUrl" not in det
    ):
        only_missing = draft_connection["missingFields"][0]
        trimmed = message.strip()
        if trimmed and len(trimmed) < 120 and not re.search(r"\s{2,}", trimmed) and not re.match(r"^\.{2,}$", trimmed):
            det.setdefault(only_missing, trimmed)

    llm_parsed: dict[str, Any] = {}
    sanitized_draft = (
        {**draft_connection, "password": "***" if draft_connection.get("password") else None}
        if draft_connection
        else None
    )
    llm_raw = _call_llm(
        system_prompt=(
            "Extract database connection details from natural language. Return ONLY valid JSON with keys: "
            "engine ('postgresql'|'mssql'|'mysql'|'oracle'|null), host, port (int|null), database, username, password, ssl (bool|null), mcpEndpointUrl."
        ),
        user_prompt=json.dumps(
            {
                "previousDraft": sanitized_draft,
                "recentHistory": (history or [])[-6:],
                "userMessage": message,
            }
        ),
        temperature=0.0,
    )
    jm = re.search(r"\{[\s\S]*\}", llm_raw or "")
    if jm:
        try:
            parsed = json.loads(jm.group(0))
            llm_parsed = {k: v for k, v in parsed.items() if v not in (None, "", "***")}
            if llm_parsed.get("password") and re.match(r"^\.{2,}$", str(llm_parsed["password"])):
                llm_parsed.pop("password", None)
        except Exception:
            pass

    merged = dict(draft_connection or {})
    for src in (det, llm_parsed, uri_parsed):
        for k, v in src.items():
            if v not in (None, ""):
                if k == "password" and re.match(r"^•+$", str(v)):
                    continue
                merged[k] = v

    if merged.get("engine") and not merged.get("port"):
        cat = next((d for d in SUPPORTED_MCP_DATABASES if d["id"] == merged["engine"]), None)
        if cat:
            merged["port"] = cat["defaultPort"]

    missing: list[str] = []
    if not merged.get("engine"):
        missing = ["engine"]
    elif not merged.get("mcpEndpointUrl"):
        cat = next((d for d in SUPPORTED_MCP_DATABASES if d["id"] == merged["engine"]), None)
        for f in (cat["requiredFields"] if cat else ["host", "database", "username", "password"]):
            if not merged.get(f):
                missing.append(f)

    merged["missingFields"] = missing
    return merged


def _build_clarification(conn: dict[str, Any], missing: list[str]) -> str:
    if not conn.get("engine"):
        return "Which database would you like to connect to (PostgreSQL, MSSQL, MySQL, or Oracle)?"
    cat = next((d for d in SUPPORTED_MCP_DATABASES if d["id"] == conn["engine"]), None)
    label = cat["name"] if cat else conn["engine"]
    captured = []
    if conn.get("host"):
        captured.append(f"host ({conn['host']})")
    if conn.get("database"):
        captured.append(f"database ({conn['database']})")
    if conn.get("username"):
        captured.append(f"user ({conn['username']})")
    intro = f"I've got your {label} {', '.join(captured)}. " if captured else f"Got it — {label}! "
    if len(missing) == 1:
        return f"{intro}Looks like you missed entering the **{missing[0]}** — could you provide that so I can connect to {label}?"
    return f"{intro}To finish connecting, please share: **{', '.join(missing)}**."


def _classify_access_level(privileges: list[str], is_superuser: bool) -> str:
    if is_superuser:
        return "admin"
    upper = {p.upper() for p in privileges}
    if upper & {"ALL", "ALL PRIVILEGES", "CONTROL", "ALTER", "DROP", "CREATE"}:
        return "admin"
    if upper & {"INSERT", "UPDATE", "DELETE"}:
        return "read-write"
    if upper & {"SELECT", "USAGE", "REFERENCES"}:
        return "read-only"
    return "unknown"


# ── Unified Dialect Drivers & Permission Inspection ──────────────────────────

def _is_local_host(host: str | None) -> bool:
    h = (host or "").strip().lower()
    return h in ("", "localhost", "127.0.0.1", "::1")


def _open_pg(conn: dict[str, Any]):
    host = conn.get("host", "localhost")
    port = int(conn.get("port") or 5432)
    dbname = conn.get("database", "postgres")
    user = conn.get("username", "postgres")
    password = conn.get("password", "")
    sslmode = conn.get("sslmode") or "prefer"
    uri = conn.get("connectionUri")

    def _try_connect(mode: str):
        try:
            import psycopg
            if uri and "sslmode=" in uri.lower():
                return psycopg.connect(uri, connect_timeout=10, autocommit=True), "psycopg"
            return psycopg.connect(
                host=host,
                port=port,
                dbname=dbname,
                user=user,
                password=password,
                sslmode=mode,
                connect_timeout=10,
                autocommit=True,
            ), "psycopg"
        except ImportError:
            import psycopg2
            if uri and "sslmode=" in uri.lower():
                c = psycopg2.connect(uri, connect_timeout=10)
            else:
                c = psycopg2.connect(
                    host=host,
                    port=port,
                    dbname=dbname,
                    user=user,
                    password=password,
                    sslmode=mode,
                    connect_timeout=10,
                )
            c.autocommit = True
            return c, "psycopg2"

    try:
        return _try_connect(sslmode)
    except Exception as exc:
        # Cloud DBs (RDS, Neon, Supabase, Azure, Render) often require SSL
        if not _is_local_host(host) and sslmode != "require" and "password authentication failed" not in str(exc).lower():
            try:
                return _try_connect("require")
            except Exception:
                pass
        if _is_local_host(host):
            raise RuntimeError(
                f"{exc}. Note: 'localhost' refers to the server hosting this app — "
                "if your database is on another machine or cloud provider, use its reachable IP/hostname or connection URL."
            ) from exc
        raise


def _open_mssql(conn: dict[str, Any]):
    import pymssql
    return pymssql.connect(
        server=conn.get("host", "localhost"),
        port=int(conn.get("port") or 1433),
        database=conn.get("database", "master"),
        user=conn.get("username", "sa"),
        password=conn.get("password", ""),
        login_timeout=15,
        timeout=45,
        autocommit=True,
    )


def _open_mysql(conn: dict[str, Any]):
    import pymysql
    return pymysql.connect(
        host=conn.get("host", "localhost"),
        port=int(conn.get("port") or 3306),
        database=conn.get("database", ""),
        user=conn.get("username", "root"),
        password=conn.get("password", ""),
        connect_timeout=10,
        autocommit=True,
        cursorclass=pymysql.cursors.DictCursor,
    )


def _open_oracle(conn: dict[str, Any]):
    import oracledb
    c = oracledb.connect(
        user=conn.get("username", ""),
        password=conn.get("password", ""),
        dsn=f"{conn.get('host', 'localhost')}:{int(conn.get('port') or 1521)}/{conn.get('database', 'ORCL')}",
    )
    c.autocommit = True
    return c


def _quote_ident(engine: str, ident: str) -> str:
    s = str(ident)
    if engine == "mssql":
        return f"[{s.replace(']', ']]')}]"
    if engine == "mysql":
        return f"`{s.replace('`', '``')}`"
    return f'"{s.replace(chr(34), chr(34) * 2)}"'


def _strip_leading_sql_comments(sql: str) -> str:
    s = (sql or "").strip()
    while s:
        if s.startswith("--"):
            nl = s.find("\n")
            s = s[nl + 1:].lstrip() if nl != -1 else ""
        elif s.startswith("/*"):
            end = s.find("*/", 2)
            s = s[end + 2:].lstrip() if end != -1 else ""
        else:
            break
    return s


def _is_readonly_sql(sql: str, allow_show_explain: bool = True) -> bool:
    stripped = _strip_leading_sql_comments(sql)
    if not stripped:
        return False
    head_pat = r"^(SELECT|WITH|SHOW|EXPLAIN)\b" if allow_show_explain else r"^(SELECT|WITH)\b"
    if not re.match(head_pat, stripped, re.I):
        return False
    # Mask single-quoted strings, double-quoted identifiers, and comments before scanning for mutations
    masked = re.sub(
        r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|--[^\n]*|/\*[\s\S]*?\*/",
        " ",
        stripped,
    )
    if re.search(r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|MERGE|GRANT|REVOKE|REPLACE|EXEC|EXECUTE|CALL)\b", masked, re.I):
        return False
    if re.search(r"\bSELECT\b[\s\S]*?\bINTO\b", masked, re.I):
        return False
    return True


def _rewrite_unquoted_db_ident(stmt: str, db_name: str) -> str:
    pattern = re.compile(
        rf"('(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|--[^\n]*|/\*[\s\S]*?\*/)|\b{re.escape(db_name)}\b",
        re.I,
    )
    return pattern.sub(lambda m: m.group(1) if m.group(1) is not None else f'"{db_name}"', stmt)


def run_db_permission_inspection(conn: dict[str, Any]) -> dict[str, Any]:
    engine = conn.get("engine")
    if engine == "postgresql":
        c, _ = _open_pg(conn)
        try:
            cur = c.cursor()
            cur.execute("SELECT current_user, current_database(), rolsuper, rolcreaterole, rolcreatedb FROM pg_roles WHERE rolname = current_user LIMIT 1")
            row = cur.fetchone() or (conn.get("username"), conn.get("database"), False, False, False)
            is_super = bool(row[2])
            roles = [r for r, flag in [("SUPERUSER", is_super), ("CREATEROLE", row[3]), ("CREATEDB", row[4])] if flag]
            cur.execute("SELECT DISTINCT privilege_type FROM information_schema.role_table_grants WHERE grantee = current_user OR grantee = 'PUBLIC' ORDER BY privilege_type")
            privs = [str(r[0]).upper() for r in cur.fetchall()]
            if is_super and "ALL PRIVILEGES" not in privs:
                privs.insert(0, "ALL PRIVILEGES")
            cur.execute("SELECT schema_name FROM information_schema.schemata WHERE schema_name NOT LIKE 'pg_%' AND schema_name <> 'information_schema' ORDER BY schema_name LIMIT 20")
            schemas = [str(r[0]) for r in cur.fetchall()]
            cur.execute("SELECT table_schema || '.' || table_name FROM information_schema.tables WHERE table_schema NOT IN ('pg_catalog', 'information_schema') ORDER BY table_schema, table_name LIMIT 15")
            tables = [str(r[0]) for r in cur.fetchall()]
            db_name = str(row[1] or conn.get("database"))
            user_name = str(row[0] or conn.get("username"))
        finally:
            c.close()
    elif engine == "mssql":
        c = _open_mssql(conn)
        try:
            cur = c.cursor()
            cur.execute("SELECT SYSTEM_USER AS current_login_user, DB_NAME() AS current_db, IS_SRVROLEMEMBER('sysadmin'), IS_MEMBER('db_owner')")
            row = cur.fetchone() or (conn.get("username"), conn.get("database"), 0, 0)
            is_super = bool(row[2] or row[3])
            roles = [r for r, flag in [("sysadmin", row[2]), ("db_owner", row[3])] if flag]
            cur.execute("SELECT DISTINCT permission_name FROM fn_my_permissions(NULL, 'DATABASE') ORDER BY permission_name")
            privs = [str(r[0]).upper() for r in cur.fetchall()]
            cur.execute("SELECT TOP 15 TABLE_SCHEMA + '.' + TABLE_NAME FROM INFORMATION_SCHEMA.TABLES ORDER BY TABLE_SCHEMA, TABLE_NAME")
            tables = [str(r[0]) for r in cur.fetchall()]
            schemas = []
            db_name = str(row[1] or conn.get("database"))
            user_name = str(row[0] or conn.get("username"))
        finally:
            c.close()
    elif engine == "mysql":
        c = _open_mysql(conn)
        try:
            cur = c.cursor()
            cur.execute("SELECT CURRENT_USER() AS u, DATABASE() AS d")
            id_row = cur.fetchone() or {}
            cur.execute("SHOW GRANTS FOR CURRENT_USER()")
            privs_set: set[str] = set()
            for gr in cur.fetchall():
                text = str(list(gr.values())[0]).upper()
                for kw in ("ALL PRIVILEGES", "SELECT", "INSERT", "UPDATE", "DELETE", "CREATE", "ALTER", "DROP", "SUPER"):
                    if kw in text:
                        privs_set.add(kw)
            privs = sorted(privs_set)
            is_super = "ALL PRIVILEGES" in privs_set or "SUPER" in privs_set
            roles = ["ALL PRIVILEGES"] if is_super else []
            cur.execute("SELECT TABLE_SCHEMA, TABLE_NAME FROM information_schema.tables WHERE table_schema = DATABASE() ORDER BY table_name LIMIT 15")
            tables = [f"{r['TABLE_SCHEMA']}.{r['TABLE_NAME']}" for r in cur.fetchall()]
            db_name = str(id_row.get("d") or conn.get("database"))
            user_name = str(id_row.get("u") or conn.get("username"))
            schemas = [db_name] if db_name else []
        finally:
            c.close()
    elif engine == "oracle":
        c = _open_oracle(conn)
        try:
            cur = c.cursor()
            cur.execute("SELECT USER, SYS_CONTEXT('USERENV', 'DB_NAME') FROM DUAL")
            row = cur.fetchone() or (conn.get("username"), conn.get("database"))
            cur.execute("SELECT GRANTED_ROLE FROM USER_ROLE_PRIVS ORDER BY GRANTED_ROLE")
            roles = [str(r[0]) for r in cur.fetchall()]
            is_super = "DBA" in roles or "SYSDBA" in roles
            cur.execute("SELECT PRIVILEGE FROM USER_SYS_PRIVS ORDER BY PRIVILEGE")
            privs = [str(r[0]).upper() for r in cur.fetchall()]
            if is_super and "ALL PRIVILEGES" not in privs:
                privs.insert(0, "ALL PRIVILEGES")
            cur.execute("SELECT TABLE_NAME FROM USER_TABLES ORDER BY TABLE_NAME FETCH FIRST 15 ROWS ONLY")
            user_name = str(row[0] or conn.get("username"))
            db_name = str(row[1] or conn.get("database"))
            tables = [f"{user_name}.{r[0]}" for r in cur.fetchall()]
            schemas = [user_name]
        finally:
            c.close()
    else:
        raise RuntimeError(f"Unsupported engine '{engine}'.")

    access_level = _classify_access_level(privs, is_super)
    summary = (
        f"Connected successfully to **{db_name}** ({str(engine).upper()}).\n\n"
        f"**Access Level:** {access_level}\n"
        f"**Database Permissions:** {', '.join(privs) if privs else 'Verified connection'}"
    )
    return {
        "connected": True,
        "engine": engine,
        "databaseName": db_name,
        "host": conn.get("host"),
        "port": conn.get("port"),
        "username": user_name,
        "viaMcp": True,
        "mcpToolsDiscovered": ["mcp_db_inspect_permissions", "mcp_db_query_integration", "mcp_db_build_ontology"],
        "accessLevel": access_level,
        "isSuperuser": is_super,
        "privileges": privs,
        "roles": roles,
        "accessibleSchemas": schemas,
        "accessibleTablesSample": tables,
        "summaryText": summary,
    }


def _execute_sql_for_integration_with_meta(
    saved: dict[str, Any],
    question: str,
    history: list[dict[str, str]],
    model_choice: Optional[str] = None,
) -> tuple[str, bool, list[str]]:
    engine = saved["engine"]
    db_name = saved.get("database") or saved.get("name") or engine
    access_level = saved.get("accessLevel", "admin")
    is_ro = access_level == "read-only"

    if engine == "postgresql":
        c, _ = _open_pg(saved)
        dialect_label = "PostgreSQL"
        schema_sql = "SELECT table_schema, table_name, column_name, data_type FROM information_schema.columns WHERE table_schema NOT IN ('pg_catalog', 'information_schema') ORDER BY table_schema, table_name, ordinal_position LIMIT 500"
    elif engine == "mssql":
        c = _open_mssql(saved)
        dialect_label = "Microsoft SQL Server (T-SQL)"
        schema_sql = "SELECT TOP 500 TABLE_SCHEMA, TABLE_NAME, COLUMN_NAME, DATA_TYPE FROM INFORMATION_SCHEMA.COLUMNS ORDER BY TABLE_SCHEMA, TABLE_NAME, ORDINAL_POSITION"
    elif engine == "mysql":
        c = _open_mysql(saved)
        dialect_label = "MySQL"
        schema_sql = "SELECT table_schema, table_name, column_name, data_type FROM information_schema.columns WHERE table_schema = DATABASE() ORDER BY table_name, ordinal_position LIMIT 500"
    elif engine == "oracle":
        c = _open_oracle(saved)
        dialect_label = "Oracle Database"
        schema_sql = "SELECT OWNER, TABLE_NAME, COLUMN_NAME, DATA_TYPE FROM ALL_TAB_COLUMNS WHERE OWNER = USER ORDER BY TABLE_NAME, COLUMN_ID FETCH FIRST 500 ROWS ONLY"
    else:
        return f"Unsupported engine '{engine}'.", False, []

    try:
        cur = c.cursor()
        cur.execute(schema_sql)
        raw_cols = cur.fetchall()
        schema_lines = []
        for r in raw_cols[:400]:
            vals = list(r.values()) if isinstance(r, dict) else list(r)
            schema_lines.append(f"{vals[0]}.{vals[1]}.{vals[2]} ({vals[3]})")

        plan_raw = _call_llm(
            system_prompt=(
                f"You are a {dialect_label} Database Administrator assistant for \"{db_name}\".\n"
                f"Access level: {access_level}.\n"
                + ("READ-ONLY: only generate SELECT queries.\n" if is_ro else "Full admin/write permissions: you can perform ANY DDL, DML, DCL, or SELECT operation.\n")
                + 'Return ONLY valid JSON: {"action":"execute","statements":["..."]} OR {"action":"clarify","message":"..."}.\n'
                + (f'IMPORTANT: Double-quote mixed-case identifiers like "{db_name}" and table/column names.\n' if engine == "postgresql" else "")
                + "Available columns:\n" + "\n".join(schema_lines)
            ),
            user_prompt=json.dumps({"recentHistory": history[-6:], "userRequest": question}),
            temperature=0.0,
            model_choice=model_choice,
        )
        jm = re.search(r"\{[\s\S]*\}", plan_raw or "")
        plan = json.loads(jm.group(0)) if jm else {}
        if plan.get("action") == "clarify" and plan.get("message"):
            return str(plan["message"]), False, []

        stmts = [str(s).strip().rstrip(";") for s in (plan.get("statements") or []) if str(s).strip()]
        if not stmts and plan.get("sql"):
            stmts = [str(plan["sql"]).strip().rstrip(";")]

        last_rows: list[dict[str, Any]] = []
        total_affected = 0
        has_mutation = False
        executed_stmts: list[str] = []
        has_upper_pg = engine == "postgresql" and bool(re.search(r"[A-Z]", db_name))

        for stmt in stmts:
            is_read = _is_readonly_sql(stmt, allow_show_explain=True)
            if is_ro and not is_read:
                return f"Your user on **{db_name}** only has **read-only** permissions.", False, executed_stmts
            if not is_read:
                has_mutation = True
            if has_upper_pg:
                stmt = _rewrite_unquoted_db_ident(stmt, db_name)
            cur.execute(stmt)
            executed_stmts.append(stmt)
            if cur.description:
                cols = [d[0] for d in cur.description]
                fetched = cur.fetchmany(40)
                last_rows = [
                    r if isinstance(r, dict) else dict(zip(cols, r))
                    for r in fetched
                ]
            elif getattr(cur, "rowcount", None) and cur.rowcount > 0:
                total_affected += cur.rowcount

        if has_mutation and engine == "oracle":
            c.commit()

        payload = last_rows if last_rows else [{"status": "executed", "statementsExecuted": len(executed_stmts), "rowsAffected": total_affected}]
        conv = _call_llm(
            system_prompt=(
                f"You are a helpful database assistant for \"{db_name}\". Answer conversationally in clear sentences and bullet points (no raw pipe tables, no plaintext passwords)."
            ),
            user_prompt=json.dumps({"question": mask_sensitive_input(question), "results": payload}, default=str),
            temperature=0.2,
            model_choice=model_choice,
        )
        return (conv or json.dumps(payload, indent=2, default=str)), has_mutation, executed_stmts
    except Exception as exc:
        return f"I ran into a database error while executing that operation: {exc}", False, []
    finally:
        c.close()


def _row_values(row: Any) -> list[Any]:
    return list(row.values()) if isinstance(row, dict) else list(row)


def _introspect_db_constraints(
    cur: Any,
    engine: str,
    table_names: list[str],
) -> tuple[dict[str, list[dict[str, str]]], dict[str, list[str]]]:
    """Introspect declared PK and FK constraints from PostgreSQL, MySQL, MSSQL, or Oracle."""
    db_fks: dict[str, list[dict[str, str]]] = {}
    db_pks: dict[str, list[str]] = {}
    tbl_lookup = {t.lower(): t for t in table_names}

    fk_sql = {
        "postgresql": (
            "SELECT tc.table_name, kcu.column_name, ccu.table_name AS ref_table, ccu.column_name AS ref_column "
            "FROM information_schema.table_constraints tc "
            "JOIN information_schema.key_column_usage kcu "
            "ON tc.constraint_name = kcu.constraint_name AND tc.table_schema = kcu.table_schema "
            "JOIN information_schema.constraint_column_usage ccu "
            "ON ccu.constraint_name = tc.constraint_name AND ccu.table_schema = tc.table_schema "
            "WHERE tc.constraint_type = 'FOREIGN KEY' "
            "AND tc.table_schema NOT IN ('pg_catalog', 'information_schema')"
        ),
        "mysql": (
            "SELECT TABLE_NAME, COLUMN_NAME, REFERENCED_TABLE_NAME, REFERENCED_COLUMN_NAME "
            "FROM information_schema.KEY_COLUMN_USAGE "
            "WHERE TABLE_SCHEMA = DATABASE() AND REFERENCED_TABLE_NAME IS NOT NULL"
        ),
        "mssql": (
            "SELECT tp.name AS table_name, cp.name AS column_name, tr.name AS ref_table, cr.name AS ref_column "
            "FROM sys.foreign_keys fk "
            "JOIN sys.foreign_key_columns fkc ON fk.object_id = fkc.constraint_object_id "
            "JOIN sys.tables tp ON fkc.parent_object_id = tp.object_id "
            "JOIN sys.columns cp ON fkc.parent_object_id = cp.object_id AND fkc.parent_column_id = cp.column_id "
            "JOIN sys.tables tr ON fkc.referenced_object_id = tr.object_id "
            "JOIN sys.columns cr ON fkc.referenced_object_id = cr.object_id AND fkc.referenced_column_id = cr.column_id"
        ),
        "oracle": (
            "SELECT a.table_name, a.column_name, c_pk.table_name AS ref_table, b.column_name AS ref_column "
            "FROM USER_CONS_COLUMNS a "
            "JOIN USER_CONSTRAINTS c ON a.constraint_name = c.constraint_name "
            "JOIN USER_CONSTRAINTS c_pk ON c.r_constraint_name = c_pk.constraint_name "
            "JOIN USER_CONS_COLUMNS b ON c_pk.constraint_name = b.constraint_name AND a.position = b.position "
            "WHERE c.constraint_type = 'R'"
        ),
    }.get(engine)

    pk_sql = {
        "postgresql": (
            "SELECT tc.table_name, kcu.column_name "
            "FROM information_schema.table_constraints tc "
            "JOIN information_schema.key_column_usage kcu "
            "ON tc.constraint_name = kcu.constraint_name AND tc.table_schema = kcu.table_schema "
            "WHERE tc.constraint_type = 'PRIMARY KEY' "
            "AND tc.table_schema NOT IN ('pg_catalog', 'information_schema') "
            "ORDER BY tc.table_name, kcu.ordinal_position"
        ),
        "mysql": (
            "SELECT TABLE_NAME, COLUMN_NAME "
            "FROM information_schema.KEY_COLUMN_USAGE "
            "WHERE TABLE_SCHEMA = DATABASE() AND CONSTRAINT_NAME = 'PRIMARY' "
            "ORDER BY TABLE_NAME, ORDINAL_POSITION"
        ),
        "mssql": (
            "SELECT t.name AS table_name, c.name AS column_name "
            "FROM sys.key_constraints kc "
            "JOIN sys.tables t ON kc.parent_object_id = t.object_id "
            "JOIN sys.index_columns ic ON kc.parent_object_id = ic.object_id AND kc.unique_index_id = ic.index_id "
            "JOIN sys.columns c ON ic.object_id = c.object_id AND ic.column_id = c.column_id "
            "WHERE kc.type = 'PK' ORDER BY t.name, ic.key_ordinal"
        ),
        "oracle": (
            "SELECT cols.table_name, cols.column_name "
            "FROM USER_CONSTRAINTS cons "
            "JOIN USER_CONS_COLUMNS cols ON cons.constraint_name = cols.constraint_name "
            "WHERE cons.constraint_type = 'P' ORDER BY cols.table_name, cols.position"
        ),
    }.get(engine)

    if fk_sql:
        try:
            cur.execute(fk_sql)
            for r in cur.fetchall():
                vals = _row_values(r)
                if len(vals) < 4:
                    continue
                t_key = tbl_lookup.get(str(vals[0]).lower())
                ref_key = tbl_lookup.get(str(vals[2]).lower())
                if not t_key or not ref_key:
                    continue
                col, ref_col = str(vals[1]), str(vals[3])
                entry = {"column": col, "ref_table": ref_key, "ref_column": ref_col, "source": "db_constraint"}
                existing = db_fks.setdefault(t_key, [])
                if not any(
                    x.get("column") == col and x.get("ref_table") == ref_key and x.get("ref_column") == ref_col
                    for x in existing
                ):
                    existing.append(entry)
        except Exception:
            pass

    if pk_sql:
        try:
            cur.execute(pk_sql)
            for r in cur.fetchall():
                vals = _row_values(r)
                if len(vals) < 2:
                    continue
                t_key = tbl_lookup.get(str(vals[0]).lower())
                if not t_key:
                    continue
                col = str(vals[1])
                pks = db_pks.setdefault(t_key, [])
                if col not in pks:
                    pks.append(col)
        except Exception:
            pass

    return db_fks, db_pks


def _merge_fk_entries(existing: list[dict[str, Any]], extra: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged = [dict(x) for x in (existing or []) if isinstance(x, dict)]
    seen = {
        (str(x.get("column", "")), str(x.get("ref_table", "")), str(x.get("ref_column", "")))
        for x in merged
    }
    for x in extra or []:
        if not isinstance(x, dict):
            continue
        key = (str(x.get("column", "")), str(x.get("ref_table", "")), str(x.get("ref_column", "")))
        if key[0] and key[1] and key[2] and key not in seen:
            seen.add(key)
            merged.append(dict(x))
    return merged


def _infer_fk_cardinality_local(
    dfs: dict[str, pd.DataFrame],
    fk_by_table: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    """Attach deterministic 1:1 / N:1 / 1:N / N:M cardinality to FK dicts when engine helper is unavailable."""
    for src_tbl, fks in (fk_by_table or {}).items():
        src_df = dfs.get(src_tbl)
        for fk in fks:
            if not isinstance(fk, dict) or fk.get("cardinality"):
                continue
            src_col = fk.get("column")
            ref_tbl = fk.get("ref_table")
            ref_col = fk.get("ref_column")
            ref_df = dfs.get(ref_tbl) if ref_tbl else None
            if (
                src_df is None
                or ref_df is None
                or src_col not in src_df.columns
                or ref_col not in ref_df.columns
            ):
                fk["cardinality"] = "N:1"
                continue
            s_nn = src_df[src_col].dropna()
            r_nn = ref_df[ref_col].dropna()
            src_unique = bool(len(s_nn) > 0 and s_nn.nunique() == len(s_nn))
            ref_unique = bool(len(r_nn) > 0 and r_nn.nunique() == len(r_nn))
            if src_unique and ref_unique:
                fk["cardinality"] = "1:1"
            elif ref_unique:
                fk["cardinality"] = "N:1"
            elif src_unique:
                fk["cardinality"] = "1:N"
            else:
                fk["cardinality"] = "N:M"
    return fk_by_table


def _execute_sql_for_integration(saved: dict[str, Any], question: str, history: list[dict[str, str]]) -> str:
    return _execute_sql_for_integration_with_meta(saved, question, history)[0]


def _fetch_pg_table_stats(cur) -> dict[str, dict[str, int]]:
    """Fetch per-table insert/update/delete/live-row counters from pg_stat_user_tables."""
    stats: dict[str, dict[str, int]] = {}
    try:
        cur.execute(
            "SELECT relname, COALESCE(n_live_tup, 0), COALESCE(n_tup_ins, 0), "
            "COALESCE(n_tup_upd, 0), COALESCE(n_tup_del, 0) FROM pg_stat_user_tables"
        )
        for row in cur.fetchall():
            vals = list(row.values()) if isinstance(row, dict) else list(row)
            stats[str(vals[0])] = {
                "live": int(vals[1] or 0),
                "ins": int(vals[2] or 0),
                "upd": int(vals[3] or 0),
                "del": int(vals[4] or 0),
            }
    except Exception:
        pass
    return stats


def detect_schema_drift(
    integration_id: str,
    current_dfs: dict[str, pd.DataFrame],
    current_row_counts: Optional[dict[str, int]] = None,
    prev_pg_stats: Optional[dict[str, dict[str, int]]] = None,
) -> dict[str, Any]:
    """Compare live DB information_schema columns against the current ontology's tables/columns (0 LLM tokens)."""
    saved = _load_saved_connections().get(integration_id)
    if not saved:
        raise RuntimeError(f"Saved connection '{integration_id}' not found.")

    engine = saved["engine"]
    if engine == "postgresql":
        c, _ = _open_pg(saved)
        col_sql = (
            "SELECT c.table_schema, c.table_name, c.column_name "
            "FROM information_schema.columns c "
            "JOIN information_schema.tables t ON c.table_schema = t.table_schema AND c.table_name = t.table_name "
            "WHERE c.table_schema NOT IN ('pg_catalog', 'information_schema') "
            "AND t.table_type = 'BASE TABLE' "
            "ORDER BY c.table_schema, c.table_name, c.ordinal_position"
        )
    elif engine == "mssql":
        c = _open_mssql(saved)
        col_sql = (
            "SELECT c.TABLE_SCHEMA, c.TABLE_NAME, c.COLUMN_NAME "
            "FROM INFORMATION_SCHEMA.COLUMNS c "
            "JOIN INFORMATION_SCHEMA.TABLES t ON c.TABLE_SCHEMA = t.TABLE_SCHEMA AND c.TABLE_NAME = t.TABLE_NAME "
            "WHERE t.TABLE_TYPE = 'BASE TABLE' "
            "ORDER BY c.TABLE_SCHEMA, c.TABLE_NAME, c.ORDINAL_POSITION"
        )
    elif engine == "mysql":
        c = _open_mysql(saved)
        col_sql = (
            "SELECT c.table_schema, c.table_name, c.column_name "
            "FROM information_schema.columns c "
            "JOIN information_schema.tables t ON c.table_schema = t.table_schema AND c.table_name = t.table_name "
            "WHERE c.table_schema = DATABASE() AND t.table_type = 'BASE TABLE' "
            "ORDER BY c.table_name, c.ordinal_position"
        )
    elif engine == "oracle":
        c = _open_oracle(saved)
        col_sql = (
            "SELECT USER, TABLE_NAME, COLUMN_NAME "
            "FROM USER_TAB_COLUMNS "
            "ORDER BY TABLE_NAME, COLUMN_ID"
        )
    else:
        raise RuntimeError(f"Unsupported engine '{engine}'.")

    live_cols: dict[str, list[str]] = {}
    live_schemas: dict[str, str] = {}
    cur_pg_stats: dict[str, dict[str, int]] = {}
    try:
        cur = c.cursor()
        cur.execute(col_sql)
        for r in cur.fetchall():
            vals = list(r.values()) if isinstance(r, dict) else list(r)
            sname, tname, cname = str(vals[0]), str(vals[1]), str(vals[2])
            if sname:
                live_schemas[tname] = sname
            live_cols.setdefault(tname, []).append(cname)
        if engine == "postgresql":
            cur_pg_stats = _fetch_pg_table_stats(cur)
    finally:
        c.close()

    ont_cols: dict[str, list[str]] = {
        str(t): [str(col) for col in df.columns]
        for t, df in (current_dfs or {}).items()
    }

    live_set = set(live_cols.keys())
    ont_set = set(ont_cols.keys())

    added_tables = sorted(live_set - ont_set)
    dropped_tables = sorted(ont_set - live_set)
    modified_tables: dict[str, dict[str, list[str]]] = {}

    for t in sorted(live_set & ont_set):
        l_set = set(live_cols[t])
        o_set = set(ont_cols[t])
        added_c = [col for col in live_cols[t] if col not in o_set]
        dropped_c = [col for col in ont_cols[t] if col not in l_set]
        if added_c or dropped_c:
            modified_tables[t] = {
                "added_columns": added_c,
                "dropped_columns": dropped_c,
            }

    data_changes: dict[str, dict[str, int]] = {}
    if engine == "postgresql" and prev_pg_stats and cur_pg_stats:
        for t in sorted(live_set & ont_set):
            p_st = prev_pg_stats.get(t)
            c_st = cur_pg_stats.get(t)
            if p_st and c_st:
                d_ins = max(0, c_st["ins"] - p_st["ins"])
                d_upd = max(0, c_st["upd"] - p_st["upd"])
                d_del = max(0, c_st["del"] - p_st["del"])
                if d_ins or d_upd or d_del:
                    data_changes[t] = {"inserted": d_ins, "updated": d_upd, "deleted": d_del}

    drifted_table_ids = sorted(
        set(added_tables) | set(dropped_tables) | set(modified_tables.keys()) | set(data_changes.keys())
    )
    total_changes = len(added_tables) + len(dropped_tables) + len(modified_tables) + len(data_changes)
    return {
        "connected": True,
        "integration_id": integration_id,
        "engine": engine,
        "has_drift": total_changes > 0,
        "total_changes": total_changes,
        "added_tables": added_tables,
        "dropped_tables": dropped_tables,
        "modified_tables": modified_tables,
        "data_changes": data_changes,
        "drifted_table_ids": drifted_table_ids,
        "table_schemas": live_schemas,
    }


def sync_ontology_incremental(
    integration_id: str,
    state_ref: dict[str, Any],
    model_choice: Optional[str] = None,
) -> dict[str, Any]:
    """Fast incremental sync: only re-samples and re-profiles drifted tables (0 LLM calls if only row data changed)."""
    if _ENGINE_REF is None:
        raise RuntimeError("Ontology runtime is not bound.")

    current_dfs = dict(state_ref.get("dfs") or {})
    live_info = state_ref.get("live_db") or {}
    if not current_dfs or not state_ref.get("records"):
        return build_ontology_from_connected_db(integration_id, model_choice=model_choice)

    drift = detect_schema_drift(
        integration_id,
        current_dfs,
        live_info.get("row_counts"),
        live_info.get("pg_stats"),
    )
    if not drift.get("has_drift"):
        return {
            "status": "updated",
            "tables_loaded": live_info.get("row_counts") or {k: int(len(v)) for k, v in current_dfs.items()},
            "kg_nodes": int(state_ref["G"].number_of_nodes()) if state_ref.get("G") is not None else 0,
            "kg_edges": int(state_ref["G"].number_of_edges()) if state_ref.get("G") is not None else 0,
            "storage_backend": f"live:{drift.get('engine')}",
            "ontology": _ENGINE_REF.export_ontology_graph(current_dfs, custom_ontology=state_ref.get("custom_ontology")),
            "kg": _ENGINE_REF.export_kg_graph(state_ref["G"]) if state_ref.get("G") is not None else {"nodes": [], "links": []},
            "summary": "Ontology is already up to date with the live database.",
        }

    added_tables = list(drift.get("added_tables") or [])
    dropped_tables = list(drift.get("dropped_tables") or [])
    modified_tables = list((drift.get("modified_tables") or {}).keys())
    data_tables = list((drift.get("data_changes") or {}).keys())
    schema_changed = sorted(set(added_tables) | set(modified_tables))

    # If many tables changed, do a full rebuild
    if len(schema_changed) > 8:
        return build_ontology_from_connected_db(integration_id, model_choice=model_choice)

    saved = _load_saved_connections().get(integration_id)
    if not saved:
        raise RuntimeError(f"Saved connection '{integration_id}' not found.")

    engine = saved["engine"]
    if engine == "postgresql":
        c, _ = _open_pg(saved)
    elif engine == "mssql":
        c = _open_mssql(saved)
    elif engine == "mysql":
        c = _open_mysql(saved)
    elif engine == "oracle":
        c = _open_oracle(saved)
    else:
        raise RuntimeError(f"Unsupported engine '{engine}'.")
    quote = lambda s: _quote_ident(engine, s)

    if model_choice and str(model_choice).strip():
        ingest_model = _ENGINE_REF.resolve_model_choice(model_choice)
    else:
        ingest_model = "openai:gpt-4.1-mini" if _ENGINE_REF.is_openai_configured() else f"gemma:{_ENGINE_REF.LOCAL_LLM_MODEL}"

    row_counts = dict(live_info.get("row_counts") or {k: int(len(v)) for k, v in current_dfs.items()})
    pg_stats_snapshot = dict(live_info.get("pg_stats") or {})
    table_schemas = dict(live_info.get("table_schemas") or {})
    table_schemas.update(drift.get("table_schemas") or {})
    tables_to_fetch = sorted(set(schema_changed) | set(data_tables))

    # Remove dropped tables
    for dt in dropped_tables:
        current_dfs.pop(dt, None)
        row_counts.pop(dt, None)
        table_schemas.pop(dt, None)

    db_fks_by_table: dict[str, list[dict[str, str]]] = {}
    db_pks_by_table: dict[str, list[str]] = {}
    try:
        cur = c.cursor()
        for tbl_n in tables_to_fetch:
            schema_n = table_schemas.get(tbl_n)
            tbl_ref = f"{quote(schema_n)}.{quote(tbl_n)}" if schema_n else quote(tbl_n)
            sample_sql = (
                f"SELECT TOP 50 * FROM {tbl_ref}"
                if engine == "mssql"
                else f"SELECT * FROM {tbl_ref} FETCH FIRST 50 ROWS ONLY"
                if engine == "oracle"
                else f"SELECT * FROM {tbl_ref} LIMIT 50"
            )
            try:
                cur.execute(f"SELECT COUNT(*) FROM {tbl_ref}")
                cnt_row = cur.fetchone()
                cnt_val = list(cnt_row.values())[0] if isinstance(cnt_row, dict) else cnt_row[0]
                row_counts[tbl_n] = int(cnt_val or 0)
            except Exception:
                pass
            try:
                cur.execute(sample_sql)
                cols = [d[0] for d in (cur.description or [])]
                data = cur.fetchall()
                if cols:
                    df_rows = [list(x.values()) if isinstance(x, dict) else list(x) for x in data]
                    current_dfs[tbl_n] = pd.DataFrame(df_rows, columns=cols)
            except Exception:
                pass
        if current_dfs:
            db_fks_by_table, db_pks_by_table = _introspect_db_constraints(cur, engine, list(current_dfs.keys()))
        if engine == "postgresql":
            pg_stats_snapshot = _fetch_pg_table_stats(cur)
    finally:
        c.close()

    changed_or_dropped = set(dropped_tables) | set(schema_changed)
    records = [
        r for r in (state_ref.get("records") or [])
        if not (r[1] == "table" and r[0] in changed_or_dropped)
    ]
    custom_ontology = [
        dict(item) for item in (state_ref.get("custom_ontology") or [])
        if not (item.get("kind") == "table" and item.get("id") in changed_or_dropped)
    ]

    cached_kg_spec = next((item.get("kg_spec") for item in custom_ontology if item.get("kind") == "kg_spec"), None) or {}
    kg_spec = {
        "inferred_nodes": {
            k: v for k, v in (cached_kg_spec.get("inferred_nodes") or {}).items()
            if k not in changed_or_dropped and k in current_dfs
        },
        "inferred_edges": [
            e for e in (cached_kg_spec.get("inferred_edges") or [])
            if isinstance(e, dict)
            and e.get("source_table") not in changed_or_dropped
            and e.get("target_table") not in changed_or_dropped
            and e.get("source_table") in current_dfs
            and e.get("target_table") in current_dfs
        ],
        "entity_hubs": [
            h for h in (cached_kg_spec.get("entity_hubs") or [])
            if isinstance(h, dict)
            and h.get("table") not in changed_or_dropped
            and h.get("table") in current_dfs
        ],
        "overlaps": list(cached_kg_spec.get("overlaps") or []),
    }

    overlaps = _ENGINE_REF._detect_overlapping_columns(current_dfs)
    kg_spec["overlaps"] = overlaps

    if schema_changed:
        sub_dfs = {t: current_dfs[t] for t in schema_changed if t in current_dfs}
        if sub_dfs:
            ddl, summary, meta, prev, _ = _ENGINE_REF._profile_schema_and_ddl(sub_dfs, ingest_model, db_engine=engine)
            llm_col_semantics: dict[str, Any] = {}
            if hasattr(_ENGINE_REF, "_subagent_column_descriptions_parallel"):
                llm_col_semantics, _, _ = _ENGINE_REF._subagent_column_descriptions_parallel(sub_dfs, ingest_model)
            elif hasattr(_ENGINE_REF, "_subagent_column_describer"):
                llm_col_semantics, _ = _ENGINE_REF._subagent_column_describer(sub_dfs, summary, prev, ingest_model)
            sub_recs, sub_ont, _, _ = _ENGINE_REF._subagent_ontology_builder(
                sub_dfs, summary, meta, ddl, prev, overlaps, ingest_model, llm_col_semantics
            )
            records.extend(r for r in sub_recs if r[1] == "table")
            custom_ontology.extend(item for item in sub_ont if item.get("kind") == "table")

            _, _, _, sub_kg_spec = _ENGINE_REF._subagent_kg_builder(
                sub_dfs, summary, prev, overlaps, ingest_model
            )
            kg_spec["inferred_nodes"].update(sub_kg_spec.get("inferred_nodes") or {})
            kg_spec["inferred_edges"].extend(sub_kg_spec.get("inferred_edges") or [])
            kg_spec["entity_hubs"].extend(sub_kg_spec.get("entity_hubs") or [])

    # Merge declared DB FKs/PKs into custom_ontology table cards & compute cardinality
    for card in custom_ontology:
        if card.get("kind") == "table":
            t_id = card["id"]
            if t_id in db_fks_by_table:
                card["foreign_keys"] = _merge_fk_entries(card.get("foreign_keys", []), db_fks_by_table[t_id])
            if t_id in db_pks_by_table and not card.get("primary_key"):
                card["primary_key"] = db_pks_by_table[t_id]

    col_sem_by_table = {
        c["id"]: c.get("column_semantics", {})
        for c in custom_ontology
        if c.get("kind") == "table" and c.get("column_semantics")
    }
    fk_by_table = {
        c["id"]: c.get("foreign_keys", [])
        for c in custom_ontology
        if c.get("kind") == "table" and c.get("foreign_keys")
    }
    if hasattr(_ENGINE_REF, "_infer_fk_cardinality"):
        fk_by_table = _ENGINE_REF._infer_fk_cardinality(current_dfs, fk_by_table)
    else:
        fk_by_table = _infer_fk_cardinality_local(current_dfs, fk_by_table)
    for card in custom_ontology:
        if card.get("kind") == "table" and card["id"] in fk_by_table:
            card["foreign_keys"] = fk_by_table[card["id"]]

    is_core = set(_ENGINE_REF.CORE_FLIGHT_SHEETS).issubset(current_dfs.keys())
    G = _ENGINE_REF.build_kg(current_dfs) if is_core else _ENGINE_REF.nx.DiGraph()
    extra_sheets = [s for s in current_dfs.keys() if s not in _ENGINE_REF.CORE_FLIGHT_SHEETS] if is_core else list(current_dfs.keys())
    if extra_sheets:
        G, _ = _ENGINE_REF._build_custom_kg(
            current_dfs,
            extra_sheets,
            kg_spec.get("inferred_nodes") or {},
            kg_spec.get("inferred_edges") or [],
            kg_spec.get("entity_hubs") or [],
            kg_spec.get("overlaps") or overlaps,
            G=G,
            is_core_flight=is_core,
            column_semantics=col_sem_by_table or None,
        )
    G.graph["column_semantics"] = col_sem_by_table
    G.graph["foreign_keys"] = fk_by_table
    if db_pks_by_table:
        G.graph["primary_keys"] = db_pks_by_table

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

    custom_ontology = [item for item in custom_ontology if item.get("kind") != "kg_spec"]
    custom_ontology.append({"id": "__kg_spec__", "kind": "kg_spec", "kg_spec": kg_spec})

    vectors = _ENGINE_REF.embed_texts([r[3] for r in records], allow_openai=ingest_model.startswith("openai:"))
    state_ref["dfs"] = current_dfs
    state_ref["records"] = records
    state_ref["vectors"] = vectors
    state_ref["G"] = G
    state_ref["custom_ontology"] = custom_ontology
    state_ref["live_db"] = {
        "integration_id": integration_id,
        "engine": engine,
        "row_counts": row_counts,
        "pg_stats": pg_stats_snapshot,
        "table_schemas": table_schemas,
    }

    return {
        "status": "updated",
        "tables_loaded": row_counts,
        "kg_nodes": int(G.number_of_nodes()),
        "kg_edges": int(G.number_of_edges()),
        "storage_backend": f"live:{engine}",
        "ontology": _ENGINE_REF.export_ontology_graph(current_dfs, custom_ontology=custom_ontology),
        "kg": _ENGINE_REF.export_kg_graph(G),
        "summary": f"Incrementally synced {len(tables_to_fetch)} changed table(s) ({len(dropped_tables)} dropped).",
    }


def execute_live_select(integration_id: str, sql: str) -> pd.DataFrame:
    """Execute a read-only SELECT/WITH query directly against the connected live database."""
    saved = _load_saved_connections().get(integration_id)
    if not saved:
        raise RuntimeError(f"Saved connection '{integration_id}' not found.")

    clean_sql = (sql or "").strip().rstrip(";").strip()
    if not clean_sql:
        raise ValueError("Empty SQL query.")
    if not _is_readonly_sql(clean_sql, allow_show_explain=False):
        raise ValueError("Only read-only SELECT/WITH queries are allowed in live query mode.")

    engine = saved["engine"]
    if engine == "postgresql":
        c, _ = _open_pg(saved)
    elif engine == "mssql":
        c = _open_mssql(saved)
    elif engine == "mysql":
        c = _open_mysql(saved)
    elif engine == "oracle":
        c = _open_oracle(saved)
    else:
        raise RuntimeError(f"Unsupported engine '{engine}'.")

    try:
        cur = c.cursor()
        cur.execute(clean_sql)
        if not cur.description:
            return pd.DataFrame()
        cols = [d[0] for d in cur.description]
        fetched = cur.fetchmany(1000)
        rows = [list(r.values()) if isinstance(r, dict) else list(r) for r in fetched]
        return pd.DataFrame(rows, columns=cols)
    finally:
        c.close()


def build_ontology_from_connected_db(
    integration_id: str,
    table_names: Optional[list[str]] = None,
    model_choice: Optional[str] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    """Load tables from the connected database via MCP and rebuild the live Ontology & Knowledge Graph."""
    def _emit(msg: str):
        if progress_cb:
            try:
                progress_cb(msg)
            except Exception:
                pass
    if _STATE_REF is None or _ENGINE_REF is None:
        raise RuntimeError("Ontology runtime is not bound.")

    saved = _load_saved_connections().get(integration_id)
    if not saved:
        raise RuntimeError(f"Saved connection '{integration_id}' not found.")

    engine = saved["engine"]
    dfs: dict[str, pd.DataFrame] = {}
    db_fks_by_table: dict[str, list[dict[str, str]]] = {}
    db_pks_by_table: dict[str, list[str]] = {}

    if engine == "postgresql":
        c, _ = _open_pg(saved)
        list_sql = "SELECT table_schema, table_name FROM information_schema.tables WHERE table_schema NOT IN ('pg_catalog', 'information_schema') AND table_type = 'BASE TABLE' ORDER BY table_schema, table_name"
    elif engine == "mssql":
        c = _open_mssql(saved)
        list_sql = "SELECT TABLE_SCHEMA, TABLE_NAME FROM INFORMATION_SCHEMA.TABLES WHERE TABLE_TYPE = 'BASE TABLE' ORDER BY TABLE_SCHEMA, TABLE_NAME"
    elif engine == "mysql":
        c = _open_mysql(saved)
        list_sql = "SELECT table_schema, table_name FROM information_schema.tables WHERE table_schema = DATABASE() AND table_type = 'BASE TABLE' ORDER BY table_name"
    elif engine == "oracle":
        c = _open_oracle(saved)
        list_sql = "SELECT USER, TABLE_NAME FROM USER_TABLES ORDER BY TABLE_NAME"
    else:
        raise RuntimeError(f"Unsupported engine '{engine}'.")
    quote = lambda s: _quote_ident(engine, s)

    table_row_counts: dict[str, int] = {}
    table_schemas: dict[str, str] = {}
    pg_stats_snapshot: dict[str, dict[str, int]] = {}
    try:
        cur = c.cursor()
        cur.execute(list_sql)
        tbl_rows = cur.fetchall()
        target_rows = []
        for r in tbl_rows:
            vals = _row_values(r)
            schema_n, tbl_n = str(vals[0]), str(vals[1])
            full_name = f"{schema_n}.{tbl_n}" if schema_n else tbl_n
            if table_names and tbl_n not in table_names and full_name not in table_names:
                continue
            target_rows.append((schema_n, tbl_n))
            if schema_n:
                table_schemas[tbl_n] = schema_n

        _emit(f"Discovered {len(target_rows)} table(s) in {saved.get('database') or engine} (live metadata + sample mode)...")
        for idx, (schema_n, tbl_n) in enumerate(target_rows, start=1):
            sample_sql = (
                f"SELECT TOP 50 * FROM {quote(schema_n)}.{quote(tbl_n)}"
                if engine == "mssql"
                else f"SELECT * FROM {quote(schema_n)}.{quote(tbl_n)} FETCH FIRST 50 ROWS ONLY"
                if engine == "oracle"
                else f"SELECT * FROM {quote(schema_n)}.{quote(tbl_n)} LIMIT 50"
            )
            try:
                cur.execute(f"SELECT COUNT(*) FROM {quote(schema_n)}.{quote(tbl_n)}")
                cnt_row = cur.fetchone()
                cnt_val = list(cnt_row.values())[0] if isinstance(cnt_row, dict) else cnt_row[0]
                table_row_counts[tbl_n] = int(cnt_val or 0)
            except Exception:
                table_row_counts[tbl_n] = 0
            try:
                cur.execute(sample_sql)
                cols = [d[0] for d in (cur.description or [])]
                data = cur.fetchall()
                if cols:
                    df_rows = [_row_values(x) for x in data]
                    dfs[tbl_n] = pd.DataFrame(df_rows, columns=cols)
                    if table_row_counts.get(tbl_n, 0) == 0 and df_rows:
                        table_row_counts[tbl_n] = len(df_rows)
                    _emit(f"Sampled table {idx}/{len(target_rows)}: {tbl_n} ({table_row_counts[tbl_n]} total rows)")
            except Exception:
                continue
        if dfs:
            db_fks_by_table, db_pks_by_table = _introspect_db_constraints(cur, engine, list(dfs.keys()))
        if engine == "postgresql":
            pg_stats_snapshot = _fetch_pg_table_stats(cur)
    finally:
        c.close()

    if not dfs:
        raise RuntimeError("No readable tables found in the connected database to build an ontology.")

    ont_report = None
    kg_report = None
    profiler_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "model": "deterministic"}
    desc_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "model": "deterministic"}
    ont_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "model": "deterministic"}
    kg_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "model": "deterministic"}
    postgres_ddl = ""
    schema_summary = []
    try:
        if model_choice and str(model_choice).strip():
            ingest_model = _ENGINE_REF.resolve_model_choice(model_choice)
        else:
            ingest_model = "openai:gpt-4.1-mini" if _ENGINE_REF.is_openai_configured() else f"gemma:{_ENGINE_REF.LOCAL_LLM_MODEL}"
        overlaps = _ENGINE_REF._detect_overlapping_columns(dfs)
        _emit(f"Stage 1: Profiling {len(dfs)} table(s) & generating {engine.upper()} DDL ({ingest_model})...")
        postgres_ddl, schema_summary, table_meta, preview_payload, profiler_usage = _ENGINE_REF._profile_schema_and_ddl(
            dfs, ingest_model, db_engine=engine
        )
        storage_backend = f"live:{engine}"

        llm_col_semantics: dict[str, Any] = {}
        if hasattr(_ENGINE_REF, "_subagent_column_descriptions_parallel"):
            _emit(f"Stage 2A: Describing columns ({ingest_model})...")
            llm_col_semantics, desc_usage, _ = _ENGINE_REF._subagent_column_descriptions_parallel(dfs, ingest_model)
        elif hasattr(_ENGINE_REF, "_subagent_column_describer"):
            _emit(f"Stage 2A: Describing columns ({ingest_model})...")
            llm_col_semantics, desc_usage = _ENGINE_REF._subagent_column_describer(
                dfs, schema_summary, preview_payload, ingest_model
            )

        _emit(f"Stage 2B: Building Ontology cards & rules ({ingest_model})...")
        records, custom_ontology, ont_report, ont_usage = _ENGINE_REF._subagent_ontology_builder(
            dfs,
            schema_summary,
            table_meta,
            postgres_ddl,
            preview_payload,
            overlaps,
            ingest_model,
            llm_col_semantics,
        )
        _emit(f"Built ontology for {len(dfs)} table(s) (in={ont_usage.get('input_tokens', 0)}, out={ont_usage.get('output_tokens', 0)}). Building Knowledge Graph...")
        G, kg_report, kg_usage, kg_spec = _ENGINE_REF._subagent_kg_builder(
            dfs, schema_summary, preview_payload, overlaps, ingest_model
        )

        # Merge declared DB FKs into custom_ontology table cards & compute cardinality
        for card in custom_ontology:
            if card.get("kind") == "table":
                t_id = card["id"]
                if t_id in db_fks_by_table:
                    card["foreign_keys"] = _merge_fk_entries(card.get("foreign_keys", []), db_fks_by_table[t_id])
                if t_id in db_pks_by_table and not card.get("primary_key"):
                    card["primary_key"] = db_pks_by_table[t_id]

        col_sem_by_table = {
            c["id"]: c.get("column_semantics", {})
            for c in custom_ontology
            if c.get("kind") == "table" and c.get("column_semantics")
        }
        fk_by_table = {
            c["id"]: c.get("foreign_keys", [])
            for c in custom_ontology
            if c.get("kind") == "table" and c.get("foreign_keys")
        }
        if hasattr(_ENGINE_REF, "_infer_fk_cardinality"):
            fk_by_table = _ENGINE_REF._infer_fk_cardinality(dfs, fk_by_table)
        else:
            fk_by_table = _infer_fk_cardinality_local(dfs, fk_by_table)
        for card in custom_ontology:
            if card.get("kind") == "table" and card["id"] in fk_by_table:
                card["foreign_keys"] = fk_by_table[card["id"]]

        if col_sem_by_table:
            G, _ = _ENGINE_REF._build_custom_kg(
                dfs,
                list(dfs.keys()),
                kg_spec.get("inferred_nodes", {}),
                kg_spec.get("inferred_edges", []),
                kg_spec.get("entity_hubs", []),
                kg_spec.get("overlaps", []),
                G=_ENGINE_REF.nx.DiGraph() if hasattr(_ENGINE_REF, "nx") else G.__class__(),
                is_core_flight=False,
                column_semantics=col_sem_by_table,
            )
        G.graph["column_semantics"] = col_sem_by_table
        G.graph["foreign_keys"] = fk_by_table
        if db_pks_by_table:
            G.graph["primary_keys"] = db_pks_by_table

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

        _emit(f"Built Knowledge Graph ({G.number_of_nodes()} nodes, {G.number_of_edges()} edges). Generating embeddings...")
        custom_ontology.append({"id": "__kg_spec__", "kind": "kg_spec", "kg_spec": kg_spec})
        vectors = _ENGINE_REF.embed_texts([r[3] for r in records], allow_openai=ingest_model.startswith("openai:"))
        total_usage = _ENGINE_REF._sum_usage(profiler_usage, desc_usage, ont_usage, kg_usage)
        print(
            f"[MCP ONTOLOGY] tables={len(dfs)} ({storage_backend}) kg={G.number_of_nodes()}n/{G.number_of_edges()}e "
            f"profiler(in={profiler_usage.get('input_tokens', 0)}, out={profiler_usage.get('output_tokens', 0)}) "
            f"desc(in={desc_usage.get('input_tokens', 0)}, out={desc_usage.get('output_tokens', 0)}) "
            f"ontology(in={ont_usage.get('input_tokens', 0)}, out={ont_usage.get('output_tokens', 0)}) "
            f"kg(in={kg_usage.get('input_tokens', 0)}, out={kg_usage.get('output_tokens', 0)}) "
            f"total(in={total_usage['input_tokens']}, out={total_usage['output_tokens']}, total={total_usage['total_tokens']})"
        )
    except Exception as agent_exc:
        print(f"[MCP Ontology] Agentic builder fallback ({agent_exc}); building deterministic Ontology & KG from DB schema/rows.")
        import networkx as nx
        import numpy as np

        storage_backend = f"mcp:{engine}"
        custom_ontology = []
        records = []
        G = nx.DiGraph()
        db_node_id = f"db:{saved.get('database') or engine}"
        G.add_node(db_node_id, type="Entity", label=str(saved.get("database") or engine))

        overlaps = _ENGINE_REF._detect_overlapping_columns(dfs) if hasattr(_ENGINE_REF, "_detect_overlapping_columns") else []
        overlap_fks_by_table: dict[str, list[dict[str, Any]]] = {}
        for ov in overlaps:
            if isinstance(ov, dict) and ov.get("from_table") and ov.get("to_table") and ov.get("column"):
                overlap_fks_by_table.setdefault(ov["from_table"], []).append({
                    "column": ov["column"],
                    "ref_table": ov["to_table"],
                    "ref_column": ov.get("ref_column", ov["column"]),
                    "source": "overlap",
                })

        fk_by_table: dict[str, list[dict[str, Any]]] = {}
        for tbl_name in dfs:
            merged_fks = _merge_fk_entries(db_fks_by_table.get(tbl_name, []), overlap_fks_by_table.get(tbl_name, []))
            if merged_fks:
                fk_by_table[tbl_name] = merged_fks
        if hasattr(_ENGINE_REF, "_infer_fk_cardinality"):
            fk_by_table = _ENGINE_REF._infer_fk_cardinality(dfs, fk_by_table)
        else:
            fk_by_table = _infer_fk_cardinality_local(dfs, fk_by_table)

        col_sem_by_table: dict[str, dict[str, dict[str, Any]]] = {}
        for tbl_name, df in dfs.items():
            tbl_node_id = f"table:{tbl_name}"
            G.add_node(tbl_node_id, type="Table", label=tbl_name, rows=int(len(df)))
            G.add_edge(db_node_id, tbl_node_id, relation="HAS_TABLE")
            cols_str = ", ".join(f"{c} ({df[c].dtype})" for c in df.columns[:12])
            t_col_sem = {
                str(c): {
                    "full_form": str(c).replace("_", " "),
                    "meaning": f"Column {c} ({df[c].dtype}) in {tbl_name}",
                    "synonyms": [str(c)],
                }
                for c in df.columns
            }
            col_sem_by_table[tbl_name] = t_col_sem
            t_fks = fk_by_table.get(tbl_name, [])
            custom_ontology.append({
                "id": tbl_name,
                "kind": "table",
                "label": tbl_name,
                "name": tbl_name,
                "type": "Table",
                "description": f"Database table {tbl_name} ({len(df)} rows). Columns: {cols_str}",
                "columns": [str(c) for c in df.columns],
                "primary_key": db_pks_by_table.get(tbl_name, []),
                "foreign_keys": t_fks,
                "column_semantics": t_col_sem,
            })
            records.append((tbl_name, "table", tbl_name, f"{tbl_name}: {cols_str}"))

            # Add sample entity nodes from first 20 rows (first non-null text/id column)
            for idx, row in df.head(20).iterrows():
                row_label = str(row.iloc[0]) if len(row) > 0 else f"row_{idx}"
                row_id = f"{tbl_name}:{row_label}:{idx}"
                G.add_node(row_id, type="Entity", label=row_label[:40], table=tbl_name)
                G.add_edge(tbl_node_id, row_id, relation="CONTAINS_ROW")

        G.graph["column_semantics"] = col_sem_by_table
        G.graph["foreign_keys"] = fk_by_table
        if db_pks_by_table:
            G.graph["primary_keys"] = db_pks_by_table

        vectors = np.zeros((len(records), 768), dtype=np.float64)

    _STATE_REF["excel_path"] = f"mcp://{integration_id}"
    _STATE_REF["source_paths"] = [f"mcp://{integration_id}"]
    _STATE_REF["live_db"] = {
        "integration_id": integration_id,
        "engine": engine,
        "row_counts": table_row_counts,
        "pg_stats": pg_stats_snapshot,
        "table_schemas": table_schemas,
    }
    _STATE_REF["dfs"] = dfs
    _STATE_REF["records"] = records
    _STATE_REF["vectors"] = vectors
    _STATE_REF["G"] = G
    _STATE_REF["custom_ontology"] = custom_ontology
    if ont_report and ont_report.get("suggested_questions"):
        _STATE_REF["sample_questions"] = ont_report.get("suggested_questions", [])[:5]

    total_usage = _ENGINE_REF._sum_usage(profiler_usage, desc_usage, ont_usage, kg_usage)
    token_usage = {
        "schema_profiler": profiler_usage,
        "ontology_builder": ont_usage,
        "kg_builder": kg_usage,
        "total": total_usage,
    }
    token_summary = (
        f"\nTokens — Schema Profiler: in={profiler_usage.get('input_tokens', 0)}, out={profiler_usage.get('output_tokens', 0)} | "
        f"Ontology: in={ont_usage.get('input_tokens', 0)}, out={ont_usage.get('output_tokens', 0)} | "
        f"KG: in={kg_usage.get('input_tokens', 0)}, out={kg_usage.get('output_tokens', 0)} | "
        f"Total: in={total_usage['input_tokens']}, out={total_usage['output_tokens']}"
    )

    return {
        "status": "updated",
        "tables_loaded": table_row_counts or {k: int(len(v)) for k, v in dfs.items()},
        "kg_nodes": int(G.number_of_nodes()),
        "kg_edges": int(G.number_of_edges()),
        "storage_backend": storage_backend,
        "ontology": _ENGINE_REF.export_ontology_graph(dfs, custom_ontology=custom_ontology),
        "kg": _ENGINE_REF.export_kg_graph(G),
        "token_usage": token_usage,
        "ingestion_report": {
            "db_engine": engine,
            "postgres_ddl": postgres_ddl,
            "schema_summary": schema_summary,
            "subagent_ontology": ont_report,
            "subagent_kg": kg_report,
            "storage_backend": storage_backend,
            "token_usage": token_usage,
        },
        "summary": (
            f"Built Ontology & Knowledge Graph from **{len(dfs)}** database tables "
            f"({G.number_of_nodes()} KG nodes, {G.number_of_edges()} KG edges)."
            f"{token_summary}"
        ),
    }


# ── Register MCP Tools on Embedded MCP Server ────────────────────────────────

EMBEDDED_MCP_SERVER.register_tool(
    McpToolDef(
        name="mcp_db_inspect_permissions",
        description="Connects to PostgreSQL, MSSQL, MySQL, or Oracle and inspects effective user permissions.",
        input_schema={"type": "object", "properties": {"connection": {"type": "object"}}, "required": ["connection"]},
        is_mutative=False,
        handler=lambda args: {"content": [{"type": "text", "text": json.dumps(run_db_permission_inspection(args["connection"]))}], "isError": False},
    )
)

EMBEDDED_MCP_SERVER.register_tool(
    McpToolDef(
        name="mcp_db_query_integration",
        description="Executes DBA operations and natural-language queries on a connected database.",
        input_schema={"type": "object", "properties": {"integrationId": {"type": "string"}, "question": {"type": "string"}, "history": {"type": "array"}}, "required": ["integrationId", "question"]},
        is_mutative=True,
        handler=lambda args: {
            "content": [{"type": "text", "text": _execute_sql_for_integration(_load_saved_connections()[args["integrationId"]], args["question"], args.get("history") or [])}],
            "isError": False,
        },
    )
)

EMBEDDED_MCP_SERVER.register_tool(
    McpToolDef(
        name="mcp_db_build_ontology",
        description="Profiles tables from the connected database and builds the Ontology & Knowledge Graph.",
        input_schema={"type": "object", "properties": {"integrationId": {"type": "string"}, "tableNames": {"type": "array"}, "modelChoice": {"type": "string"}}, "required": ["integrationId"]},
        is_mutative=True,
        handler=lambda args: {"content": [{"type": "text", "text": json.dumps(build_ontology_from_connected_db(args["integrationId"], args.get("tableNames"), args.get("modelChoice")))}], "isError": False},
    )
)


def handle_nlp_db_turn(
    message: str,
    draft_id: Optional[str] = None,
    draft_connection: Optional[dict[str, Any]] = None,
    connected_integration_id: Optional[str] = None,
    history: Optional[list[dict[str, str]]] = None,
    model_choice: Optional[str] = None,
) -> dict[str, Any]:
    masked_msg = mask_sensitive_input(message)
    manager = McpClientManager.get_instance(EMBEDDED_MCP_SERVER)

    is_new_conn = bool(_parse_uri(message)) or bool(
        re.search(r"\bconnect\s+(?:to\s+)?(?:postgres|postgresql|pg|mysql|mariadb|mssql|sql\s*server|oracle)\b", message, re.I)
    )

    # Follow-up on connected DB via McpClientManager
    if connected_integration_id and not is_new_conn:
        if not any(t["serverId"] == connected_integration_id for t in manager.list_all_available_tools()):
            manager.register_server(connected_integration_id, f"DB MCP ({connected_integration_id})", "/api/mcp", get_internal_mcp_auth_header())

        # If user asks to create/build ontology from this DB data
        if re.search(r"\b(create|build|generate|update)\b.*\bontology\b", message, re.I):
            res = manager.execute_tool(
                connected_integration_id,
                "mcp_db_build_ontology",
                {"integrationId": connected_integration_id, "modelChoice": model_choice},
            )
            text = "\n".join(c.get("text", "") for c in res.get("content", []))
            if res.get("isError"):
                raise RuntimeError(text)
            ont_res = json.loads(text)
            return {
                "status": "connected",
                "assistantMessage": ont_res["summary"],
                "maskedUserMessage": masked_msg,
                "integrationId": connected_integration_id,
                "ontologyBuilt": True,
                "ontologyResult": ont_res,
            }

        # Guard: if user asked to update ontology metadata/description/aliases, do not mutate the DB
        if re.search(r"\b(ontology|data\s*sheet|datasheet|description|alias|meaning)\b", message, re.I) and re.search(
            r"\b(rename|update|change|set|add|edit|modify|describe)\b", message, re.I
        ):
            return {
                "status": "connected",
                "assistantMessage": (
                    "Ontology-only edits (renaming/aliasing columns or updating descriptions in the ontology) "
                    "should be run in the main **Ask** bar so your database stays untouched."
                ),
                "maskedUserMessage": masked_msg,
                "integrationId": connected_integration_id,
            }

        saved_conn = _load_saved_connections().get(connected_integration_id)
        if not saved_conn:
            raise RuntimeError(f"Saved connection '{connected_integration_id}' not found.")
        text, has_mutation, _ = _execute_sql_for_integration_with_meta(
            saved_conn, message, history or [], model_choice=model_choice
        )
        resp_payload: dict[str, Any] = {
            "status": "connected",
            "assistantMessage": text,
            "maskedUserMessage": masked_msg,
            "integrationId": connected_integration_id,
        }
        if has_mutation and _STATE_REF is not None and _ENGINE_REF is not None:
            if _STATE_REF.get("dfs") and _STATE_REF.get("records"):
                ont_res = sync_ontology_incremental(
                    connected_integration_id, _STATE_REF, model_choice=model_choice
                )
            else:
                ont_res = build_ontology_from_connected_db(
                    connected_integration_id, model_choice=model_choice
                )
            resp_payload["assistantMessage"] = (
                f"{text}\n\n*(Ontology & Knowledge Graph automatically synced: "
                f"{ont_res.get('kg_nodes', 0)} KG nodes, {ont_res.get('kg_edges', 0)} edges.)*"
            )
            resp_payload["ontologyBuilt"] = True
            resp_payload["ontologyResult"] = ont_res
            resp_payload["keepModalOpen"] = True
        return resp_payload

    # Onboarding / extraction turn
    base_draft = None
    if draft_id and draft_id in _DRAFTS:
        conn_d, exp = _DRAFTS[draft_id]
        if time.time() < exp:
            base_draft = conn_d
        else:
            _DRAFTS.pop(draft_id, None)
    if base_draft is None:
        base_draft = draft_connection

    extracted = extract_nlp_db_connection(message, base_draft, history)
    missing = extracted.get("missingFields") or []
    if missing:
        next_id = draft_id or f"draft_{uuid.uuid4().hex[:10]}"
        _DRAFTS[next_id] = (extracted, time.time() + _DRAFT_TTL_SEC)
        return {
            "status": "needs_info",
            "draftId": next_id,
            "assistantMessage": _build_clarification(extracted, missing),
            "maskedUserMessage": masked_msg,
            "extractedConnection": {**extracted, "password": "••••••" if extracted.get("password") else None},
            "missingFields": missing,
        }

    engine = extracted["engine"]
    slug = re.sub(r"[^a-z0-9]+", "_", (extracted.get("database") or extracted.get("host") or engine).lower()).strip("_")[:32]
    integration_id = f"mcp_db_{engine}_{slug or 'default'}"

    reg = manager.register_server(
        server_id=integration_id,
        name=f"{engine.upper()} ({extracted.get('database')})",
        endpoint_url=extracted.get("mcpEndpointUrl") or "/api/mcp",
        auth_header=get_internal_mcp_auth_header(),
    )
    if not reg.get("success"):
        raise RuntimeError(reg.get("error") or "Failed to register MCP server")

    res = manager.execute_tool(integration_id, "mcp_db_inspect_permissions", {"connection": extracted})
    text = "\n".join(c.get("text", "") for c in res.get("content", []))
    if res.get("isError"):
        raise RuntimeError(text)

    report = json.loads(text)
    if draft_id:
        _DRAFTS.pop(draft_id, None)

    _save_connection(
        integration_id,
        {
            "id": integration_id,
            "name": f"{engine.upper()} — {report['databaseName']}",
            "engine": engine,
            "host": extracted.get("host"),
            "port": extracted.get("port"),
            "database": report["databaseName"],
            "username": extracted.get("username"),
            "password": extracted.get("password"),
            "accessLevel": report["accessLevel"],
            "privileges": report["privileges"],
        },
    )

    return {
        "status": "connected",
        "assistantMessage": report["summaryText"],
        "maskedUserMessage": masked_msg,
        "extractedConnection": {**extracted, "password": "••••••" if extracted.get("password") else None},
        "integrationId": integration_id,
        "permissionReport": report,
    }
