"""Unified FastAPI web explorer, DuckDB query API and Sphinx documentation server."""

from __future__ import annotations

from contextlib import asynccontextmanager, contextmanager
import html
import logging
import os
from pathlib import Path
from threading import BoundedSemaphore
import time
from typing import Any, Optional
import uuid

from synrxn import __version__
from synrxn.access.database import Database, open_database
from synrxn.access.query import _quote_identifier

LOGGER = logging.getLogger("synrxn.access.web")
STATIC_DIR = Path(__file__).resolve().parent / "static"
SPLIT_CANDIDATES = ("split", "proposed_split", "source_split", "upstream_split", "full_panel_split")
CHEM_COLUMN_HINTS = (
    "reaction_smiles", "canonical_reaction_smiles", "raw_reaction_smiles", "rxn_smiles",
    "mapped_rxn", "mapped_smiles", "rsmi", "smiles", "product_smiles", "products",
    "reactant_smiles", "reactants", "substrate_smiles",
)


# The row endpoints read repeated filters from the query string, so the API schema needs them spelled out.
FILTER_PARAMETER = {"parameters": [{
    "name": "filter", "in": "query", "required": False,
    "description": "Keep rows where a column has this value, as column=value. Can be repeated",
    "schema": {"type": "array", "items": {"type": "string"}},
}]}


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in (here.parent, *here.parents):
        if (parent / "pyproject.toml").is_file() and (parent / "synrxn").is_dir():
            return parent
    return Path.cwd()


def resolve_default_database(explicit: str | Path | None = None) -> Path | None:
    """Locate a local SynRXN DuckDB file from configuration or standard cache paths.

    :param explicit: Explicit database path override.
    :return: Resolved path to ``synrxn.duckdb`` if found, otherwise ``None``.
    """
    raw = explicit or os.environ.get("SYNRXN_DATABASE")
    if raw:
        return Path(raw).expanduser().resolve()
    root = _find_repo_root()
    candidates = (
        Path.cwd() / "synrxn.duckdb",
        root / "synrxn.duckdb",
        root / ".cache/synrxn/releases/1.5.0/mapping-panels-full/synrxn.duckdb",
        root / ".cache/synrxn/releases/1.5.0/mapping-panels/synrxn.duckdb",
        root / ".cache/synrxn/releases/1.5.0/main/synrxn.duckdb",
        root / ".cache/synrxn/docs-release-storage-check/synrxn.duckdb",
        root / ".cache/synrxn/families-release-check/synrxn.duckdb",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def resolve_default_docs_dir(explicit: str | Path | None = None) -> Path | None:
    """Locate built Sphinx HTML documentation directory if available.

    :param explicit: Explicit documentation directory override.
    :return: Resolved path to built HTML docs if ``index.html`` exists, else ``None``.
    """
    raw = explicit or os.environ.get("SYNRXN_DOCS_DIR")
    if raw:
        candidate = Path(raw).expanduser().resolve()
        return candidate if (candidate / "index.html").is_file() else None
    root = _find_repo_root()
    for rel in ("doc/_build/html", "docs/_build/html", "docs/build/html"):
        candidate = root / rel
        if (candidate / "index.html").is_file():
            return candidate.resolve()
    return None


def _detect_chem_columns(columns: list[str]) -> list[str]:
    lower_map = {col.lower(): col for col in columns}
    found = [lower_map[hint] for hint in CHEM_COLUMN_HINTS if hint in lower_map]
    for col in columns:
        low = col.lower()
        if col not in found and ("smiles" in low or "rxn" in low or "smarts" in low):
            found.append(col)
    return found


def _parse_filters(raw_filters: list[str]) -> dict[str, Any]:
    parsed: dict[str, list[str]] = {}
    for item in raw_filters:
        if "=" not in item:
            raise ValueError("filter must use column=value syntax")
        col, val = item.split("=", 1)
        col = col.strip()
        if not col:
            raise ValueError("filter column name cannot be empty")
        parsed.setdefault(col, []).append(val)
    return {col: vals[0] if len(vals) == 1 else vals for col, vals in parsed.items()}


def _build_where_clause(
    schema: dict[str, str],
    filters: dict[str, Any],
    search_query: str | None,
    split_filter: tuple[str, str] | None = None,
) -> tuple[str, list[Any]]:
    unknown = set(filters) - set(schema)
    if unknown:
        raise KeyError(f"Unknown filter columns: {sorted(unknown)}")
    clauses: list[str] = []
    params: list[Any] = []
    if split_filter is not None:
        clauses.append(f"{_quote_identifier(split_filter[0])} IS NOT DISTINCT FROM ?")
        params.append(split_filter[1])
    for col, value in filters.items():
        ident = _quote_identifier(col)
        if isinstance(value, list):
            placeholders = ", ".join("?" for _ in value)
            clauses.append(f"CAST({ident} AS VARCHAR) IN ({placeholders})")
            params.extend(str(v) for v in value)
        elif value == "":
            clauses.append(f"({ident} IS NULL OR CAST({ident} AS VARCHAR) = '')")
        else:
            clauses.append(f"CAST({ident} AS VARCHAR) = ?")
            params.append(str(value))
    if search_query and search_query.strip():
        needle = f"%{search_query.strip()}%"
        searchable = [
            col for col, dtype in schema.items()
            if any(tag in dtype.upper() for tag in ("CHAR", "TEXT", "STRING", "JSON"))
        ][:14] or list(schema)[:8]
        if searchable:
            or_parts = [f"CAST({_quote_identifier(col)} AS VARCHAR) ILIKE ?" for col in searchable]
            clauses.append("(" + " OR ".join(or_parts) + ")")
            params.extend([needle] * len(searchable))
    where_sql = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    return where_sql, params


def _query_selection_page(
    cursor,
    relation: str,
    *,
    columns: list[str] | None,
    filters: dict[str, Any],
    search_query: str | None,
    split_filter: tuple[str, str] | None,
    order_by: str | None,
    descending: bool,
    limit: int,
    offset: int,
) -> dict[str, Any]:
    rel_info = cursor.sql(f"SELECT * FROM {relation} LIMIT 0")
    schema = dict(zip(rel_info.columns, map(str, rel_info.types)))
    selected = columns or list(schema)
    if not selected:
        raise ValueError("Select at least one column")
    unknown = set(selected) - set(schema)
    if order_by and order_by not in schema:
        unknown.add(order_by)
    if unknown:
        raise KeyError(f"Unknown columns: {sorted(unknown)}")
    base_where, base_params = _build_where_clause(schema, {}, None, split_filter)
    total_rows = cursor.execute(f"SELECT count(*) FROM {relation}{base_where}", base_params).fetchone()[0]
    where_sql, params = _build_where_clause(schema, filters, search_query, split_filter)
    matched_rows = (
        total_rows if (where_sql == base_where and params == base_params)
        else cursor.execute(f"SELECT count(*) FROM {relation}{where_sql}", params).fetchone()[0]
    )
    proj = ", ".join(_quote_identifier(col) for col in selected)
    sql = f"SELECT {proj} FROM {relation}{where_sql}"
    if order_by:
        direction = "DESC" if descending else "ASC"
        ident = _quote_identifier(order_by)
        keys = [f"{ident} {direction} NULLS LAST"]
        if schema[order_by] == "VARCHAR":
            # Source tables store numbers as text: order those by value, ahead of any other text.
            number = f"TRY_CAST({ident} AS DOUBLE)"
            keys.insert(0, f"CASE WHEN NOT isnan({number}) THEN {number} END {direction} NULLS LAST")
        sql += f" ORDER BY {', '.join(keys)}"
    sql += " LIMIT ? OFFSET ?"
    frame = cursor.execute(sql, [*params, limit, offset]).fetchdf()
    clean = frame.astype(object).where(frame.notna(), None)
    rows = [
        {k: (v.item() if hasattr(v, "item") and not isinstance(v, (bytes, bytearray)) else v)
         for k, v in rec.items()}
        for rec in clean.to_dict("records")
    ]
    return {
        "schema": [{"name": name, "type": dtype} for name, dtype in schema.items()],
        "chem_columns": _detect_chem_columns(list(schema)),
        "selected_columns": selected,
        "total_rows": int(total_rows),
        "matched_rows": int(matched_rows),
        "limit": limit,
        "offset": offset,
        "rows": rows,
    }


def _split_breakdown(cursor, relation: str, columns: list[str]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for col in columns:
        ident = _quote_identifier(col)
        rows = cursor.execute(
            f"SELECT COALESCE(CAST({ident} AS VARCHAR), '(unassigned)') AS s, count(*) "
            f"FROM {relation} GROUP BY 1 ORDER BY 2 DESC LIMIT 20"
        ).fetchall()
        out[col] = {str(label): int(count) for label, count in rows}
    return out


def _svg_placeholder(message: str, width: int, height: int, theme: str) -> str:
    fg = "#9ca3af" if theme == "dark" else "#475569"
    bg = "#101524" if theme == "dark" else "#f8fafc"
    safe = html.escape(message[:90])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
        f'<rect width="100%" height="100%" rx="8" fill="{bg}"/>'
        f'<text x="50%" y="50%" dominant-baseline="middle" text-anchor="middle" '
        f'fill="{fg}" font-family="sans-serif" font-size="13">{safe}</text></svg>'
    )


def render_chemical_svg(smiles: str, *, width: int = 560, height: int = 190, theme: str = "dark") -> str:
    """Render a reaction SMILES or molecule SMILES string to SVG via RDKit.

    :param smiles: Reaction SMILES (``A>>B`` or ``A>agent>B``) or molecule SMILES.
    :param width: SVG canvas width in pixels.
    :param height: SVG canvas height in pixels.
    :param theme: Visual palette, ``"dark"`` or ``"light"``.
    :return: Rendered SVG markup.
    """
    text = (smiles or "").strip()
    if not text:
        return _svg_placeholder("Empty chemical string", width, height, theme)
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from rdkit.Chem.Draw import rdMolDraw2D
    except ImportError:
        return _svg_placeholder("RDKit is not installed in this environment", width, height, theme)

    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    if ">" in text:
        # RDKit ignores its font size options for reactions; less padding is what enlarges the labels.
        opts.padding = 0.01
    if theme == "dark":
        rdMolDraw2D.SetDarkMode(opts)
        opts.setBackgroundColour((0.063, 0.082, 0.141, 0.0))
        opts.setSymbolColour((0.92, 0.95, 0.98))
    else:
        opts.setBackgroundColour((1.0, 1.0, 1.0, 0.0))

    try:
        if ">" in text:
            rxn = AllChem.ReactionFromSmarts(text, useSmiles=True)
            if rxn is None or (rxn.GetNumReactantTemplates() == 0 and rxn.GetNumProductTemplates() == 0):
                return _svg_placeholder("Could not parse reaction SMILES", width, height, theme)
            drawer.DrawReaction(rxn)
        else:
            mol = Chem.MolFromSmiles(text)
            if mol is None:
                return _svg_placeholder("Could not parse molecule SMILES", width, height, theme)
            rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
        drawer.FinishDrawing()
        svg = drawer.GetDrawingText()
        if theme == "dark":
            svg = svg.replace("#000000", "#e5e7eb").replace("stroke:#000000", "stroke:#e5e7eb")
        return svg
    except Exception:
        return _svg_placeholder("Unable to render 2D depiction", width, height, theme)


def _compute_catalog_summary(db: Database, docs_available: bool) -> dict[str, Any]:
    families = db.families()
    tasks = db.tasks()
    tables = db.tables()
    panels = db.panels()
    bindings = db._rows(
        "SELECT namespace, table_key, family_id, task_id, role, counting_unit FROM catalog.task_table_bindings"
    )
    tasks_by_family: dict[str, int] = {}
    for item in tasks:
        fam = item["family_id"]
        tasks_by_family[fam] = tasks_by_family.get(fam, 0) + 1
    panels_by_task: dict[str, int] = {}
    for pan in panels:
        panels_by_task[pan["task"]] = panels_by_task.get(pan["task"], 0) + 1

    admitted_keys = {(t["namespace"], t["table_key"]): t for t in tables if t.get("release_admitted")}
    fam_tables: dict[str, set[tuple[str, str]]] = {}
    task_tables: dict[str, set[tuple[str, str]]] = {}
    for b in bindings:
        key = (b["namespace"], b["table_key"])
        if key in admitted_keys:
            fam_tables.setdefault(b["family_id"], set()).add(key)
            task_tables.setdefault(b["task_id"], set()).add(key)

    stored_rows = sum(int(t.get("stored_rows") or 0) for t in admitted_keys.values())
    readable_tables = sum(1 for t in admitted_keys.values() if db._readable(t))
    licenses: dict[str, int] = {}
    for t in admitted_keys.values():
        lic = t.get("effective_license_expression") or "Unspecified"
        licenses[lic] = licenses.get(lic, 0) + 1

    enriched_families = [
        {
            "family_id": f["family_id"],
            "title": f.get("title") or f["family_id"],
            "task_count": tasks_by_family.get(f["family_id"], 0),
            "table_count": len(fam_tables.get(f["family_id"], ())),
            "stored_rows": sum(
                int(admitted_keys[k].get("stored_rows") or 0) for k in fam_tables.get(f["family_id"], ())
            ),
            "metadata": f.get("metadata_json") or {},
        }
        for f in families
    ]
    enriched_tasks = [
        {
            "task_id": t["task_id"],
            "family_id": t["family_id"],
            "title": t.get("title") or t["task_id"],
            "table_count": len(task_tables.get(t["task_id"], ())),
            "panel_count": panels_by_task.get(t["task_id"], 0),
            "metadata": t.get("metadata_json") or {},
        }
        for t in tasks
    ]
    return {
        "version": __version__,
        "docs_available": docs_available,
        "build_info": db.info,
        "counts": {
            "families": len(families),
            "tasks": len(tasks),
            "admitted_tables": len(admitted_keys),
            "readable_tables": readable_tables,
            "total_tables": len(tables),
            "panels": len(panels),
            "stored_rows": stored_rows,
            "bindings": len(bindings),
        },
        "licenses": dict(sorted(licenses.items(), key=lambda kv: (-kv[1], kv[0]))),
        "families": enriched_families,
        "tasks": enriched_tasks,
    }


def _filter_table_items(
    items: list[dict[str, Any]],
    *,
    namespace: str | None,
    license_expr: str | None,
    search: str | None,
    readable_fn,
) -> list[dict[str, Any]]:
    needle = search.strip().lower() if search and search.strip() else None
    results = []
    for item in items:
        if namespace and item.get("namespace") != namespace:
            continue
        if license_expr and item.get("effective_license_expression") != license_expr:
            continue
        if needle:
            haystack = " ".join(
                str(item.get(k) or "")
                for k in ("namespace", "table_key", "title", "effective_license_expression", "role", "counting_unit")
            ).lower()
            if needle not in haystack:
                continue
        entry = dict(item)
        entry["readable"] = bool(readable_fn(item))
        results.append(entry)
    return results


def _register_api_aliases(app) -> None:
    from fastapi.routing import APIRoute

    for route in tuple(app.routes):
        if not isinstance(route, APIRoute):
            continue
        if not route.path.startswith("/api/v1/"):
            continue
        alias = "/api" + route.path[len("/api/v1"):]
        app.add_api_route(
            alias,
            route.endpoint,
            methods=sorted(route.methods or ()),
            response_class=route.response_class,
            include_in_schema=False,
            name=f"compat_{route.name}",
        )


def _register_catalog_routes(app, db: Database, summary_cache: dict[str, Any]) -> None:
    from fastapi import HTTPException, Query

    @app.get("/health", include_in_schema=False)
    @app.get(
        "/api/v1/health", tags=["operations"], summary="Service status",
        description="The version, the database schema and the catalog counts.",
    )
    async def health():
        return {
            "status": "ready",
            "version": __version__,
            "docs_available": summary_cache["docs_available"],
            "storage_mode": db.info.get("storage_mode", "unknown"),
            "schema": db.info.get("schema"),
            "counts": summary_cache["counts"],
        }

    @app.get(
        "/api/v1/summary", tags=["catalog"], summary="Everything in the catalog",
        description="Counts, licenses, families and tasks in one response. The explorer loads it first.",
    )
    async def summary():
        return summary_cache

    @app.get(
        "/api/v1/families", tags=["catalog"], summary="List task families",
        description="The 12 families with their number of tasks, tables and rows.",
    )
    async def families():
        return {"count": len(summary_cache["families"]), "items": summary_cache["families"]}

    @app.get(
        "/api/v1/tasks", tags=["catalog"], summary="List tasks",
        description="The 40 tasks with their family and the tables they use.",
    )
    async def tasks(
        family: Optional[str] = Query(
            None, description="Family ID, as listed by /api/v1/families", examples=["physics"],
        ),
    ):
        items = [t for t in summary_cache["tasks"] if family is None or t["family_id"] == family]
        return {"count": len(items), "items": items}

    @app.get(
        "/api/v1/tables", tags=["catalog"], summary="List datasets",
        description="Use the namespace and table_key of a result to read its rows.",
    )
    async def tables(
        family: Optional[str] = Query(None, description="Family ID, as listed by /api/v1/families"),
        task: Optional[str] = Query(
            None, description="Task ID, as listed by /api/v1/tasks", examples=["activation_barrier"],
        ),
        namespace: Optional[str] = Query(None, description="Collection, such as canonical"),
        license_expr: Optional[str] = Query(None, alias="license", description="Exact license, such as CC-BY-4.0"),
        admitted: Optional[bool] = Query(True, description="True lists the released tables, false the others"),
        search: Optional[str] = Query(None, description="Text in the title, key, license or role"),
        limit: int = Query(250, ge=1, le=1_000, description="Most results to return"),
    ):
        raw = db.tables(family=family, task=task, admitted=admitted)
        filtered = _filter_table_items(
            raw, namespace=namespace, license_expr=license_expr, search=search, readable_fn=db._readable
        )
        return {"count": len(filtered), "items": filtered[:limit]}

    @app.get(
        "/api/v1/panels", tags=["panels"], summary="List evaluation panels",
        description="A panel is a dataset prepared for one task, with its target column and splits.",
    )
    async def panels(
        family: Optional[str] = Query(None, description="Family ID, as listed by /api/v1/families"),
        task: Optional[str] = Query(
            None, description="Task ID, as listed by /api/v1/tasks", examples=["activation_barrier"],
        ),
    ):
        items = db.panels(family=family, task=task)
        return {"count": len(items), "items": items}

    @app.get(
        "/api/v1/render/svg", tags=["chemistry"], summary="Draw a molecule or reaction",
        description="Returns an SVG image drawn with RDKit.",
    )
    async def render_svg(
        smiles: str = Query(
            ..., min_length=1, max_length=4_000, description="Molecule or reaction SMILES",
            examples=["CC(=O)O.OCC>>CC(=O)OCC.O"],
        ),
        width: int = Query(default=560, ge=120, le=1_600, description="Width in pixels"),
        height: int = Query(default=190, ge=80, le=1_000, description="Height in pixels"),
        theme: str = Query(default="dark", pattern="^(dark|light)$", description="dark or light", examples=["light"]),
    ):
        from fastapi.responses import Response

        if theme not in ("dark", "light"):
            raise HTTPException(status_code=422, detail="theme must be dark or light")
        svg = render_chemical_svg(smiles, width=width, height=height, theme=theme)
        return Response(content=svg, media_type="image/svg+xml")


def _parse_request_filters(request) -> dict[str, Any]:
    from fastapi import HTTPException

    try:
        return _parse_filters(request.query_params.getlist("filter"))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _register_table_routes(app, db: Database, run_cursor, max_page_size: int) -> None:
    from fastapi import HTTPException, Query, Request

    @app.get(
        "/api/v1/table", tags=["records"], summary="Describe a dataset",
        description="Metadata, columns, split sizes and the tasks that use the dataset.",
    )
    async def table_detail(
        namespace: str = Query(..., description="Collection of the dataset", examples=["canonical"]),
        table_key: str = Query(..., description="Key of the dataset within its collection", examples=["property/rdb7"]),
    ):
        entries = db._rows(
            "SELECT * FROM catalog.dataset_tables WHERE namespace = ? AND table_key = ?",
            [namespace, table_key],
        )
        if not entries:
            raise HTTPException(status_code=404, detail=f"Unknown table {namespace}:{table_key}")
        meta = dict(entries[0])
        readable = bool(db._readable(meta))
        meta["readable"] = readable
        bindings = db._rows(
            "SELECT b.*, t.title AS task_title FROM catalog.task_table_bindings b "
            "LEFT JOIN catalog.tasks t ON t.task_id = b.task_id "
            "WHERE b.namespace = ? AND b.table_key = ? ORDER BY b.family_id, b.task_id",
            [namespace, table_key],
        )
        schema_items: list[dict[str, str]] = []
        chem_cols: list[str] = []
        splits: dict[str, dict[str, int]] = {}
        if readable:
            relation = f"data.{_quote_identifier(meta['view_name'])}"
            with run_cursor() as cursor:
                rel = cursor.sql(f"SELECT * FROM {relation} LIMIT 0")
                schema = dict(zip(rel.columns, map(str, rel.types)))
                schema_items = [{"name": k, "type": v} for k, v in schema.items()]
                chem_cols = _detect_chem_columns(list(schema))
                present_splits = [col for col in SPLIT_CANDIDATES if col in schema]
                if present_splits:
                    splits = _split_breakdown(cursor, relation, present_splits)
        return {
            "table": meta,
            "bindings": bindings,
            "schema": schema_items,
            "chem_columns": chem_cols,
            "splits": splits,
        }

    @app.get(
        "/api/v1/table/rows", tags=["records"], summary="Read rows of a dataset",
        description="Search, filter, sort and page through the rows.",
        openapi_extra=FILTER_PARAMETER,
    )
    async def table_rows(
        request: Request,
        namespace: str = Query(..., description="Collection of the dataset", examples=["canonical"]),
        table_key: str = Query(..., description="Key of the dataset within its collection", examples=["property/rdb7"]),
        columns: Optional[str] = Query(None, description="Columns to return, separated by commas. All if empty"),
        q: Optional[str] = Query(None, description="Text to find in the text columns"),
        order_by: Optional[str] = Query(None, description="Column to sort by"),
        descending: bool = Query(False, description="Sort from high to low"),
        limit: Optional[int] = Query(None, ge=1, description="Rows to return, 25 if empty", examples=[3]),
        offset: int = Query(0, ge=0, description="Rows to skip"),
    ):
        limit = limit or min(25, max_page_size)
        if limit > max_page_size:
            raise HTTPException(status_code=422, detail=f"limit exceeds maximum {max_page_size}")
        try:
            selection = db.table(namespace, table_key)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc
        filters = _parse_request_filters(request)
        col_list = [c for c in (columns or "").split(",") if c] or None
        try:
            with run_cursor() as cursor:
                page = _query_selection_page(
                    cursor,
                    selection._relation,
                    columns=col_list,
                    filters=filters,
                    search_query=q,
                    split_filter=None,
                    order_by=order_by,
                    descending=descending,
                    limit=limit,
                    offset=offset,
                )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"namespace": namespace, "table_key": table_key, **page}


def _register_panel_routes(app, db: Database, run_cursor, max_page_size: int) -> None:
    from fastapi import HTTPException, Query, Request

    @app.get(
        "/api/v1/panel", tags=["panels"], summary="Describe a panel",
        description="Metadata, columns and the size of each split.",
    )
    async def panel_detail(
        task: str = Query(..., description="Task ID, as listed by /api/v1/tasks", examples=["activation_barrier"]),
        panel: str = Query(..., description="Panel name, as listed by /api/v1/panels", examples=["rdb7"]),
    ):
        try:
            selection = db.examples(task=task, panel=panel)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc
        schemes = selection.metadata.get("split_schemes") or {}
        with run_cursor() as cursor:
            rel = cursor.sql(f"SELECT * FROM {selection._relation} LIMIT 0")
            schema = dict(zip(rel.columns, map(str, rel.types)))
            raw_counts = _split_breakdown(cursor, selection._relation, list(schemes.values()))
        scheme_counts = {scheme: raw_counts.get(col, {}) for scheme, col in schemes.items()}
        return {
            "panel": selection.metadata,
            "schema": [{"name": k, "type": v} for k, v in schema.items()],
            "chem_columns": _detect_chem_columns(list(schema)),
            "scheme_counts": scheme_counts,
        }

    @app.get(
        "/api/v1/panel/rows", tags=["panels"], summary="Read rows of a panel",
        description="Same as the dataset rows, with an optional split.",
        openapi_extra=FILTER_PARAMETER,
    )
    async def panel_rows(
        request: Request,
        task: str = Query(..., description="Task ID, as listed by /api/v1/tasks", examples=["activation_barrier"]),
        panel: str = Query(..., description="Panel name, as listed by /api/v1/panels", examples=["rdb7"]),
        split_scheme: Optional[str] = Query(
            None, description="Split scheme of the panel, such as source or proposed", examples=["source"],
        ),
        split: Optional[str] = Query(
            None, description="Part of the split, such as train, val or test", examples=["test"],
        ),
        columns: Optional[str] = Query(None, description="Columns to return, separated by commas. All if empty"),
        q: Optional[str] = Query(None, description="Text to find in the text columns"),
        order_by: Optional[str] = Query(None, description="Column to sort by"),
        descending: bool = Query(False, description="Sort from high to low"),
        limit: Optional[int] = Query(None, ge=1, description="Rows to return, 25 if empty", examples=[3]),
        offset: int = Query(0, ge=0, description="Rows to skip"),
    ):
        limit = limit or min(25, max_page_size)
        if limit > max_page_size:
            raise HTTPException(status_code=422, detail=f"limit exceeds maximum {max_page_size}")
        try:
            selection = db.examples(task=task, panel=panel, split=split, split_scheme=split_scheme)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        filters = _parse_request_filters(request)
        col_list = [c for c in (columns or "").split(",") if c] or None
        try:
            with run_cursor() as cursor:
                page = _query_selection_page(
                    cursor,
                    selection._relation,
                    columns=col_list,
                    filters=filters,
                    search_query=q,
                    split_filter=selection._split_filter,
                    order_by=order_by,
                    descending=descending,
                    limit=limit,
                    offset=offset,
                )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "task": task,
            "panel": panel,
            "split_scheme": split_scheme,
            "split": split,
            **page,
        }


def _register_static_and_docs(app, resolved_docs: Path | None) -> None:
    from fastapi.responses import HTMLResponse, RedirectResponse
    from fastapi.staticfiles import StaticFiles

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index_page():
        index_file = STATIC_DIR / "index.html"
        if index_file.is_file():
            return index_file.read_text(encoding="utf-8")
        return "<h3>SynRXN Explorer static assets not found.</h3>"

    @app.get("/api/docs", include_in_schema=False)
    async def api_reference():
        return RedirectResponse(url="/#/api")

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    if resolved_docs is not None:
        @app.get("/docs", include_in_schema=False)
        async def docs_redirect():
            return RedirectResponse(url="/docs/")

        app.mount("/docs", StaticFiles(directory=resolved_docs, html=True), name="docs")


def create_web_app(
    database_path: str | Path | None = None,
    docs_dir: str | Path | None = None,
    max_page_size: int = 1_000,
    max_concurrent_queries: int = 8,
):
    """Create the unified SynRXN Explorer, DuckDB API and Sphinx docs FastAPI application.

    :param database_path: Path to ``synrxn.duckdb``. Resolved automatically when omitted.
    :param docs_dir: Path to built Sphinx HTML directory (mounted under ``/docs``).
    :param max_page_size: Maximum rows returned per page.
    :param max_concurrent_queries: Maximum concurrent DuckDB queries.
    :return: Configured FastAPI application instance.
    :raises FileNotFoundError: No ``synrxn.duckdb`` database could be found.
    :raises RuntimeError: FastAPI is not installed.
    :raises ValueError: Service concurrency or page limits are invalid.
    """
    try:
        from fastapi import FastAPI, HTTPException, Request
        from fastapi.middleware.cors import CORSMiddleware
        from starlette.middleware.gzip import GZipMiddleware
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Web explorer requires: pip install synrxn[service]") from exc
    globals().update({"Request": Request})

    if max_page_size < 1 or max_concurrent_queries < 1:
        raise ValueError("service limits must be positive")
    resolved_db = resolve_default_database(database_path)
    if resolved_db is None or not resolved_db.is_file():
        raise FileNotFoundError(
            "No synrxn.duckdb found. Set SYNRXN_DATABASE=/path/to/synrxn.duckdb or pass --db."
        )
    resolved_docs = resolve_default_docs_dir(docs_dir)
    db = open_database(resolved_db)
    slots = BoundedSemaphore(max_concurrent_queries)
    summary_cache = _compute_catalog_summary(db, docs_available=resolved_docs is not None)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            db.close()

    app = FastAPI(
        title="SynRXN API",
        version=__version__,
        description="Read the SynRXN datasets, evaluation panels and reaction drawings over HTTP.",
        docs_url="/api/swagger",
        redoc_url="/api/redoc",
        lifespan=lifespan,
    )
    app.state.database_path = resolved_db
    app.state.docs_dir = resolved_docs
    app.state.database = db
    app.state.metrics = {"requests": 0, "errors": 0, "query_seconds": 0.0}

    origins = os.environ.get("SYNRXN_CORS_ORIGINS", "*").split(",")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET"],
        allow_headers=["*"],
    )
    app.add_middleware(GZipMiddleware, minimum_size=1_000, compresslevel=5)

    @app.middleware("http")
    async def observability(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        started = time.perf_counter()
        app.state.metrics["requests"] += 1
        try:
            response = await call_next(request)
        except Exception:
            app.state.metrics["errors"] += 1
            LOGGER.exception("request failed id=%s path=%s", req_id, request.url.path)
            raise
        elapsed = time.perf_counter() - started
        response.headers["X-Request-ID"] = req_id
        response.headers["Server-Timing"] = f"app;dur={elapsed * 1000:.2f}"
        return response

    @contextmanager
    def run_cursor():
        if not slots.acquire(blocking=False):
            raise HTTPException(status_code=503, detail="query capacity is exhausted")
        started = time.perf_counter()
        cursor = db._connection.cursor()
        try:
            yield cursor
        finally:
            cursor.close()
            app.state.metrics["query_seconds"] += time.perf_counter() - started
            slots.release()

    _register_catalog_routes(app, db, summary_cache)
    _register_table_routes(app, db, run_cursor, max_page_size)
    _register_panel_routes(app, db, run_cursor, max_page_size)
    _register_api_aliases(app)

    @app.get(
        "/metrics", tags=["operations"], summary="Request counters",
        description="Requests, errors and query time since this worker started.",
    )
    async def metrics():
        return dict(app.state.metrics)

    _register_static_and_docs(app, resolved_docs)
    return app


def create_default_app():
    """Factory entry point for ``uvicorn --factory synrxn.access.web:create_default_app``."""
    return create_web_app()
