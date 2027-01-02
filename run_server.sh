#!/usr/bin/env bash
# Unified SynRXN Web Explorer, DuckDB API & Sphinx Documentation launcher (modeled after SynEPD).

set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
cd "$ROOT_DIR"

ENV_NAME="${SYNRXN_CONDA_ENV:-}"
HOST="${SYNRXN_HOST:-127.0.0.1}"
PORT="${SYNRXN_PORT:-8000}"
DB_PATH="${SYNRXN_DATABASE:-}"
DOCS_DIR="${SYNRXN_DOCS_DIR:-${ROOT_DIR}/doc/_build/html}"
WORKERS="${SYNRXN_WORKERS:-2}"
BACKLOG="${SYNRXN_BACKLOG:-2048}"
RELOAD=0
BUILD_DOCS=1
MODE="full"

usage() {
    cat <<EOF
Usage: ./run_server.sh [full|docs|run] [options]

Modes:
  full   Build Sphinx HTML docs (if needed) and start unified Explorer + DB + Docs server. Default.
  docs   Build Sphinx HTML documentation only.
  run    Start unified server immediately without rebuilding Sphinx docs.

Options:
  --db PATH         Path to synrxn.duckdb (auto-detected from ./ or .cache/synrxn/ if omitted).
  --docs-dir PATH   Built Sphinx HTML directory mounted at /docs. Default: doc/_build/html
  --host HOST       Server host. Default: ${HOST}
  --port PORT       Server port. Default: ${PORT}
  --workers NUMBER  Uvicorn workers when --no-reload is active. Default: ${WORKERS}
  --backlog NUMBER  Pending connection queue. Default: ${BACKLOG}
  --reload          Enable uvicorn auto-reload for development.
  --no-reload       Disable uvicorn auto-reload. Default.
  --skip-docs       Skip Sphinx HTML documentation build.
  --env-name NAME   Optional Conda environment name to run inside.
  -h, --help        Show this help message.

Examples:
  ./run_server.sh
  ./run_server.sh run --port 8000
  ./run_server.sh --db /path/to/synrxn.duckdb --host 0.0.0.0 --port 8000 --workers 4
EOF
}

if [[ $# -gt 0 ]]; then
    case "$1" in
        full|docs|run|server|run-server)
            MODE="$1"
            shift
            ;;
    esac
fi

case "$MODE" in
    full)
        BUILD_DOCS=1
        START_SERVER=1
        ;;
    docs)
        BUILD_DOCS=1
        START_SERVER=0
        ;;
    run|server|run-server)
        BUILD_DOCS=0
        START_SERVER=1
        ;;
    *)
        echo "Unknown mode: ${MODE}" >&2
        usage
        exit 2
        ;;
esac

while [[ $# -gt 0 ]]; do
    case "$1" in
        --db)
            DB_PATH="$2"
            shift 2
            ;;
        --docs-dir)
            DOCS_DIR="$2"
            shift 2
            ;;
        --host)
            HOST="$2"
            shift 2
            ;;
        --port)
            PORT="$2"
            shift 2
            ;;
        --workers)
            WORKERS="$2"
            shift 2
            ;;
        --backlog)
            BACKLOG="$2"
            shift 2
            ;;
        --reload)
            RELOAD=1
            shift
            ;;
        --no-reload)
            RELOAD=0
            shift
            ;;
        --skip-docs)
            BUILD_DOCS=0
            shift
            ;;
        --env-name)
            ENV_NAME="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage
            exit 2
            ;;
    esac
done

log() {
    printf '\n==> %s\n' "$1"
}

run_cmd() {
    if [[ -n "$ENV_NAME" ]] && command -v conda >/dev/null 2>&1; then
        conda run --no-capture-output -n "$ENV_NAME" "$@"
    else
        "$@"
    fi
}

PYTHON_BIN="${PYTHON:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN="python"
fi

resolve_database() {
    if [[ -n "$DB_PATH" ]]; then
        printf '%s\n' "$DB_PATH"
        return 0
    fi
    local candidates=(
        "${ROOT_DIR}/synrxn.duckdb"
        "${ROOT_DIR}/.cache/synrxn/releases/1.5.0/mapping-panels-full/synrxn.duckdb"
        "${ROOT_DIR}/.cache/synrxn/releases/1.5.0/mapping-panels/synrxn.duckdb"
        "${ROOT_DIR}/.cache/synrxn/releases/1.5.0/main/synrxn.duckdb"
        "${ROOT_DIR}/.cache/synrxn/docs-release-storage-check/synrxn.duckdb"
        "${ROOT_DIR}/.cache/synrxn/families-release-check/synrxn.duckdb"
    )
    for candidate in "${candidates[@]}"; do
        if [[ -f "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    return 1
}

if [[ "$BUILD_DOCS" -eq 1 ]]; then
    if command -v sphinx-build >/dev/null 2>&1 || run_cmd "$PYTHON_BIN" -c "import sphinx" >/dev/null 2>&1; then
        log "Building Sphinx HTML documentation -> doc/_build/html"
        run_cmd make -C "${ROOT_DIR}/doc" html
    else
        log "Sphinx not installed in active environment; skipping documentation build"
    fi
fi

if [[ "$START_SERVER" -eq 1 ]]; then
    if RESOLVED_DB="$(resolve_database)"; then
        export SYNRXN_DATABASE="$RESOLVED_DB"
    else
        echo "Error: Could not find synrxn.duckdb. Pass --db /path/to/synrxn.duckdb or set SYNRXN_DATABASE." >&2
        exit 1
    fi
    export SYNRXN_DOCS_DIR="$DOCS_DIR"

    log "Starting Unified SynRXN Web Explorer, DuckDB API & Documentation Server"
    echo "Database:      ${SYNRXN_DATABASE}"
    echo "Documentation: ${SYNRXN_DOCS_DIR}"
    echo "Explorer UI:   http://${HOST}:${PORT}/"
    echo "Sphinx Docs:   http://${HOST}:${PORT}/docs/"
    echo "OpenAPI Docs:  http://${HOST}:${PORT}/api/docs"

    uvicorn_args=(
        "$PYTHON_BIN" -m uvicorn
        --factory synrxn.access.web:create_default_app
        --host "$HOST"
        --port "$PORT"
        --backlog "$BACKLOG"
    )
    if [[ "$RELOAD" -eq 1 ]]; then
        uvicorn_args+=(--reload)
    elif [[ "$WORKERS" -gt 1 ]]; then
        uvicorn_args+=(--workers "$WORKERS")
    fi

    if [[ -n "$ENV_NAME" ]] && command -v conda >/dev/null 2>&1; then
        exec conda run --no-capture-output -n "$ENV_NAME" "${uvicorn_args[@]}"
    fi
    exec "${uvicorn_args[@]}"
fi
