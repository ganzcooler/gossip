#!/bin/sh
# Run the paid, opt-in end-to-end smoke test outside Docker.
#
# Sources .env, rewrites the container-only ARTICLES_DIR/LOGS_DIR paths to the
# host checkout, defaults TEST_DATABASE_URL to the local test database and
# forwards every argument to pytest. Generated files stay in
# tests/manual/output/<run-id>/.
#
# Usage: scripts/run-e2e-smoke.sh [pytest arguments...]
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"

if [ -f .env ]; then
    set -a
    # shellcheck disable=SC1091
    . ./.env
    set +a
fi

# .env contains the paths used inside the container; this test runs on the host.
ARTICLES_DIR="$ROOT/app/articles"
LOGS_DIR="$ROOT/app/logs"
export ARTICLES_DIR LOGS_DIR

TEST_DATABASE_URL="${TEST_DATABASE_URL:-postgresql+asyncpg://postgres:postgres@localhost:55432/gossip_test}"
export TEST_DATABASE_URL

if [ -z "${OPENROUTER_API_KEY:-}" ]; then
    echo "error: OPENROUTER_API_KEY is not set; add it to .env" >&2
    exit 1
fi

PYTEST=${PYTEST:-"$ROOT/.venv/bin/pytest"}
if [ ! -x "$PYTEST" ]; then
    echo "error: pytest not found at $PYTEST; install requirements-dev.txt or set PYTEST" >&2
    exit 1
fi

echo "Running the paid e2e smoke test; output stays in tests/manual/output/."
exec "$PYTEST" -m manual tests/manual/test_e2e_smoke.py "$@"
