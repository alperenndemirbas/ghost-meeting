#!/usr/bin/env bash
# Start a local Label Studio for correcting the test-set labels.
# Runs from its own conda env (labelstudio) so its web dependencies do not
# clash with the project env. Everything stays on this machine.
#
# Usage: scripts/start_labelstudio.sh   then open http://localhost:8080
set -euo pipefail
cd "$(dirname "$0")/.."

CREDS=secrets/labelstudio.env   # LS_USER, LS_PASSWORD, LS_TOKEN (created on first run)
if [[ ! -f $CREDS ]]; then
    mkdir -p secrets
    {
        echo "LS_USER=admin@localhost"
        echo "LS_PASSWORD=$(openssl rand -hex 8)"
        echo "LS_TOKEN=$(openssl rand -hex 20)"
    } > "$CREDS"
    chmod 600 "$CREDS"
fi
source "$CREDS"

# Serve frames under data/ through /data/local-files/?d=...
export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$PWD/data"
# Database and uploads stay under data/ (git-ignored).
export LABEL_STUDIO_BASE_DATA_DIR="$PWD/data/labelstudio"
# No error reports or analytics sent out.
export SENTRY_DSN= FRONTEND_SENTRY_DSN= COLLECT_ANALYTICS=false
# The project automation script uses the legacy API token.
export LABEL_STUDIO_ENABLE_LEGACY_API_TOKEN=true

exec ~/miniconda3/envs/labelstudio/bin/label-studio start \
    --no-browser --port 8080 \
    --username "$LS_USER" --password "$LS_PASSWORD" --user-token "$LS_TOKEN"
