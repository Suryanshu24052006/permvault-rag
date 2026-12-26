#!/bin/bash
# Runs the database and the app together. If either stops, the container stops and is restarted.
set -euo pipefail
(cd /app/qdrant && exec qdrant) &
until python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:6333/healthz')" 2>/dev/null; do
  sleep 0.5
done
if [ "${1:-serve}" = index ]; then
  python -m pipelines.ingest.index demo/parsed
  kill %1
  wait %1 || true
  exit 0
fi
uvicorn deploy.hosted:create_hosted_app --factory --host 0.0.0.0 --port "${PORT:-8000}" &
wait -n
exit 1
