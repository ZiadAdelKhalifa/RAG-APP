#!/bin/bash
set -e

if [ "$1" = "uvicorn" ]; then
    echo "Running database migrations..."
    cd /app/models/db_schemes/minirag/
    python -m alembic upgrade head
    cd /app
fi

echo "Starting application..."
exec "$@"
