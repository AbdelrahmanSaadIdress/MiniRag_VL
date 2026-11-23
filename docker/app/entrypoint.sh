#!/bin/bash
set -e

if [ "${RUN_MIGRATIONS:-false}" = "true" ]; then
  echo "Running database migrations..."
  cd /app/models/providers/postgresql/
  alembic upgrade head
  cd /app
fi

exec "$@"