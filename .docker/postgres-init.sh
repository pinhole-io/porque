#!/bin/bash
set -e

# Dedicated Jarvis dev database (separate from Loom's `loom` DB and migration history).
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" <<-EOSQL
    CREATE DATABASE jarvis;
EOSQL
