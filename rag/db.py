"""Database connection. One helper so every script connects the same way."""
from __future__ import annotations

import os

import psycopg
from pgvector.psycopg import register_vector

DEFAULT_URL = "postgresql://postgres:postgres@localhost:5432/rag"


def connect(autocommit: bool = True) -> psycopg.Connection:
    """Open a connection and register the pgvector type, so numpy arrays go in and out cleanly."""
    conn = psycopg.connect(os.environ.get("DATABASE_URL", DEFAULT_URL), autocommit=autocommit)
    register_vector(conn)
    return conn