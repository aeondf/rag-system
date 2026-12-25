import asyncio
from collections.abc import Iterator
from pathlib import Path

import asyncpg
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from testcontainers.community.postgres import PostgresContainer

from knowledge.core.config import Settings
from knowledge.main import create_app

MIGRATIONS = Path(__file__).parent.parent / "migrations"


async def execute(database_url: str, sql: str) -> None:
    connection = await asyncpg.connect(database_url)
    try:
        await connection.execute(sql)
    finally:
        await connection.close()


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    with PostgresContainer("postgres:18.7-alpine", driver=None) as postgres:
        url = postgres.get_connection_url()
        for migration in sorted(MIGRATIONS.glob("*.sql")):
            up, _ = migration.read_text().split("-- +goose Down")
            asyncio.run(execute(url, up))
        yield url


@pytest.fixture
def client(database_url: str) -> Iterator[TestClient]:
    asyncio.run(execute(database_url, "TRUNCATE collections CASCADE"))
    app = create_app(Settings(database_url=SecretStr(database_url)))
    with TestClient(app) as client:
        yield client
