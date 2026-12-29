import asyncio
from collections.abc import Iterator
from pathlib import Path

import asyncpg
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from testcontainers.community.postgres import PostgresContainer
from testcontainers.core.container import DockerContainer
from testcontainers.core.wait_strategies import HttpWaitStrategy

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


@pytest.fixture(scope="session")
def s3_endpoint_url() -> Iterator[str]:
    rustfs = (
        DockerContainer("rustfs/rustfs:1.0.7")
        .with_envs(RUSTFS_ACCESS_KEY="test", RUSTFS_SECRET_KEY="test-secret")
        .with_exposed_ports(9000)
        .waiting_for(HttpWaitStrategy(9000, "/health"))
    )
    with rustfs:
        yield f"http://{rustfs.get_container_host_ip()}:{rustfs.get_exposed_port(9000)}"


@pytest.fixture
def settings(database_url: str, s3_endpoint_url: str) -> Settings:
    return Settings(
        database_url=SecretStr(database_url),
        s3_endpoint_url=s3_endpoint_url,
        s3_access_key="test",
        s3_secret_key=SecretStr("test-secret"),
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    asyncio.run(execute(settings.database_url.get_secret_value(), "TRUNCATE collections CASCADE"))
    with TestClient(create_app(settings)) as client:
        yield client
