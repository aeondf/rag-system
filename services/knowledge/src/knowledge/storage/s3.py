from contextlib import AbstractAsyncContextManager
from typing import TYPE_CHECKING

from aiobotocore.config import AioConfig
from aiobotocore.session import get_session

from knowledge.core.config import Settings

if TYPE_CHECKING:
    from types_aiobotocore_s3 import S3Client


def open_s3_client(settings: Settings) -> "AbstractAsyncContextManager[S3Client]":
    return get_session().create_client(
        "s3",
        endpoint_url=settings.s3_endpoint_url,
        aws_access_key_id=settings.s3_access_key,
        aws_secret_access_key=settings.s3_secret_key.get_secret_value(),
        region_name="us-east-1",
        config=AioConfig(
            s3={"addressing_style": "path"},
            connect_timeout=settings.s3_connect_timeout_s,
            read_timeout=settings.s3_read_timeout_s,
            retries={"mode": "standard", "total_max_attempts": 2},
        ),
    )
