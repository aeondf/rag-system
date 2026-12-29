from pydantic import SecretStr
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: SecretStr  # внутри пароль, SecretStr не даст ему попасть в логи

    db_pool_min_size: int = 2
    db_pool_max_size: int = 10
    db_command_timeout_s: float = 10.0

    s3_endpoint_url: str
    s3_access_key: str
    s3_secret_key: SecretStr
    s3_bucket: str = "documents"
    s3_connect_timeout_s: float = 3.0
    s3_read_timeout_s: float = 30.0
