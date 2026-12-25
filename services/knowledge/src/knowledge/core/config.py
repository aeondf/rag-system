from pydantic import SecretStr
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: SecretStr  # внутри пароль, SecretStr не даст ему попасть в логи

    db_pool_min_size: int = 2
    db_pool_max_size: int = 10
    db_command_timeout_s: float = 10.0
