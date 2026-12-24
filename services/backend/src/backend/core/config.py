from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    search_url: str = "http://search:8000"
    # Сам search ждёт llm-gateway до 30 секунд дважды: эмбеддинг и реранк.
    search_timeout_s: float = 65.0
