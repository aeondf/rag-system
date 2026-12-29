from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    search_url: str = "http://search:8000"
    # Сам search ждёт llm-gateway до 30 секунд дважды: эмбеддинг и реранк.
    search_timeout_s: float = 65.0

    llm_gateway_url: str = "http://llm-gateway:8000"
    llm_gateway_timeout_s: float = 65.0

    knowledge_url: str = "http://knowledge:8000"
    # Сам knowledge ждёт RustFS до 30 секунд дважды.
    knowledge_timeout_s: float = 65.0

    answer_model: str = "deepseek/deepseek-flash"
