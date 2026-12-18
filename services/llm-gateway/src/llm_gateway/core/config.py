from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")

    deepseek_api_key: SecretStr
    deepseek_base_url: str = "https://api.deepseek.com"

    openai_api_key: SecretStr
    openai_base_url: str = "https://api.openai.com/v1"

    routerai_api_key: SecretStr
    routerai_base_url: str = "https://routerai.ru/api/v1"

    provider_timeout_s: float = 60.0

    default_system_prompt: str = (
        "You are a helpful assistant. Answer accurately and concisely, "
        "in the language of the user's request."
    )
