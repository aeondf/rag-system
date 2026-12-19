from llm_gateway.core.config import Settings
from llm_gateway.core.providers.base import LLMProvider
from llm_gateway.core.providers.openai_compatible import OpenAICompatibleProvider


def build_providers(settings: Settings) -> dict[str, LLMProvider]:
    timeout = settings.provider_timeout_s
    return {
        "deepseek": OpenAICompatibleProvider(
            settings.deepseek_api_key.get_secret_value(), settings.deepseek_base_url, timeout
        ),
        "openai": OpenAICompatibleProvider(
            settings.openai_api_key.get_secret_value(), settings.openai_base_url, timeout
        ),
        "routerai": OpenAICompatibleProvider(
            settings.routerai_api_key.get_secret_value(), settings.routerai_base_url, timeout
        ),
    }
