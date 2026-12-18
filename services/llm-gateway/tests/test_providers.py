from llm_gateway.core.config import Settings
from llm_gateway.core.providers import build_providers


def test_all_configured_providers_are_built(settings: Settings) -> None:
    assert set(build_providers(settings)) == {"deepseek", "openai", "routerai"}
