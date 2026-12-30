
from .LLMEnums import LLMEnums
from .providers import OpenAIProvider, CoHereProvider,OpenRouterProvider

class LLMProviderFactory:
    def __init__(self, config: dict):
        self.config = config

    def create(self, provider: str):
        timeout_seconds = getattr(self.config, "LLM_REQUEST_TIMEOUT_SECONDS", 30.0)
        max_retries = getattr(self.config, "LLM_MAX_RETRIES", 2)

        if provider == LLMEnums.OPENAI.value:
            return OpenAIProvider(
                api_key = self.config.OPENAI_API_KEY,
                api_url = self.config.OPENAI_API_URL,
                default_input_max_characters=self.config.INPUT_DAFAULT_MAX_CHARACTERS,
                default_generation_max_output_tokens=self.config.GENERATION_DAFAULT_MAX_TOKENS,
                default_generation_temperature=self.config.GENERATION_DAFAULT_TEMPERATURE,
                request_timeout=timeout_seconds,
                max_retries=max_retries,
            )

        if provider == LLMEnums.COHERE.value:
            return CoHereProvider(
                api_key = self.config.COHERE_API_KEY,
                default_input_max_characters=self.config.INPUT_DAFAULT_MAX_CHARACTERS,
                default_generation_max_output_tokens=self.config.GENERATION_DAFAULT_MAX_TOKENS,
                default_generation_temperature=self.config.GENERATION_DAFAULT_TEMPERATURE,
                request_timeout=timeout_seconds,
            )
        if provider == LLMEnums.OPENROUTER.value:
            return OpenRouterProvider(
                api_key=self.config.OPENROUTER_API_KEY,
                api_url=self.config.OPENROUTER_API_URL,
                default_input_max_characters=self.config.INPUT_DAFAULT_MAX_CHARACTERS,
                default_generation_max_output_tokens=self.config.GENERATION_DAFAULT_MAX_TOKENS,
                default_generation_temperature=self.config.GENERATION_DAFAULT_TEMPERATURE,
                request_timeout=timeout_seconds,
                max_retries=max_retries,
            )

        return None