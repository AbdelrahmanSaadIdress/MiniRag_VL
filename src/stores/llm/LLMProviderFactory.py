from .LLMEnums import LLMEnums
from .providers import OpenAIProvider, CoHereProvider

class LLMProviderFactory:
    def __init__(self, config: dict):
        self.config = config

    def create(self, provider: str, default_input_max_characters=None, default_generation_max_output_tokens=None, default_generation_temperature=None):
        if provider == LLMEnums.OPENAI.value:
            return OpenAIProvider(
                api_key=self.config.OPENAI_API_KEY,
                api_url=self.config.OPENAI_API_URL,
                default_input_max_characters=default_input_max_characters,
                default_generation_max_output_tokens=default_generation_max_output_tokens,
                default_generation_temperature=default_generation_temperature
            )
        elif provider == LLMEnums.COHERE.value:
            return CoHereProvider(
                api_key=self.config.COHERE_API_KEY,
                default_input_max_characters=default_input_max_characters,
                default_generation_max_output_tokens=default_generation_max_output_tokens,
                default_generation_temperature=default_generation_temperature

            )
        return None