from ..LLMinterface import LLMInterface
from ..LLMEnums import OpenRouterEnums
from langfuse.openai import AsyncOpenAI
import httpx
import logging
from typing import List, Union


class OpenRouterProvider(LLMInterface):

    def __init__(
        self,
        api_key: str,
        api_url: str = "https://openrouter.ai/api/v1",
        default_input_max_characters: int = 1000,
        default_generation_max_output_tokens: int = 1000,
        default_generation_temperature: float = 0.1,
        request_timeout: float = 30.0,
        max_retries: int = 2,
    ):

        self.api_key = api_key
        self.api_url = api_url

        self.default_input_max_characters = default_input_max_characters
        self.default_generation_max_output_tokens = (
            default_generation_max_output_tokens
        )
        self.default_generation_temperature = (
            default_generation_temperature
        )

        self.generation_model_id = None
        self.embedding_model_id = None
        self.embedding_size = None

        self.request_timeout = request_timeout
        self.max_retries = max_retries
        # AsyncOpenAI handles exponential backoff + jitter on 429/5xx/timeouts natively
        self.client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.api_url,
            timeout=httpx.Timeout(request_timeout, connect=min(5.0, request_timeout)),
            max_retries=max_retries,
        )

        self.enums = OpenRouterEnums

        self.logger = logging.getLogger(__name__)

    def set_generation_model(self, model_id: str):
        self.generation_model_id = model_id

    def set_embedding_model(self, model_id: str, embedding_size: int):
        self.embedding_model_id = model_id
        self.embedding_size = embedding_size

    def process_text(self, text: str):
        return text[: self.default_input_max_characters].strip()

    async def generate_text(
        self,
        prompt: str,
        chat_history: list = None,
        max_output_tokens: int = None,
        temperature: float = None,
    ):

        if not self.generation_model_id:
            self.logger.error("Generation model not set")
            return None

        max_output_tokens = (
            max_output_tokens
            if max_output_tokens
            else self.default_generation_max_output_tokens
        )

        temperature = (
            temperature
            if temperature is not None
            else self.default_generation_temperature
        )

        messages = list(chat_history or [])
        messages.append(
            {
                "role": "user",
                "content": prompt,
            }
        )

        try:
            response = await self.client.chat.completions.create(
                model=self.generation_model_id,
                messages=messages,
                max_tokens=max_output_tokens,
                temperature=temperature,
            )
        except Exception as e:
            self.logger.error(f"OpenRouter generation failed: {e}")
            return None

        if not response or not response.choices or not response.choices[0].message:
            self.logger.error("Empty generation response from OpenRouter")
            return None

        return response.choices[0].message.content

    async def embed_text(
        self,
        text: Union[str, List[str]],
        document_type: str = None,
    ):

        if not self.embedding_model_id:
            self.logger.error("Embedding model not set")
            return None

        if isinstance(text, str):
            text = [text]

        try:
            response = await self.client.embeddings.create(
                model=self.embedding_model_id,
                input=text,
            )
        except Exception as e:
            self.logger.error(f"OpenRouter embedding failed: {e}")
            return None

        if not response or not response.data:
            self.logger.error("Empty embedding response from OpenRouter")
            return None

        return [item.embedding for item in response.data]

    async def close(self):
        await self.client.close()

    def construct_prompt(self, prompt: str, role: str):
        return {
            "role": role,
            "content": prompt,
        }