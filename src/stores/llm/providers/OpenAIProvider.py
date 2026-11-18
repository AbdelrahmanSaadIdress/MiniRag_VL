import logging
from urllib import response
from openai import OpenAI

from ..LLMInterface import LLMInterface
from ..LLMEnums import OpenAIEnums


class OpenAIProvider(LLMInterface):
    def __init__(self, api_key: str, api_url: str=None,
                    default_input_max_characters: int=40000,
                    default_generation_max_output_tokens: int=40000,
                    default_generation_temperature: float=0.1):
        
        self.api_key = api_key
        self.api_url = api_url

        self.default_input_max_characters = default_input_max_characters
        self.default_generation_max_output_tokens = default_generation_max_output_tokens
        self.default_generation_temperature = default_generation_temperature

        self.generation_model_id = None

        self.embedding_model_id = None
        self.embedding_size = None

        self.client = OpenAI(
            api_key = self.api_key,
            base_url = self.api_url
        )
        self.enums = OpenAIEnums

        self.logger = logging.getLogger("uvicorn")

    def set_generation_model(self, model_id: str):
        self.generation_model_id = model_id

        
    def set_embedding_model(self, model_id: str, embedding_size: int):
        self.embedding_model_id = model_id
        self.embedding_size = embedding_size

    def generate_text(self, message: str, chat_history: list=[], max_output_tokens:
                            int=None, temperature: float = None):
        if not self.client:
            self.logger.error("OpenAI client was not set")
            return None

        if not self.generation_model_id:
            self.logger.error("Generation model for OpenAI was not set")
            return None

        max_output_tokens = max_output_tokens if max_output_tokens else self.default_generation_max_output_tokens
        temperature = temperature if temperature else self.default_generation_temperature

        chat_history.append(
            self.construct_prompt(message=message, role=OpenAIEnums.USER.value)
        )

        response = self.client.chat.completions.create(
            model = self.generation_model_id,
            messages = chat_history,
            max_tokens = max_output_tokens,
            temperature = temperature
        )

        if self.generation_model_id == "openai/gpt-4o-mini":
            response = self.client.chat.completions.create(
                        model = self.generation_model_id,
                        messages = chat_history,
                        max_tokens = max_output_tokens,
                        temperature = temperature
                    )
        else :
            response = self.client.chat.completions.create(
                    model=self.generation_model_id,
                    messages=chat_history,
                    max_tokens=max_output_tokens,
                    extra_body={"reasoning": {"effort": "low"}},
                    temperature = temperature
                )



        if not response or not response.choices or len(response.choices) == 0 or not response.choices[0].message:
            self.logger.error("Error while generating text with OpenAI")
            return None

        return response.choices[0].message.content

    def embed_text(self, text: str, document_type: str = None): 
        if not self.client:
            self.logger.error("OpenAI client was not set")
            return None

        if not self.embedding_model_id:
            self.logger.error("Embedding model for OpenAI was not set")
            return None
        
        response = self.client.embeddings.create(
            model = self.embedding_model_id,
            input = text,
        )

        if not response or not response.data or len(response.data) == 0 or not response.data[0].embedding:
            self.logger.error("Error while embedding text with OpenAI")
            return None

        return response.data[0].embedding

    def embed_texts(self, texts: list[str], document_type:str = None):
        response = self.client.embeddings.create(model=self.embedding_model_id, input=texts)
        return [d.embedding for d in sorted(response.data, key=lambda d: d.index)]

    def process_message(self, message: str):
        return message[:self.default_input_max_characters].strip()

    def construct_prompt(self, message: str, role: str):
        return {
            "role":role,
            "content":message
        }  