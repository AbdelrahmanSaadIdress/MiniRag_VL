from ..LLMInterface import LLMInterface
from ..LLMEnums import CoHereEnums, DocumentTypeEnum

import cohere
import logging
import base64


class CohereProvider(LLMInterface):
    def __init__(self, api_key: str,
                    default_input_max_characters: int=1000,
                    default_generation_max_output_tokens: int=1000,
                    default_generation_temperature: float=0.1):
    
        self.api_key = api_key

        self.default_input_max_characters = default_input_max_characters or 20000
        self.default_generation_max_output_tokens = default_generation_max_output_tokens or 700
        self.default_generation_temperature = (
            0.1 if default_generation_temperature is None else default_generation_temperature)
        
        self.generation_model_id = None

        self.embedding_model_id = None
        self.embedding_size = None

        self.client = cohere.ClientV2(api_key=self.api_key)
        self.enums = CoHereEnums


        self.logger = logging.getLogger("uvicorn")

    def set_generation_model(self, model_id: str):
        self.generation_model_id = model_id

        
    def set_embedding_model(self, model_id: str, embedding_size: int):
        self.embedding_model_id = model_id
        self.embedding_size = embedding_size

    def generate_text(self, message: str, chat_history: list = None,
                max_output_tokens: int = None, temperature: float = None,
                images: list[bytes] = None, image_mime: str = "image/jpeg"):
        if not self.client:
            self.logger.error("Cohere client was not set")
            return None
        if not self.generation_model_id:
            self.logger.error("Generation model for Cohere was not set")
            return None

        # copy so the caller's list isn't mutated
        chat_history = [] if chat_history is None else list(chat_history)
        max_output_tokens = max_output_tokens or self.default_generation_max_output_tokens or 700
        max_output_tokens = min(int(max_output_tokens), 8192)   # Cohere hard limit
        temperature = temperature if temperature is not None else self.default_generation_temperature

        if images:
            content = [{"type": "text", "text": message}]
            for raw in images:
                b64 = base64.b64encode(raw).decode()
                content.append({"type": "image_url",
                                "image_url": {"url": f"data:{image_mime};base64,{b64}"}})
            chat_history.append({"role": CoHereEnums.USER.value, "content": content})
        else:
            chat_history.append(
                self.construct_prompt(message=message,
                                    role=CoHereEnums.USER.value)
            )

        response = self.client.chat(
            model=self.generation_model_id,
            messages=chat_history,
            temperature=temperature,
            max_tokens=max_output_tokens,
        )

        if not response or not response.message or not response.message.content:
            self.logger.error("Error while generating text with CoHere")
            return None
        return response.message.content[0].text

    
    def embed_text(self, text: str, document_type: str = None): 
        if not self.client:
            self.logger.error("CoHere client was not set")
            return None
        
        if not self.embedding_model_id:
            self.logger.error("Embedding model for CoHere was not set")
            return None
        
        input_type = CoHereEnums.DOCUMENT
        if document_type == DocumentTypeEnum.QUERY.value:
            input_type = CoHereEnums.QUERY

        response = self.client.embed(
            model = self.embedding_model_id,
            texts = [text],
            input_type = input_type,
            embedding_types=['float'],
        )

        if not response or not response.embeddings or not response.embeddings.float:
            self.logger.error("Error while embedding text with CoHere")
            return None
        
        return response.embeddings.float[0]

    def process_message(self, message: str):
        return message[:self.default_input_max_characters].strip()

    def construct_prompt(self, message: str, role: str):
        return {
            "role":role,
            "content":message
        }  