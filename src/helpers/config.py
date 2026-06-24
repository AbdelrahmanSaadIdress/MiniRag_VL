from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    APP_NAME:str = "mini-RAG"
    APP_VERSION:str ="0.1"
    
    LANGCHAIN_API_KEY:str = ""
    LANGCHAIN_TRACING_V2:bool = True
    LANGCHAIN_ENDPOINT:str = "https://api.smith.langchain.com"
    LANGCHAIN_PROJECT:str = "MINIRAG"
    
    FILE_ALLOWED_TYPES:list = []
    FILE_MAX_SIZE:int = 10
    FILE_DEFAULT_CHUNK_SIZE:int = 512000 # 512KB

    GENERATION_BACKEND:str = "OPENAI"
    EMBEDDING_BACKEND:str = "COHERE"

    OPENAI_API_KEY:str = ""
    OPENAI_API_URL:str = ""
    COHERE_API_KEY:str = ""

    GENERATION_MODEL_ID:str = "gpt-3.5-turbo-0125"
    EMBEDDING_MODEL_ID:str = "embed-multilingual-light-v3.0"
    EMBEDDING_MODEL_SIZE:int = 384

    INPUT_DAFAULT_MAX_CHARACTERS:int  = 1024
    GENERATION_DAFAULT_MAX_TOKENS:int = 200
    GENERATION_DAFAULT_TEMPERATURE:float = 0.1

    VECTOR_DB_BACKEND:str = "QDRANT"
    VECTOR_DB_PATH:str ="qdrant_db"
    VECTOR_DB_DISTANCE_METHOD:str = "COSINE"

    MONGODB_URL:str=""
    MONGODB_DATABASE:str="minirag"

    POSTGRES_PASSWORD:str=""
    POSTGRES_USER:str=""
    POSTGRES_DB:str=""
    POSTGRES_HOST:str="localhost"
    POSTGRES_PORT:str="5432"

    TEMPLATE_LANGUAGE:str="en"
    TEMPLATE_DEFAULT_LANGUAGE:str="en"

    class Config:
        env_file = ".env"

def get_settings():
    return Settings()