from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import List

class Settings(BaseSettings):
    APP_NAME:str = "mini-RAG"
    APP_VERSION:str ="0.1"
    
    LANGSMITH_API_KEY:str = ""
    LANGSMITH_TRACING:bool = True
    LANGSMITH_ENDPOINT:str = "https://api.smith.langchain.com"
    LANGSMITH_PROJECT:str = "MINIRAG"
    
    FILE_ALLOWED_TYPES:list = []
    FILE_MAX_SIZE:int = 10
    FILE_DEFAULT_CHUNK_SIZE:int = 512000 # 512KB

    CHUNKING_STRATEGY: str = "RECURSIVE"
    CHUNK_SIZE: int = 1000              # characters
    CHUNK_OVERLAP: int = 200            # characters
    TOKEN_CHUNK_SIZE: int = 256         # used by TOKEN strategy
    TOKEN_CHUNK_OVERLAP: int = 32
    MIN_CHUNK_SIZE: int = 50
    TOKEN_ENCODING_NAME: str = "cl100k_base"
    SEMANTIC_BREAKPOINT_PERCENTILE: int = 90
    
    STRUCTURE_PREPEND_HEADING_PATH: bool = True
    STRUCTURE_DETECT_PLAIN_HEADINGS: bool = True

    HIERARCHY_CHUNK_SIZES: str = "2000,600,200"     # largest -> smallest
    HIERARCHY_OVERLAP_RATIO: float = 0.1            # leaf level only
    RETRIEVAL_PARENT_LEVELS_UP: int = 1             # 0 = off, 1 = parent, 2 = grandparent

    CONTEXTUAL_BASE_STRATEGY: str = "STRUCTURE_AWARE"
    CONTEXTUAL_MAX_DOC_CHARS: int = 20000
    CONTEXTUAL_MAX_WORKERS: int = 4
    CONTEXTUAL_MAX_CONTEXT_CHARS: int = 400
    EMBEDDING_BATCH_SIZE: int = 5
    RETRIEVAL_CONTEXT_MAX_CHARS:int=10000

    # ── retrieval ──
    RETRIEVAL_SCORE_THRESHOLD: float = 0.0      # 0 = no threshold (was missing, RAGController read it)

    # ── embedding ──
    EMBEDDING_BATCH_SLEEP_SECONDS: float = 0.0  # set > 0 only if your provider rate-limits you

    # ── chat history ──
    HISTORY_RECENT_TURNS: int = 2               # turns kept verbatim
    HISTORY_SUMMARY_MAX_CHARS: int = 1500       # hard cap on the rolling summary

    # ── scope router ──
    ROUTER_ENABLED: bool = True
    ROUTER_CONFIDENCE_THRESHOLD: float = 0.6    # below this -> fail open, go to retrieval
    ROUTER_MAX_OTHER_PROJECTS: int = 10         # how many other descriptions go into the prompt

    # ── semantic cache ──
    CACHE_ENABLED: bool = True
    CACHE_SIMILARITY_THRESHOLD: float = 0.95

    # ── evaluation ──
    EVAL_LLM_MODEL_ID: str = ""          # testset writer + ragas judge. MUST differ from the RAG models
    EVAL_LLM_API_KEY: str = ""           # empty = reuse OPENAI_API_KEY
    EVAL_LLM_API_URL: str = ""           # empty = reuse OPENAI_API_URL
    EVAL_MAX_QUESTIONS: int = 50
    EVAL_MIN_CHUNK_CHARS: int = 300      # shorter chunks are not used as question sources
    EVAL_CONCURRENCY: int = 4            # parallel calls to the eval LLM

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

    CHUNKING_GENERATION_MODEL_ID:str = "openai/gpt-4o-mini"
    CHUNKING_EMBEDDING_MODEL_ID:str = "openai/text-embedding-3-small"
    CHUNKING_EMBEDDING_MODEL_SIZE:int = 1536

    CHUNKING_INPUT_DAFAULT_MAX_CHARACTERS:int  = 2000
    CHUNKING_GENERATION_DAFAULT_MAX_TOKENS:int = 200
    CHUNKING_GENERATION_DAFAULT_TEMPERATURE:float = 0.1

    DB_PROVIDERS_LITERAL:List[str] = None   
    DB_PROVIDER:str = ""

    MONGODB_URL:str=""
    MONGODB_DATABASE:str="minirag"

    STORAGE_BACKEND: str = "LOCAL"        # LOCAL | S3

    S3_ENDPOINT_URL: str = ""             # e.g. http://localhost:9000
    S3_ACCESS_KEY: str = ""
    S3_SECRET_KEY: str = ""
    S3_BUCKET: str = "rag-documents"
    S3_REGION: str = "us-east-1"

    POSTGRES_PASSWORD:str=""
    POSTGRES_USER:str=""
    POSTGRES_DB:str=""
    POSTGRES_HOST:str="localhost"
    POSTGRES_PORT:str="5432"

    VECTOR_DB_BACKEND_LITERAL:List[str] = None
    VECTOR_DB_BACKEND :str= None
    VECTOR_DB_URL:str= None
    VECTOR_DB_API_KEY:str= None
    VECTOR_DB_PATH:str= None
    VECTOR_DB_DISTANCE_METHOD:str=None
    VECTOR_DB_INDEX_METHOD_LITERAL:List[str] = None  
    VECTOR_DB_INDEX_METHOD:str=None 
    VECTOR_DB_PGVEC_INDEX_THRESHOLD:int=None

    TEMPLATE_LANGUAGE:str="en"
    TEMPLATE_DEFAULT_LANGUAGE:str="en"

    # Celery Configuration
    CELERY_BROKER_URL: str = None
    CELERY_RESULT_BACKEND: str = None
    CELERY_TASK_SERIALIZER: str = "json"
    CELERY_TASK_TIME_LIMIT: int = 600
    CELERY_TASK_ACKS_LATE: bool = True
    CELERY_WORKER_CONCURRENCY: int = 2
    CELERY_FLOWER_PASSWORD: str = None

    NEO4J_URI: str ="bolt://localhost:7687"
    NEO4J_USER: str ="neo4j"
    NEO4J_PASSWORD: str =""
    NEO4J_DATABASE: str = "neo4j"
    GRAPH_ENABLED: bool = False
    GRAPH_MAX_HOPS: int = 2
    GRAPH_EXTRACTION_MAX_WORKERS: int = 4
    GRAPH_EXTRACTION_MAX_CHARS: int = 3000
    GRAPH_SEED_CHUNKS: int = 3            # top vector hits used as graph entry points
    GRAPH_CANDIDATES: int = 20            # chunks requested from the graph

    # ── fusion ──
    FUSION_RRF_K: int = 60
    FUSION_VECTOR_WEIGHT: float = 1.0
    FUSION_GRAPH_WEIGHT: float = 0.7

    class Config:
        env_file = ".env"

def get_settings():
    return Settings()