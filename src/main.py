from fastapi import FastAPI
from contextlib import asynccontextmanager

from motor.motor_asyncio import AsyncIOMotorClient
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from dotenv import load_dotenv
load_dotenv()

from helpers import get_settings
from routes.welcome import welcome_router
from routes.data import data_router
from routes.rag import rag_router

from stores.storage.StorageProviderFactory import StorageProviderFactory

from models.DBProviderFactory import DBProviderFactory
from stores.llm.LLMProviderFactory import LLMProviderFactory
from stores.vectordb.VectorDBProviderFactory import VectorDBProviderFactory
from stores.llm.templates import TemplateParser

from utils.metrices import setup_metrics

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ===== Startup Logic =====
    print("Application is starting...")
    app_settings = get_settings()

    # storage client (local disk or S3/MinIO)
    app.storage_client = StorageProviderFactory(app_settings).create(
        provider_name=app_settings.STORAGE_BACKEND
    )
    await app.storage_client.connect()

    db_provider_factory = DBProviderFactory(app_settings)
    app.db_client, app.ProjectModel, app.DataChunkModel, app.AssetModel, app.Project, app.DataChunk, app.Asset = db_provider_factory.create(provider=app_settings.DB_PROVIDER)

    llm_provider_factory = LLMProviderFactory(app_settings)
    vectordb_provider_factory = VectorDBProviderFactory(app_settings)

    # Chunking generation client
    app.chunking_generation_client = llm_provider_factory.create(
        provider=app_settings.GENERATION_BACKEND,
        default_input_max_characters=app_settings.CHUNKING_INPUT_DAFAULT_MAX_CHARACTERS,
        default_generation_max_output_tokens=app_settings.CHUNKING_GENERATION_DAFAULT_MAX_TOKENS,
        default_generation_temperature=app_settings.CHUNKING_GENERATION_DAFAULT_TEMPERATURE
    )
    app.chunking_generation_client.set_generation_model(model_id = app_settings.CHUNKING_GENERATION_MODEL_ID)

    # Chunking embedding client
    app.chunking_embedding_client = llm_provider_factory.create(
        provider=app_settings.EMBEDDING_BACKEND,
    )
    app.chunking_embedding_client.set_embedding_model(model_id=app_settings.CHUNKING_EMBEDDING_MODEL_ID,
                                            embedding_size=app_settings.CHUNKING_EMBEDDING_MODEL_SIZE)
    
    
    # generation client
    app.generation_client = llm_provider_factory.create(
        provider=app_settings.GENERATION_BACKEND,
        default_input_max_characters=app_settings.INPUT_DAFAULT_MAX_CHARACTERS,
        default_generation_max_output_tokens=app_settings.GENERATION_DAFAULT_MAX_TOKENS,
        default_generation_temperature=app_settings.GENERATION_DAFAULT_TEMPERATURE
        )
    app.generation_client.set_generation_model(model_id = app_settings.GENERATION_MODEL_ID)

    # embedding client
    app.embedding_client = llm_provider_factory.create(provider=app_settings.EMBEDDING_BACKEND)
    app.embedding_client.set_embedding_model(model_id=app_settings.EMBEDDING_MODEL_ID,
                                            embedding_size=app_settings.EMBEDDING_MODEL_SIZE)
    
    # vector db client
    app.vectordb_client = vectordb_provider_factory.create(
        provider_name=app_settings.VECTOR_DB_BACKEND
    )
    app.vectordb_client.connect()

    app.template_parser = TemplateParser(language=app_settings.TEMPLATE_LANGUAGE, default_language=app_settings.TEMPLATE_DEFAULT_LANGUAGE)

    yield

    # ===== Shutdown Logic =====
    print("Application is shutting down...")
    db_provider_factory.close()
    app.vectordb_client.disconnect()
    await app.storage_client.disconnect()


app = FastAPI(lifespan=lifespan)
setup_metrics(app)

app.include_router(welcome_router)
app.include_router(data_router)
app.include_router(rag_router)



# from openai import OpenAI
# from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
# import torch


# import os, json
# from pprint import pprint

# from typing import List, Literal
# from pydantic import BaseModel, Field

# from openai import OpenAI
# from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
# import torch


# from json_repair import json_repair



# device = "cuda"

# base_model_id = "Qwen/Qwen2.5-1.5B-Instruct"
# corpus = """
# ذكرت مجلة فوربس أن العائلة تلعب دورا محوريا في تشكيل علاقة الأفراد بالمال،
#  حيث تتأثر هذه العلاقة بأنماط السلوك المالي المتوارثة عبر الأجيال.

# التقرير الذي يستند إلى أبحاث الأستاذ الجامعي شاين إنيت حول
# الرفاه المالي يوضح أن لكل شخص "شخصية مالية" تتحدد وفقا لطريقة
#  تفاعله مع المال، والتي تتأثر بشكل مباشر بتربية الأسرة وتجارب الطفولة.

#  الأبعاد الثلاثة للعلاقة بالمال
# بحسب الدراسة، هناك ثلاثة أبعاد رئيسية تشكّل علاقتنا بالمال:

# الاكتساب (A): يميل الأفراد الذين ينتمون لهذا
#  البعد إلى اعتبار المال سلعة قابلة للجمع، حيث يرون
# في تحقيق الثروة هدفا بحد ذاته. والجانب السلبي لهذا
#  النمط هو إمكانية التحول إلى هوس بالثروة أو العكس،
#  أي رفض تام لاكتساب المال باعتباره مصدرا للفساد.

# الاستخدام (U): يرى هؤلاء الأشخاص المال أداة للتمتع بالحياة، حيث يربطون قيمته بقدرته على توفير
# المتعة والراحة. ومع ذلك، قد يصبح
# البعض مدمنا على الإنفاق، في حين يتجه آخرون إلى التقشف المفرط خوفا من المستقبل.

# الإدارة (M): أصحاب هذا النمط يعتبرون المال مسؤولية تتطلب التخطيط الدقيق. لكن في بعض الحالات،
#  قد يتحول الأمر إلى هوس مفرط بإدارة الإنفاق، مما يؤثر سلبا على العلاقات الشخصية.

#  كيف تؤثر العائلة على علاقتنا بالمال؟
# يشير التقرير إلى أن التجارب الأسرية تلعب دورا رئيسيا في تحديد
#  "الشخصية المالية" لكل فرد، على سبيل المثال، إذا كان أحد الوالدين يعتمد على المال
# كمكافأة للسلوك الجيد، فقد يتبنى الطفل لاحقا النمط نفسه في حياته البالغة.

# لتحليل هذه التأثيرات بشكل دقيق، طورت رابطة العلاج المالي
# (Financial Therapy Association) أداة تسمى مخطط الجينوم المالي (Money Genogram)،
# وهو نموذج يُستخدم لتحديد الأنماط المالية داخل العائلة.

# تتضمن هذه الأداة:

# رسم شجرة عائلية.
# تصنيف أفراد العائلة وفقا للأبعاد الثلاثة للعلاقة بالمال (A ،U ،M).
# تحديد ما إذا كان السلوك المالي لكل فرد صحيا (+) أو غير صحي (-).
# على سبيل المثال، إذا نشأ شخص في عائلة
# اعتادت على الإنفاق المفرط، فقد يكون لديه ميل قوي إلى اتباع النمط نفسه،
#  أو العكس تماما، حيث يصبح مقتصدا بشكل مبالغ فيه كرد فعل نفسي.
# """



# Category = Literal[
#     "politics",
#     "sports",
#     "art",
#     "technology",
#     "economy",
#     "health",
#     "entertainment",
#     "science",
#     "not_specified",
# ]

# EntityType = Literal[
#     "person-male",
#     "person-female",
#     "location",
#     "organization",
#     "event", 
#     "time",
#     "quantity",
#     "money",
#     "product", 
#     "law",
#     "disease",
#     "artifact", 
#     "not_specified"
# ]


# class Entity(BaseModel):
#     entity_type: EntityType = Field(
#         ...,
#         description="The type of entity mentioned in the text."
#     )
#     entity_value: str = Field(
#         ...,
#         description="The actual entity mentioned in the text."
#     )
    
# class NewsDetails(BaseModel):
#     story_title: str = Field(
#         ...,
#         min_length=10,
#         max_length=256,
#         description="A fully informative and SEO optimized title of the story."
#     )

#     story_keywords: List[str] = Field(
#         ...,
#         min_length=1,
#         description="Relevant keywords associated with the story."
#     )

#     story_summary: List[str] = Field(
#         ...,
#         min_length=1,
#         max_length=5,
#         description="Summarized key points about the story (1-5 points)."
#     )

#     story_categories: Category = Field(
#         ...,
#         description="Category of the news story."
#     )

#     story_entities: List[Entity] = Field(
#         ...,
#         min_length=1,
#         description="List of identified entities in the story."
#     )


# details_extraction_messages = [
#     {"role": "system", "content": "\n".join([
#             "You are an NLP data paraser.",
#             "You will be provided by an Arabic text associated with a Pydantic scheme.",
#             "Generate the ouptut in the same story language.",
#             "You have to extract JSON details from text according the Pydantic details.",
#             "Extract details as mentioned in text.",
#             "Do not generate any introduction or conclusion."
#         ])},
#     {"role": "user","content": "\n".join([
#         "###Story",
#         corpus,
#         ""
#         "###Pydantic",
#         json.dumps(NewsDetails.model_json_schema(), ensure_ascii=False),
#         ""
#         "###Output",
#         "```json"
#     ])}
# ]




# tokenizer = AutoTokenizer.from_pretrained(base_model_id)

# prompt = tokenizer.apply_chat_template(
#     details_extraction_messages,
#     tokenize=False,
#     add_generation_prompt=True
# )


# vllm_model_id = "news-lora"
# import requests
# llm_response = requests.post("http://localhost:8000/v1/completions", json={
#     "model": vllm_model_id,
#     "prompt": prompt,
#     "max_tokens": 1000,
#     "temperature": 0.3
# })

# llm_response.json()



# from openai import OpenAI
# from google.colab import userdata

# base_url="http://localhost:8000/v1"

# openai_client = OpenAI(
#     api_key="garpish",
#     base_url="http://localhost:8000/v1"
# )

# openai_model_id = "gpt-4o-mini"




# chat_completion = openai_client.chat.completions.create(
#     messages=details_extraction_messages,
#     model="news-lora",
#     temperature=0.2,
# )

# print(chat_completion.choices[0].message.content)


