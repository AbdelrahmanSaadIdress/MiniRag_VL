from fastapi import FastAPI
from contextlib import asynccontextmanager

from motor.motor_asyncio import AsyncIOMotorClient
from dotenv import load_dotenv
load_dotenv()

from helpers import get_settings
from routes.welcome import welcome_router
from routes.data import data_router



@asynccontextmanager
async def lifespan(app: FastAPI):
    # ===== Startup Logic =====
    print("Application is starting...")
    app_settings = get_settings()
    app.db_client = AsyncIOMotorClient(app_settings.MONGODB_URL)
    app.db_ = app.db_client[app_settings.MONGODB_DATABASE]

    # Example:
    # app.state.db = connect_to_database()
    # app.state.model = load_model()

    yield

    # ===== Shutdown Logic =====
    print("Application is shutting down...")

    # Example:
    # app.state.db.close()


app = FastAPI(lifespan=lifespan)

app.include_router(welcome_router)
app.include_router(data_router)
