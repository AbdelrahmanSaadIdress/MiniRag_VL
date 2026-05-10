from fastapi import FastAPI
from dotenv import load_dotenv
load_dotenv()

from routes.welcome import welcome_router
from routes.data import data_router



app = FastAPI()

app.include_router(welcome_router)
app.include_router(data_router)
