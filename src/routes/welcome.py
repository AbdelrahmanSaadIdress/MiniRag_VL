from fastapi import APIRouter, Depends
from helpers import get_settings, Settings

welcome_router = APIRouter(
    prefix = "/api/v1",
    tags= ["api_v1"],
)

@welcome_router.get("/")
async def start(app_settings:Settings=Depends(get_settings)):
    app_name = app_settings.APP_NAME
    app_version = app_settings.APP_VERSION

    return {
        "app_name": app_name,
        "app_version": app_version,
    }
