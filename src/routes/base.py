from fastapi import FastAPI, APIRouter, Depends
import os
from helpers.config import get_settings, Settings
import logging
import asyncio

logger=logging.getLogger('uvicorn.error')
base_router = APIRouter(
    prefix="/api/v1",
    tags=["api_v1"],
)

@base_router.get("/")
async def welcome(app_settings: Settings = Depends(get_settings)):

    app_name = app_settings.APP_NAME
    app_version = app_settings.APP_VERSION

    return {
        "app_name": app_name,
        "app_version": app_version,
    }

@base_router.get("/send_reports")
async def send_reports(app_settings: Settings = Depends(get_settings)):
    for ix in range(15):
        logger.info(f"send email to user:{ix}")
        await asyncio.sleep(3)
    return{
        "success":True,
        "message":"sent 15 emails"
    }
