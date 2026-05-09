from fastapi import FastAPI,APIRouter
import os

base_router=APIRouter(
    prefix="/api/v1",
    tags=['api_v1'],
)

@base_router.get("/")

def welcome():
    app_name=os.getenv('App_name')
    App_version=os.getenv('App_version')
    return {
        "app_name":app_name,
        "App_version":App_version,
    }