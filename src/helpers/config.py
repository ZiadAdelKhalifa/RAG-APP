from pydantic_settings import BaseSettings,SettingsConfigDict


class Settings(BaseSettings):
    
    APP_NAME:str
    APP_VERSION:str
    OpenAI_API_KEY:str
    FILE_ALLOWED_TYPES:list
    FILE_MAX_SIZE:int
    FILE_DEFAULT_CHUNK_SIZE:int
    MONGOBD_URL:str
    MONGODB_DATABASE:str
    FILE_UPLOAD_SUCCESS:str

    class Config:
        env_file=".env"

def get_settings():
    return Settings()