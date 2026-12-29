from pydantic import BaseModel, Field
from typing import Literal, Optional

class PushRequest(BaseModel):
    do_reset: Optional[int] = 0

class SearchRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    limit: int = Field(default=5, ge=1, le=50)
    mode: Optional[Literal["vector", "keyword", "hybrid"]] = "hybrid"
    rerank: Optional[bool] = None