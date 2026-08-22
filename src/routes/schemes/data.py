from pydantic import BaseModel, Field, model_validator
from typing import Optional

class ProcessRequest(BaseModel):
    file_id: Optional[int] = None
    chunk_size: int = Field(default=100, ge=1)
    overlap_size: int = Field(default=20, ge=0)
    do_reset: int = Field(default=0, ge=0, le=1)

    @model_validator(mode="after")
    def validate_overlap_size(self):
        if self.overlap_size >= self.chunk_size:
            raise ValueError("overlap_size must be smaller than chunk_size")
        return self
