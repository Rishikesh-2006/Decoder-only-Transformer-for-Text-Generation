from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    max_new_tokens: int = Field(default=50, ge=1, le=200)
    temperature: float = Field(default=0.5, gt=0, le=2.0)
    top_k: int = Field(default=50, ge=1, le=500)


class ChatResponse(BaseModel):
    reply: str
    model: str
