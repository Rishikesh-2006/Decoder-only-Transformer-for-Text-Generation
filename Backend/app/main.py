import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .import config
from .model_service import load_model
from .schemas import ChatRequest, ChatResponse

log = logging.getLogger("backend")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model()  # loaded once at startup, not per request
    log.info("model backend: %s", app.state.model.name)
    yield


app = FastAPI(title="GPT Decoder API", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS,
                   allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health():
    return {"status": "ok", "model": app.state.model.name}


# plain `def` -> FastAPI runs it in a threadpool, so slow generation doesn't block the server
@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        reply = app.state.model.generate(req.message, req.max_new_tokens, req.temperature, req.top_k)
    except Exception:
        log.exception("generation failed")
        raise HTTPException(status_code=500, detail="Generation failed")
    return ChatResponse(reply=reply, model=app.state.model.name)


# Serve the frontend last so it doesn't shadow /api routes
if config.FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
