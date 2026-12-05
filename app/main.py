import asyncio
import logging
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from redis.exceptions import RedisError

from app.api.router import api_router
from app.core.config import settings
from app.core.exception import AppError
from app.taskiq_broker import broker

logger = logging.getLogger(__name__)

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Schema is owned by Alembic — run `uv run alembic upgrade head`.
    app.state.task_queue_started = False

    if not broker.is_worker_process:
        try:
            await broker.startup()
        except RedisError:
            logger.warning(
                "Redis is unavailable; starting the API without background "
                "task processing. Project uploads will return 503 until Redis "
                "is reachable."
            )
        else:
            app.state.task_queue_started = True

    yield

    if not broker.is_worker_process and app.state.task_queue_started:
        await broker.shutdown()

# The interactive docs (/docs, /redoc) and their /openapi.json schema map every
# endpoint, so they are only served outside production.
SHOW_API_DOCS = settings.ENVIRONMENT != "production"

app = FastAPI(
    title="AI Book Summarizer",
    description="An API that summarizes books using AI.",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs" if SHOW_API_DOCS else None,
    redoc_url="/redoc" if SHOW_API_DOCS else None,
    openapi_url="/openapi.json" if SHOW_API_DOCS else None,
    contact={
        "name": "Jarvis 2077",
        "email": "jarvisdev2077@gmail.com"
    }
)

if settings.BACKEND_CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[str(origin)
                       for origin in settings.BACKEND_CORS_ORIGINS],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

app.add_middleware(GZipMiddleware, minimum_size=1000)


@app.exception_handler(AppError)
async def app_error_handler(request: Request, exc: AppError):
    return JSONResponse(
        status_code=exc.status_code,
        content={"message": exc.detail, "data": None, "success": False},
        headers=exc.headers,
    )


app.include_router(api_router, prefix=settings.API_V1_PREFIX)


@app.get("/",  tags=["Root"])
async def home():
    links = {
        "name": settings.PROJECT_NAME,
        "health": f"{settings.API_V1_PREFIX}/health",
        "projects": f"{settings.API_V1_PREFIX}/project"
    }
    if SHOW_API_DOCS:
        links["docs"] = "/docs"
    return links

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        reload=True,
        port=8000,
    )
