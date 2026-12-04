
from functools import lru_cache
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=True,
        extra="ignore",
    )

    PROJECT_NAME: str
    API_V1_PREFIX: str = "/api/v1"

    DEEPSEEK_API_KEY: str
    DEEPSEEK_BASE_URL: str = 'https://api.deepseek.com'
    DATABASE_URL: str
    DEBUG: bool = False
    ENVIRONMENT: Literal["development",
                         "staging", "production"] = "development"
    BACKEND_CORS_ORIGINS: list[str] = [
        "http://localhost:3026",
        "http://localhost:8000",
        "https://lumen-ai.up.railway.app",
    ]
    REDIS_URL: str
    SECRET_KEY: str

    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 15
    REFRESH_TOKEN_EXPIRE_DAYS: int = 30

    ACCESS_COOKIE_NAME: str = "access_token"
    REFRESH_COOKIE_NAME: str = "refresh_token"

    DAILY_SUMMARY_LIMIT: int = 3

    # Character-based knobs for the legacy processor_service pipeline.
    SUMMARY_CHUNK_SIZE: int = 20000
    SUMMARY_CHUNK_OVERLAP: int = 400
    SUMMARY_MAX_CONCURRENCY: int = 15

    CHUNK_ENCODING: str = "cl100k_base"
    SUMMARY_CHUNK_TOKENS: int = 6000
    SUMMARY_CHUNK_OVERLAP_TOKENS: int = 200

    RAG_CHUNK_TOKENS: int = 800
    RAG_CHUNK_OVERLAP_TOKENS: int = 120
    # Retrieve this many nearest chunks and let the model pick the best
    # RAG_RERANK_KEEP of them for the answer. 0 turns reranking off (plain nearest-k).
    RAG_RERANK_CANDIDATES: int = 0
    RAG_RERANK_KEEP: int = 6

    # Embedding / pgvector tuning. Must match the embedding model's output dim.
    # Default 1536 matches OpenAI's text-embedding-3-small.
    EMBEDDING_DIMENSION: int = 1536
    OPENAI_API_KEY: str
    EMBEDDING_MODEL: str = "text-embedding-3-small"

    CONVERSATION_MODEL: str = "deepseek-v4-flash"
    # Which provider writes the answer: "deepseek" (default) or "openai", which
    # uses OPENAI_API_KEY and the model named in CONVERSATION_MODEL.
    CONVERSATION_PROVIDER: str = "deepseek"
    # Optional reasoning effort for OpenAI reasoning models (for example "low"),
    # so hidden reasoning does not use up the answer's token allowance.
    CONVERSATION_REASONING_EFFORT: str | None = None

    DEEPSEEK_TIMEOUT_SECONDS: float = 120.0
    DEEPSEEK_REDUCE_TIMEOUT_SECONDS: float = 300.0
    DEEPSEEK_MAX_RETRIES: int = 3

    # Background job leases (app/services/jobs). A worker that claims a job
    # owns it for JOB_LEASE_SECONDS and renews every JOB_HEARTBEAT_SECONDS; a
    # job past its lease is presumed abandoned by a dead worker. Keep the lease
    # several heartbeats long so one slow beat never looks like a crash.
    JOB_LEASE_SECONDS: int = 180
    JOB_HEARTBEAT_SECONDS: int = 30
    # Automatic re-runs of document and legacy summary jobs before they FAIL.
    # Chat turns are never re-run automatically; the user presses Retry.
    JOB_MAX_ATTEMPTS: int = 2
    JOB_SWEEP_INTERVAL_SECONDS: int = 60
    # A job still PENDING after this long never reached a worker (lost message).
    JOB_STALE_PENDING_SECONDS: int = 600
    # On worker shutdown, how long interrupted jobs get to hand themselves back
    # (PENDING + re-queue, or worker_lost). Must fit inside the worker's
    # --shutdown-timeout and the platform's stop grace period.
    JOB_SHUTDOWN_HANDBACK_SECONDS: int = 20

    # Live answer text (app/services/run_events.py). The worker appends text to
    # a short-lived Redis stream per run; the API relays it to the browser.
    # The stream expires RUN_EVENTS_TTL_SECONDS after its last write, is capped
    # at roughly RUN_EVENTS_MAXLEN entries, and writes are batched into one
    # entry per RUN_EVENTS_FLUSH_SECONDS so a token never costs a round trip.
    RUN_EVENTS_TTL_SECONDS: int = 600
    RUN_EVENTS_MAXLEN: int = 5000
    RUN_EVENTS_FLUSH_SECONDS: float = 0.05
    # A hung Redis must never stall the answer: give up on live text after this.
    RUN_EVENTS_TIMEOUT_SECONDS: float = 2.0
    # How long a reader waits for new text before checking the run's status,
    # how often it sends a keep-alive when nothing arrives, and the longest one
    # connection is held open (the client reconnects and resumes after that).
    RUN_STREAM_BLOCK_MS: int = 1000
    RUN_STREAM_PING_SECONDS: int = 15
    RUN_STREAM_MAX_SECONDS: int = 330

    @property
    def rag_chunking_version(self) -> str:
        """Identifies how a stored generation was split.

        Stamped onto every EmbeddingGeneration, so changing the sizes above
        makes existing generations identifiable as stale. Bump the trailing
        version when the splitting strategy changes, not just its sizes.
        """
        return (
            f"rag-{self.CHUNK_ENCODING}-{self.RAG_CHUNK_TOKENS}"
            f"-{self.RAG_CHUNK_OVERLAP_TOKENS}-v1"
        )

    @property
    def cookie_secure(self) -> bool:
        """HTTPS-only cookies everywhere but local development over http."""
        return self.ENVIRONMENT != "development"

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def use_asyncpg_driver(cls, value: str) -> str:
        """Convert provider PostgreSQL URLs to SQLAlchemy's asyncpg URL."""
        if value.startswith("postgres://"):
            return value.replace("postgres://", "postgresql+asyncpg://", 1)
        if value.startswith("postgresql://"):
            return value.replace("postgresql://", "postgresql+asyncpg://", 1)
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore


settings = get_settings()
