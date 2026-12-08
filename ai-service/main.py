"""
FastAPI entrypoint for ai-service.
Owns app lifecycle (Mongo connect/disconnect, index creation) and module mounting.
Route logic itself always lives inside modules/, never here.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI

from modules.backtest import router as backtest_router
from modules.evidence import router as evidence_router
from modules.explainability import router as explainability_router
from modules.forecasting import forecast_router
from modules.forecasting import router as forecasting_router
from modules.market_data import router as market_data_router
from modules.market_data.internal.cache_repository import ensure_indexes as ensure_ohlcv_indexes
from modules.market_data.internal.history_repository import (
    ensure_indexes as ensure_history_indexes,
)
from modules.market_data.internal.fundamentals_repository import (
    ensure_indexes as ensure_fundamentals_indexes,
)
from modules.news import router as news_router
from modules.news.internal.cache_repository import ensure_indexes as ensure_news_indexes
from modules.optimization import router as optimization_router
from modules.sentiment import ensure_indexes as ensure_sentiment_indexes
from modules.sentiment import router as sentiment_router
from modules.simulation import router as simulation_router
from shared.db.connection import close_mongo_connection, connect_to_mongo, get_database
from shared.security import require_internal_key


@asynccontextmanager
async def lifespan(app: FastAPI):
    await connect_to_mongo()
    db = get_database()
    await ensure_ohlcv_indexes(db)
    await ensure_fundamentals_indexes(db)
    await ensure_history_indexes(db)
    await ensure_news_indexes(db)
    await ensure_sentiment_indexes(db)
    yield
    await close_mongo_connection()


app = FastAPI(title="QuantAI AI Service", lifespan=lifespan)
app.middleware("http")(require_internal_key)

app.include_router(market_data_router)
app.include_router(news_router)
app.include_router(optimization_router)
app.include_router(forecasting_router)
app.include_router(forecast_router)
app.include_router(sentiment_router)
app.include_router(simulation_router)
app.include_router(explainability_router)
app.include_router(backtest_router)
app.include_router(evidence_router)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/health/db")
async def health_db():
    db = get_database()
    await db.command("ping")
    return {"status": "ok", "database": db.name}