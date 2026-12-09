from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from traider.api.routers import admin, data, health, jobs, lab, live, llm, markets, meta, models, pipeline, prefs, simulations, training


def create_app() -> FastAPI:
    app = FastAPI(title="Traider API", version="0.4.0", redirect_slashes=False)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    api = FastAPI(redirect_slashes=False)
    api.include_router(health.router)
    api.include_router(meta.router)
    api.include_router(markets.router)
    api.include_router(admin.router)
    api.include_router(jobs.router)
    api.include_router(data.router)
    api.include_router(models.router)
    api.include_router(simulations.router)
    api.include_router(live.router)
    api.include_router(lab.router)
    api.include_router(llm.router)
    api.include_router(prefs.router)
    api.include_router(pipeline.router)
    api.include_router(training.router)
    app.mount("/api", api)
    return app


app = create_app()
