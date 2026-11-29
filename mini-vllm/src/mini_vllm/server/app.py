"""FastAPI application factory.

The lifespan hook loads the model once and starts the scheduler thread; every
endpoint then talks to that single engine. Uvicorn workers must stay at 1
(one model, one scheduler); concurrency comes from continuous batching, not
from process replication.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.types import Receive, Scope, Send

from mini_vllm import __version__
from mini_vllm.config import EngineConfig

_DESCRIPTION = """
An educational LLM inference engine with a custom decoding loop, KV cache,
continuous batching, SSE streaming, and OpenAI-style endpoints.

Generation endpoints: `/v1/completions`, `/v1/chat/completions` (set
`"stream": true` for Server-Sent Events). Introspection: `/health`,
`/models`, `/metrics`, `/metrics/prometheus`, `/tokenize`, `/benchmark`.
UI: [/dashboard](/dashboard).
"""

STATIC_DIR = Path(__file__).resolve().parent.parent / "dashboard" / "static"


class _SpecLabCORS(CORSMiddleware):
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"] in {"/health", "/benchmark"}:
            await super().__call__(scope, receive, send)
        else:
            await self.app(scope, receive, send)


def create_app(
    config: EngineConfig | None = None, replica_devices: list[str] | None = None
) -> FastAPI:
    config = config or EngineConfig.from_env()
    replica_devices = replica_devices or [config.device]

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        import transformers

        from mini_vllm.engine.generation import GenerationEngine
        from mini_vllm.engine.model_loader import load_model
        from mini_vllm.engine.scheduler import Scheduler, SchedulerLoop
        from mini_vllm.metrics import MetricsCollector
        from mini_vllm.server.replicas import ReplicaRouter, ServingReplica
        from mini_vllm.server.speclab import SpecLabBenchmark
        from mini_vllm.utils.logging import get_logger

        log = get_logger("mini_vllm.server")
        transformers.logging.set_verbosity_error()

        collector = MetricsCollector()
        replicas: list[ServingReplica] = []
        try:
            for idx, device in enumerate(replica_devices):
                replica_config = replace(config, device=device)
                log.info(
                    "Loading replica %d/%d: %s on %s ...",
                    idx + 1,
                    len(replica_devices),
                    config.model_name,
                    device,
                )
                loaded = load_model(
                    config.model_name, device=replica_config.device, dtype=replica_config.dtype
                )
                engine = GenerationEngine(loaded)
                scheduler = Scheduler(
                    engine,
                    max_batch_size=replica_config.max_batch_size,
                    on_event=collector.on_event,
                    cache_backend=replica_config.cache_backend,
                    block_size=replica_config.block_size,
                    pool_blocks=replica_config.pool_blocks,
                    prefill_chunk_size=replica_config.prefill_chunk_size,
                    enable_prefix_caching=replica_config.prefix_caching,
                )
                loop = SchedulerLoop(scheduler)
                loop.start()
                replicas.append(
                    ServingReplica(
                        replica_id=f"replica-{idx}",
                        loaded=loaded,
                        engine=engine,
                        scheduler=scheduler,
                        loop=loop,
                    )
                )
                log.info(
                    "Replica %d ready: %s on %s (%s), max batch size %d",
                    idx,
                    loaded.name,
                    loaded.device_name,
                    str(loaded.dtype).removeprefix("torch."),
                    replica_config.max_batch_size,
                )
            primary = replicas[0]
            draft = None
            if config.draft_model:
                log.info("Loading SpecLab draft: %s", config.draft_model)
                if config.draft_model == primary.loaded.name:
                    draft = primary.engine
                else:
                    draft = GenerationEngine(
                        load_model(
                            config.draft_model,
                            device=str(primary.loaded.device),
                            dtype=config.dtype,
                        )
                    )
        except Exception:
            for replica in replicas:
                replica.loop.stop()
            raise

        router = ReplicaRouter(replicas)
        primary = router.primary
        log.info(
            "Ready: %s across %d replica(s): %s",
            primary.loaded.name,
            len(replicas),
            ", ".join(r.loaded.device_name for r in replicas),
        )

        app.state.ctx = SimpleNamespace(
            config=config,
            loaded=primary.loaded,
            engine=primary.engine,
            scheduler=primary.scheduler,
            loop=primary.loop,
            replicas=replicas,
            router=router,
            collector=collector,
            speclab=SpecLabBenchmark(
                primary.engine, draft, primary.loop.model_lock, config.speclab_prompts
            ),
            started_at=time.time(),
        )
        try:
            yield
        finally:
            router.stop()

    app = FastAPI(
        title="mini-vLLM",
        version=__version__,
        description=_DESCRIPTION,
        lifespan=lifespan,
    )

    from mini_vllm.server.routes import router

    app.add_middleware(
        _SpecLabCORS,
        allow_origins=config.speclab_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    app.include_router(router)

    if STATIC_DIR.exists():
        app.mount("/dashboard", StaticFiles(directory=STATIC_DIR, html=True), name="dashboard")

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/dashboard/")

    return app
