"""Serving replicas and request routing.

Single-device serving is just one replica. Data-parallel serving creates one
replica per device, each with its own model, scheduler, and scheduler thread.
The HTTP API routes each request to the least-loaded replica.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from mini_vllm.engine.generation import GenerationEngine
from mini_vllm.engine.model_loader import LoadedModel
from mini_vllm.engine.scheduler import Request, Scheduler, SchedulerLoop


@dataclass
class ServingReplica:
    replica_id: str
    loaded: LoadedModel
    engine: GenerationEngine
    scheduler: Scheduler
    loop: SchedulerLoop

    @property
    def load(self) -> int:
        return (
            self.scheduler.queue_depth()
            + len(self.scheduler.active)
            + len(self.scheduler.prefilling)
        )

    def submit(self, request: Request) -> Request:
        request.replica_id = self.replica_id
        return self.loop.submit(request)

    def to_status(self) -> dict:
        return {
            "id": self.replica_id,
            "device": self.loaded.device_name,
            "load": self.load,
            "queue_depth": self.scheduler.queue_depth(),
            "active": len(self.scheduler.active),
            "prefilling": len(self.scheduler.prefilling),
            "ticks": len(self.scheduler.ticks),
            "preemptions": self.scheduler.preemption_count,
            "cache": self.scheduler.backend.memory_stats(),
        }


class ReplicaRouter:
    """Least-loaded routing over independent scheduler loops."""

    def __init__(self, replicas: list[ServingReplica]):
        if not replicas:
            raise ValueError("ReplicaRouter requires at least one replica")
        self.replicas = replicas
        self._lock = threading.Lock()
        self._next = 0

    @property
    def primary(self) -> ServingReplica:
        return self.replicas[0]

    @property
    def model_name(self) -> str:
        return self.primary.loaded.name

    def choose(self) -> ServingReplica:
        with self._lock:
            # Rotate the list before sorting so equal-load requests distribute
            # across replicas instead of sticking to index 0.
            rotated = self.replicas[self._next :] + self.replicas[: self._next]
            replica = min(rotated, key=lambda r: r.load)
            self._next = (self.replicas.index(replica) + 1) % len(self.replicas)
            return replica

    def submit(self, request: Request) -> ServingReplica:
        replica = self.choose()
        replica.submit(request)
        return replica

    def stop(self) -> None:
        for replica in self.replicas:
            replica.loop.stop()

    def status(self) -> list[dict]:
        return [replica.to_status() for replica in self.replicas]
