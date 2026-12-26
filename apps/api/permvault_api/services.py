"""Everything a route needs, built once at start-up."""

from dataclasses import dataclass
from typing import Annotated, cast

from fastapi import Depends, Request
from permvault_core.acl import AclContext, MissingAclError
from permvault_core.bm25 import Bm25Index
from permvault_core.metadata import MetadataStore
from permvault_core.store import SecuredStore

from agents.graph.graph import AgentDeps
from agents.graph.llm import LlmClient, OpenAICompatibleLlm, StubLlm
from permvault_api.metrics import Metrics
from permvault_api.settings import Settings
from pipelines.retrieve.encoders import make_dense, make_reranker, make_visual
from pipelines.retrieve.latency import LatencyTracker
from pipelines.retrieve.pipeline import RetrievalPipeline


@dataclass(frozen=True, slots=True)
class Services:
    metadata: MetadataStore
    pipeline: RetrievalPipeline
    agent: AgentDeps


def make_llm(settings: Settings) -> LlmClient:
    if settings.llm == "stub":
        return StubLlm()
    return OpenAICompatibleLlm(settings.llm_base_url, settings.llm_model, settings.llm_api_key)


def build_services(settings: Settings, metrics: Metrics) -> Services:
    metadata = MetadataStore(settings.db_path)
    bm25 = Bm25Index()
    bm25.add(metadata.lexical_docs())
    pipeline = RetrievalPipeline(
        SecuredStore.connect(
            settings.qdrant_url,
            settings.qdrant_api_key,
            bm25,
            pages_variant=settings.pages_variant,
        ),
        metadata,
        make_dense(),
        make_reranker(),
        make_visual(),
        LatencyTracker(metrics.observe_stage),
    )
    return Services(metadata, pipeline, AgentDeps(pipeline.search, make_llm(settings)))


def get_acl(request: Request) -> AclContext:
    acl = getattr(request.state, "acl", None)
    if not isinstance(acl, AclContext):  # a route was reached around the middleware
        raise MissingAclError("no access context")
    return acl


def get_services(request: Request) -> Services:
    return cast(Services, request.app.state.services)


def get_metrics(request: Request) -> Metrics:
    return cast(Metrics, request.app.state.metrics)


def get_settings(request: Request) -> Settings:
    return cast(Settings, request.app.state.settings)


Acl = Annotated[AclContext, Depends(get_acl)]
Svc = Annotated[Services, Depends(get_services)]
Met = Annotated[Metrics, Depends(get_metrics)]
Conf = Annotated[Settings, Depends(get_settings)]
