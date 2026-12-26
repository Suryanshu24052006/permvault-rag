"""Prometheus metrics. Labels never name a tenant, user or document."""

from prometheus_client import CollectorRegistry, Counter, Histogram

STAGE_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.stage_latency = Histogram(
            "permvault_stage_latency_seconds",
            "Time spent in one retrieval stage",
            ["stage"],
            buckets=STAGE_BUCKETS,
            registry=self.registry,
        )
        self.requests = Counter(
            "permvault_requests", "Requests", ["route", "status"], registry=self.registry
        )
        self.denials = Counter(
            "permvault_acl_denials",
            "Requests stopped by access control",
            ["reason"],
            registry=self.registry,
        )
        self.retries = Counter(
            "permvault_agent_retries", "Searches repeated by the agent", registry=self.registry
        )
        self.abstentions = Counter(
            "permvault_abstentions", "Questions not answered", ["reason"], registry=self.registry
        )
        self.tokens = Counter(
            "permvault_tokens", "Model tokens used", ["kind"], registry=self.registry
        )

    def observe_stage(self, stage: str, seconds: float) -> None:
        self.stage_latency.labels(stage).observe(seconds)
