"""Who is asking, and the filter that follows from it."""

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Self

from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError
from pydantic.types import StrictStr
from qdrant_client import models


class MissingAclError(PermissionError):
    """No usable tenant, user or roles. The request must stop before any store is called."""


NonBlank = Annotated[StrictStr, StringConstraints(strip_whitespace=True, min_length=1)]


class AclContext(BaseModel):
    """A verified identity. Build it from token claims, never from request input."""

    model_config = ConfigDict(frozen=True)

    tenant_id: NonBlank
    user_id: NonBlank
    roles: frozenset[NonBlank]

    @classmethod
    def from_claims(cls, claims: Mapping[str, Any]) -> Self:
        roles = claims.get("roles")
        if not isinstance(roles, list) or not roles:
            raise MissingAclError("token has no roles")
        try:
            return cls(
                tenant_id=claims.get("tenant_id"),  # type: ignore[arg-type]
                user_id=claims.get("sub"),  # type: ignore[arg-type]
                roles=frozenset(roles),
            )
        except (ValidationError, TypeError) as exc:
            raise MissingAclError("token has no usable tenant, user or roles") from exc


@dataclass(frozen=True, slots=True)
class AclPredicate:
    """The mandatory filter: same tenant, and at least one shared role."""

    tenant_id: str
    roles: frozenset[str]

    @classmethod
    def from_context(cls, ctx: AclContext | None) -> Self:
        # Checked again here because a context can be built without validation.
        if ctx is None or not ctx.tenant_id or not ctx.user_id or not ctx.roles:
            raise MissingAclError("access context is missing or incomplete")
        return cls(tenant_id=ctx.tenant_id, roles=ctx.roles)

    def to_qdrant(self) -> models.Filter:
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="tenant_id", match=models.MatchValue(value=self.tenant_id)
                ),
                models.FieldCondition(
                    key="allowed_roles", match=models.MatchAny(any=sorted(self.roles))
                ),
            ]
        )

    def allows(self, tenant_id: str, allowed_roles: Collection[str]) -> bool:
        return tenant_id == self.tenant_id and not self.roles.isdisjoint(allowed_roles)
