from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict

from permvault_api.auth import DEMO_USERS, TOKEN_SECONDS, DemoUser, issue_token
from permvault_api.services import Conf

router = APIRouter()


class DemoTokenRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user: DemoUser


class DemoToken(BaseModel):
    token: str
    expires_in: int
    user: DemoUser
    tenant_id: str
    roles: list[str]


@router.post("/v1/demo/token")
def demo_token(body: DemoTokenRequest, settings: Conf) -> DemoToken:
    tenant_id, roles = DEMO_USERS[body.user]
    token = issue_token(settings, user_id=body.user, tenant_id=tenant_id, roles=roles)
    return DemoToken(
        token=token, expires_in=TOKEN_SECONDS, user=body.user, tenant_id=tenant_id, roles=roles
    )
