import httpx

from .engine import Report, Request


def community(q: Request, client: httpx.Client) -> Report:
    response = client.post("/v1/analyze", json=q.model_dump(), timeout=5)
    response.raise_for_status()
    return Report.model_validate(response.json())


def discord_public(
    payload: dict,
    language: str,
    client: httpx.Client,
    *,
    authorized=False,
    informed=False,
    public_channels=frozenset(),
):
    if not (
        authorized
        and informed
        and payload.get("guild_id")
        and payload.get("channel_id") in public_channels
    ) or payload.get("author", {}).get("bot", False):
        return None
    return community(Request(text=payload["content"], language=language), client)
