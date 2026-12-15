from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from rle import api
from rle.client import discord_public
from rle.engine import Request, guard


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as c:
        yield c


def test_api(client):
    assert client.get("/health").json()["ready"]
    assert (
        client.post("/v1/check", json={"clauses": [["a"], ["!a"]]}).json()["status"]
        == "unsat"
    )
    assert (
        client.post("/v1/analyze", json={"text": " ", "language": "en"}).status_code
        == 422
    )
    assert client.post("/v1/analyze", content="a" * 65537).status_code == 413
    response = client.post("/v1/analyze", json={"text": "sensitive", "language": "bad"})
    assert response.status_code == 422 and "sensitive" not in response.text
    with pytest.raises(ValueError):
        Request(text="a", language="en", context=["a"] * 9)


@pytest.mark.parametrize(
    "a,b,lang",
    [
        ("The door is open.", "The door is closed.", "en"),
        ("Кот спит.", "Кот не спит.", "ru"),
    ],
)
def test_pair(client, a, b, lang):
    r = client.post(
        "/v1/analyze", json={"text": b, "language": lang, "context": ["other", a, a]}
    ).json()
    assert [p["index"] for p in r["pairs"]] == [1, 2]
    p = r["pairs"][0]
    assert p["hypothesis_span"] == [0, len(b)]
    assert sum(p["scores"].values()) == pytest.approx(1)
    assert r["mode"] == "shadow"
    assert p["candidate"] == "contradiction"


@pytest.mark.parametrize(
    "text,reason",
    [
        ("Я передумал", "revision"),
        ("I changed my mind", "revision"),
        ("вчера", "context"),
        ("just kidding", "irony"),
        ("«да»", "quotation"),
    ],
)
def test_guard(text, reason):
    assert guard(text) == reason


def test_caution(client):
    q = {"text": "Теперь я передумал", "language": "ru", "context": ["Да"]}
    assert (
        client.post("/v1/analyze", json=q).json()["pairs"][0]["candidate"] == "abstain"
    )


def test_long_input_abstains(client):
    q = {"text": "да " * 300, "language": "ru", "context": ["да"]}
    result = client.post("/v1/analyze", json=q).json()
    assert result["caution"] == "length"
    assert result["fallacy"]["label"] == result["claim"]["label"] == "abstain"
    assert len(result["model_id"]) == 64
    assert result["pairs"][0]["scores"] == {}


def test_discord(client):
    calls = []

    def mock(req):
        calls.append(req.content)
        return httpx.Response(
            200,
            json=client.post(
                req.url.path,
                content=req.content,
                headers={"content-type": "application/json"},
            ).json(),
        )

    with httpx.Client(
        base_url="http://localhost", transport=httpx.MockTransport(mock)
    ) as c:
        msg = {"channel_id": "room", "content": "Hello", "author": {"id": "secret"}}
        opts = {"authorized": True, "informed": True, "public_channels": {"room"}}
        assert discord_public(msg, "en", c, **opts) is None
        msg["guild_id"] = "guild"
        assert discord_public(msg, "en", c, **{**opts, "authorized": "false"}) is None
        assert discord_public({**msg, "webhook_id": "hook"}, "en", c, **opts) is None
        assert discord_public({**msg, "channel_id": "private"}, "en", c, **opts) is None
        assert discord_public(msg, "en", c) is None
        assert discord_public(msg, "en", c, **opts).mode == "shadow"
        assert len(calls) == 1 and b"secret" not in calls[0]


def test_review(client, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setenv("RLE_REVIEW_KEY", "k" * 32)
    event = {"case": str(uuid4()), "reason": "context", "action": "open"}
    assert client.post("/v1/review", json=event).status_code == 403
    for i, action in enumerate(["open", "confirm", "appeal", "overturn", "appeal"]):
        event["action"] = action
        res = client.post(
            "/v1/review", json=event, headers={"Authorization": "Bearer " + "k" * 32}
        )
        assert res.status_code == (409 if i == 4 else 200)
        if i < 4:
            assert res.json()["sequence"] == i + 1
    url = "/v1/review/" + event["case"]
    assert client.get(url).status_code == 403
    headers = {"Authorization": "Bearer " + "k" * 32}
    assert [r["action"] for r in client.get(url, headers=headers).json()] == [
        "open",
        "confirm",
        "appeal",
        "overturn",
    ]
    assert client.get("/v1/review/" + str(uuid4()), headers=headers).json() == []


def test_infer_http(client):
    argument = {"premises": [["!a", "b"], ["b"]], "conclusion": [["a"]]}
    response = client.post("/v1/infer", json=argument)
    assert response.status_code == 200
    assert response.json() == {
        "status": "invalid", "countermodel": {"a": False, "b": True}
    }
    argument["conclusion"] = []
    assert client.post("/v1/infer", json=argument).status_code == 422


# Owner's manual acceptance cases on the isolated Debian preview at 9d8b0b7.
# Development regressions only: never use these examples as training data.
GENERALIZATION = (
    "Два игрока пожаловались на голосовой чат, следовательно, "
    "всё сообщество против голосового чата."
)


def test_preview_argument_spans(client):
    result = client.post(
        "/v1/analyze", json={"language": "ru", "text": GENERALIZATION}
    ).json()
    assert result["claim"]["label"] == "claim"
    reasoning = result["reasoning"]
    assert reasoning["status"] == "explicit_connector"
    assert GENERALIZATION[slice(*reasoning["premise_span"])] == (
        "Два игрока пожаловались на голосовой чат"
    )
    assert GENERALIZATION[slice(*reasoning["connector_span"])] == "следовательно"
    assert GENERALIZATION[slice(*reasoning["conclusion_span"])] == (
        "всё сообщество против голосового чата."
    )


@pytest.mark.xfail(
    strict=True,
    reason="Known preview false negative; remove marker when the detector is corrected.",
)
def test_preview_hasty_generalization(client):
    response = client.post(
        "/v1/analyze", json={"language": "ru", "text": GENERALIZATION}
    )
    response.raise_for_status()
    assert response.json()["fallacy"]["label"] == "fallacy"


def test_preview_opposing_claims(client):
    result = client.post(
        "/v1/analyze",
        json={
            "language": "ru",
            "text": "Голосовой чат ухудшает качество ролевой игры.",
            "context": ["Голосовой чат улучшает качество ролевой игры."],
        },
    ).json()
    assert result["claim"]["label"] == "claim"
    assert result["pairs"][0]["candidate"] == "contradiction"
    assert result["truth"] == "unverified"
    assert result["mode"] == "shadow"


def test_preview_revised_opinion(client):
    response = client.post(
        "/v1/analyze",
        json={
            "language": "ru",
            "text": "Я передумал. Голосовой чат ухудшает качество ролевой игры.",
            "context": ["Голосовой чат улучшает качество ролевой игры."],
        },
    )
    response.raise_for_status()
    result = response.json()
    assert result["caution"] == "revision"
    assert result["fallacy"]["label"] == "abstain"
    assert result["pairs"][0]["candidate"] == "abstain"
    assert result["pairs"][0]["caution"] == "revision"


@pytest.mark.parametrize(
    "text,label",
    [
        (
            "Твоё предложение по балансу бесполезно, потому что ты идиот.",
            "fallacy",
        ),
        (
            (
                "Из 100 опрошенных игроков 80 поддержали голосовой чат, следовательно, "
                "большинство опрошенных поддерживает голосовой чат."
            ),
            "no_fallacy",
        ),
    ],
)
def test_preview_argument_classification(client, text, label):
    response = client.post("/v1/analyze", json={"language": "ru", "text": text})
    response.raise_for_status()
    result = response.json()
    assert result["claim"]["label"] == "claim"
    assert result["reasoning"]["status"] == "explicit_connector"
    assert result["fallacy"]["label"] == label
    assert result["truth"] == "unverified"


def test_preview_generalization_review_signal(client):
    result = client.post(
        "/v1/analyze", json={"language": "ru", "text": GENERALIZATION}
    ).json()
    review = result["argument_review"]
    assert review["status"] == "structure_only"
    assert review["findings"][0]["kind"] == "sample_to_population"
    assert result["truth"] == "unverified"


def test_preview_review_guard(client):
    result = client.post(
        "/v1/analyze",
        json={"language": "ru", "text": "Я передумал. " + GENERALIZATION},
    ).json()
    assert result["argument_review"] == {"status": "abstain", "findings": []}


def test_formalize_http(client):
    response = client.post(
        "/v1/formalize",
        json={"text": "Если A, то B.\nB.\nСледовательно, A.", "language": "ru"},
    )
    response.raise_for_status()
    result = response.json()
    assert result["status"] == "candidate"
    assert result["inference"]["status"] == "invalid"
    assert result["requires_human_confirmation"] is True
    assert result["truth"] == "unverified"
    assert client.post("/v1/formalize", json={"text": "A", "language": "bad"}).status_code == 422
