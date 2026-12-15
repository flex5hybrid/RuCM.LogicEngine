import argparse
import os
import secrets
import sqlite3
import sys
from contextlib import asynccontextmanager, closing
from typing import Literal
from uuid import UUID

from fastapi import FastAPI, Header, HTTPException
from fastapi import Request as HTTPRequest
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .assets import ROOT
from .engine import Engine, Report, Request
from .formal import Formula, check


@asynccontextmanager
async def lifespan(app):
    app.state.engine = Engine()
    yield
    del app.state.engine


app = FastAPI(lifespan=lifespan, version="0.1.0", title="RuCM Logic Engine")


@app.middleware("http")
async def limit(request: HTTPRequest, call_next):
    if request.method == "POST":
        size = request.headers.get("content-length", "")
        if (
            not size.isascii()
            or not size.isdigit()
            or len(size) > 6
            or int(size) > 65536
            or "transfer-encoding" in request.headers
        ):
            return JSONResponse({"detail": "bounded content-length required"}, 413)
    return await call_next(request)


@app.get("/health")
def health():
    return {"ready": hasattr(app.state, "engine"), "mode": "shadow"}


app.post("/v1/check")(check)


@app.post("/v1/analyze")
def analyze(q: Request) -> Report:
    return app.state.engine.analyze(q)


class Event(BaseModel, extra="forbid"):
    case: UUID
    action: Literal["open", "confirm", "dismiss", "appeal", "overturn", "uphold"]
    reason: Literal["uncertain", "context", "evidence", "model_error"]


class Receipt(Event):
    sequence: int
    timestamp: str


@app.post("/v1/review")
def review(event: Event, authorization: str = Header(default="")) -> Receipt:
    key = os.getenv("RLE_REVIEW_KEY", "")
    if len(key) < 32 or not secrets.compare_digest(
        authorization.encode(), ("Bearer " + key).encode()
    ):
        raise HTTPException(403)
    transitions = {
        None: {"open"},
        "open": {"confirm", "dismiss"},
        "confirm": {"appeal"},
        "dismiss": {"appeal"},
        "appeal": {"overturn", "uphold"},
    }
    with closing(sqlite3.connect(ROOT / "reviews.db")) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, ticket TEXT, action TEXT, reason TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)"
        )
        ticket = str(event.case)
        last = db.execute(
            "SELECT action FROM events WHERE ticket=? ORDER BY seq DESC LIMIT 1",
            (ticket,),
        ).fetchone()
        if event.action not in transitions.get(last[0] if last else None, set()):
            raise HTTPException(409)
        seq, stamp = db.execute(
            "INSERT INTO events(ticket,action,reason) VALUES(?,?,?) RETURNING seq,created",
            (ticket, event.action, event.reason),
        ).fetchone()
        return Receipt(**event.model_dump(), sequence=seq, timestamp=stamp)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["serve", "check", "analyze"])
    args = parser.parse_args()
    if args.command == "serve":
        import uvicorn

        uvicorn.run(
            app,
            host=os.getenv("RLE_BIND", "127.0.0.1"),
            port=8765,
            limit_concurrency=4,
            backlog=8,
            access_log=False,
        )
        return
    payload = sys.stdin.buffer.read(65537)
    if len(payload) > 65536:
        parser.error("input too large")
    result = (
        check(Formula.model_validate_json(payload))
        if args.command == "check"
        else Engine().analyze(Request.model_validate_json(payload))
    )
    print(result.model_dump_json())
