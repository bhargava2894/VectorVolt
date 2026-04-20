from __future__ import annotations
import csv
import os
from datetime import date
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
import config

app = FastAPI(title="VectorVolt Dashboard")
_TEMPLATES_DIR = os.path.join(os.path.dirname(__file__), "templates")
templates = Jinja2Templates(directory=_TEMPLATES_DIR)
TRADE_LOG_PATH = os.environ.get("TRADE_LOG", "logs/trades_paper.csv")


def _load_trades(path: str, limit: int = 20) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[-limit:]


def _daily_summary(trades: list[dict]) -> dict:
    today = date.today().isoformat()
    today_trades = [t for t in trades if t.get("timestamp", "").startswith(today)]
    total_pnl = sum(float(t["pnl"]) for t in today_trades)
    wins = sum(1 for t in today_trades if float(t["pnl"]) > 0)
    return {
        "pnl": round(total_pnl, 2),
        "wins": wins,
        "losses": len(today_trades) - wins,
        "trade_count": len(today_trades),
        "trades_left": max(0, config.MAX_TRADES_DAY - len(today_trades)),
    }


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    all_trades = _load_trades(TRADE_LOG_PATH, limit=20)
    summary = _daily_summary(all_trades)
    return templates.TemplateResponse("index.html", {
        "request": request,
        "capital": config.CAPITAL,
        "config": config,
        "summary": summary,
        "trades": list(reversed(all_trades)),
    })


@app.get("/api/trades")
async def api_trades():
    return _load_trades(TRADE_LOG_PATH, limit=50)
