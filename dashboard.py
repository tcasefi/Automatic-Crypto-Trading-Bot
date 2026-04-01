"""
Live Dashboard Server
======================
Embedded aiohttp web server that serves a real-time dashboard for the trading bot.
Runs alongside the trading loop on the same event loop — no extra processes needed.

Usage (from indicator_bot.py):
    from dashboard import DashboardServer
    dashboard = DashboardServer(port=8080)
    await dashboard.start()         # call once at startup
    dashboard.broadcast(state)      # call after each scan with a dict of current state
    await dashboard.stop()          # call on shutdown
"""

import asyncio
import json
import logging
from pathlib import Path
from typing import Callable, Optional

from aiohttp import web

log = logging.getLogger("indicator_bot")


class DashboardServer:
    def __init__(self, port: int = 8080):
        self.port = port
        self._clients: set[web.WebSocketResponse] = set()
        self._app = web.Application()
        self._app.router.add_get("/", self._serve_html)
        self._app.router.add_get("/ws", self._ws_handler)
        self._runner: web.AppRunner | None = None
        self._last_state: dict | None = None
        self._on_close_position: Optional[Callable] = None

    def set_close_handler(self, handler: Callable):
        """Register a callback for manual position close requests from the UI."""
        self._on_close_position = handler

    async def start(self):
        """Start the HTTP + WebSocket server in the background."""
        self._runner = web.AppRunner(self._app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "0.0.0.0", self.port)
        await site.start()
        log.info(f"📊 Dashboard running at http://localhost:{self.port}")

    async def stop(self):
        """Gracefully shut down the server."""
        for ws in list(self._clients):
            await ws.close()
        if self._runner:
            await self._runner.cleanup()

    def broadcast(self, state: dict):
        """Push the latest state to all connected WebSocket clients."""
        self._last_state = state
        payload = json.dumps(state, default=str)
        stale = set()
        for ws in list(self._clients):
            if ws.closed:
                stale.add(ws)
                continue
            try:
                asyncio.ensure_future(self._safe_send(ws, payload))
            except Exception:
                stale.add(ws)
        self._clients -= stale

    async def _safe_send(self, ws: web.WebSocketResponse, payload: str):
        try:
            if not ws.closed:
                await ws.send_str(payload)
        except (ConnectionResetError, ConnectionError, Exception):
            self._clients.discard(ws)

    async def _serve_html(self, request: web.Request) -> web.Response:
        html_path = Path(__file__).parent / "dashboard.html"
        if not html_path.exists():
            return web.Response(text="dashboard.html not found", status=404)
        return web.FileResponse(html_path)

    async def _ws_handler(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=20.0)
        await ws.prepare(request)
        self._clients.add(ws)
        log.info(f"📊 Dashboard client connected ({len(self._clients)} total)")

        if self._last_state:
            await ws.send_str(json.dumps(self._last_state, default=str))

        try:
            async for msg in ws:
                if msg.type == web.WSMsgType.TEXT:
                    try:
                        cmd = json.loads(msg.data)
                        if cmd.get("action") == "close_position" and self._on_close_position:
                            coin = cmd.get("coin", "")
                            exchange = cmd.get("exchange", "")
                            asyncio.ensure_future(self._on_close_position(coin, exchange))
                            await ws.send_str(json.dumps({"ack": True, "msg": f"Closing {coin} on {exchange}"}))
                    except Exception as e:
                        await ws.send_str(json.dumps({"ack": False, "msg": str(e)}))
        finally:
            self._clients.discard(ws)
            log.info(f"📊 Dashboard client disconnected ({len(self._clients)} total)")
        return ws
