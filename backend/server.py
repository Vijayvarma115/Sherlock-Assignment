"""
FastAPI server. Streams live confidence snapshots over WebSocket while
replaying a chosen scenario, and serves the static dashboard.

In production this same server would receive a real event stream from a
meeting-bot adapter (see ARCHITECTURE.md) instead of the simulator, and
push snapshots to Sherlock's own dashboard/backend instead of (or in
addition to) this reference frontend.
"""

import asyncio
import json
import os

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from .simulator import get_scenario, SCENARIOS
from .orchestrator import Orchestrator

app = FastAPI(title="Sherlock Candidate Identification Engine")

FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")


@app.get("/")
def index():
    path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(path):
        return FileResponse(path)
    return HTMLResponse("<h1>frontend/index.html not found</h1>")


@app.get("/api/scenarios")
def list_scenarios():
    return {"scenarios": list(SCENARIOS.keys())}


@app.websocket("/ws/{scenario_name}")
async def ws_scenario(websocket: WebSocket, scenario_name: str):
    await websocket.accept()
    try:
        meta, events, ground_truth = get_scenario(scenario_name)
    except ValueError as e:
        await websocket.send_json({"error": str(e)})
        await websocket.close()
        return

    queue: asyncio.Queue = asyncio.Queue()

    def on_update(t, snap):
        snap["ground_truth"] = ground_truth
        snap["candidate_name_on_file"] = meta.candidate_name
        queue.put_nowait(snap)

    orch = Orchestrator(meta, on_update=on_update)

    async def producer():
        last_t = 0
        for ev in events:
            await asyncio.sleep(min(max(ev.t - last_t, 0), 3) * 0.25)
            last_t = ev.t
            orch.process_event(ev)
        await queue.put(None)  # sentinel: done

    task = asyncio.create_task(producer())
    try:
        while True:
            snap = await queue.get()
            if snap is None:
                await websocket.send_json({"done": True})
                break
            await websocket.send_text(json.dumps(snap, default=str))
    except WebSocketDisconnect:
        pass
    finally:
        task.cancel()


# serve any other static assets (css/js) if added later
if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
