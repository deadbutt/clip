"""直播工作台的 HTTP 接口。"""
import asyncio
from pathlib import Path

from fastapi import HTTPException, Request

from .live_streams import SUPPORTED_PLATFORM_HOSTS


def register_live_routes(app, live_streams, manager):
    @app.get("/api/live/platforms")
    def platforms():
        return {"platforms": list(SUPPORTED_PLATFORM_HOSTS), "engines": live_streams.resolver.runtime_info()}

    @app.get("/api/live/sessions")
    def sessions():
        return {"sessions": live_streams.list()}

    @app.post("/api/live/sessions")
    async def add(request: Request):
        payload = await request.json()
        if not isinstance(payload, dict):
            raise HTTPException(400, "需要直播链接设置对象")
        try:
            session = await asyncio.to_thread(live_streams.add, payload.get("url"), payload.get("quality", "best"))
            return session.to_dict()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    def get(session_id):
        try:
            return live_streams.get(session_id)
        except KeyError as exc:
            raise HTTPException(404, "直播间不存在") from exc

    @app.post("/api/live/sessions/{session_id}/{action}")
    async def action(session_id: str, action: str):
        get(session_id)
        handlers = {"resolve": live_streams.resolve, "record": live_streams.start_recording, "stop": live_streams.stop_recording}
        if action not in handlers:
            raise HTTPException(404, "未知直播操作")
        try:
            return (await asyncio.to_thread(handlers[action], session_id)).to_dict()
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.delete("/api/live/sessions/{session_id}")
    async def delete(session_id: str):
        get(session_id)
        await asyncio.to_thread(live_streams.remove, session_id)
        return {"ok": True}

    @app.post("/api/live/recordings/{session_id}/transcribe")
    async def transcribe(session_id: str):
        session = get(session_id)
        if session.process is not None:
            raise HTTPException(409, "请先停止录制并等待文件保存完成")
        path = Path(session.recording_path)
        if not path.is_file():
            raise HTTPException(409, "录制文件尚未生成")
        job = await asyncio.to_thread(manager.create_job_from_file, path, media_name=path.name)
        return job.to_dict()
