from __future__ import annotations
import asyncio
import inspect
import json
import threading
from pathlib import Path
from typing import Optional, Dict, Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from dk_neuro.code_sandbox import CodeSandboxManager
from dk_neuro.config import FaultConfig
from dk_neuro.dataset import SUGGESTED_PROMPTS
from dk_neuro.knowledge import COMPONENT_KNOWLEDGE, FAULT_KNOWLEDGE
from dk_neuro.trainer import DKNeuroEngine
from dk_neuro.vision_analyzer import analyze_image_b64, compute_step_vision_focus


REPO_ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"
SANDBOX_DIR = Path(__file__).resolve().parent / "sandbox_workspaces"
engine = DKNeuroEngine(CKPT_DIR)
engine.init_or_load()
sandbox = CodeSandboxManager(SANDBOX_DIR, REPO_ROOT)
gpu_lock = asyncio.Lock()

app = FastAPI(title="DK NEURO Educational LLM API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_cache_control_headers(request: Request, call_next):
    if request.method == "OPTIONS":
        from fastapi.responses import Response
        resp = Response(status_code=204)
        origin = request.headers.get("origin", "*")
        resp.headers["Access-Control-Allow-Origin"] = origin
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = request.headers.get(
            "access-control-request-headers", "*"
        )
        if request.headers.get("access-control-request-private-network") == "true":
            resp.headers["Access-Control-Allow-Private-Network"] = "true"
        resp.headers["Access-Control-Max-Age"] = "600"
        return resp
    response = await call_next(request)
    if request.headers.get("origin"):
        response.headers.setdefault("Access-Control-Allow-Private-Network", "true")
    path = request.url.path
    if path.startswith("/assets/"):
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    elif path in ("/", "/index.html") or path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "dk-neuro-bridge",
        "version": "1.0.0",
        "pna": True,
        "active_profile": engine.active_profile,
        "active_model_id": engine.active_model_id,
    }


class FaultInput(BaseModel):
    mode: str = "none"
    intensity: float = Field(default=1.0, ge=0.0, le=2.5)
    target_layer: int = Field(default=2, ge=0, le=15)
    disabled_expert: int = Field(default=-1, ge=-1, le=15)


class ChatTurnInput(BaseModel):
    prompt: str = Field(default="", max_length=32000)
    answer: str = Field(default="", max_length=48000)


class GenerateRequest(BaseModel):
    prompt: str = Field(default="", max_length=48000)
    max_new_tokens: int = Field(default=180, ge=1, le=8192)
    temperature: float = Field(default=0.05, ge=0.01, le=3.0)
    top_k: int = Field(default=8, ge=1, le=64)
    top_p: float = Field(default=0.95, ge=0.05, le=1.0)
    min_p: float = Field(default=0.0, ge=0.0, le=0.95)
    repetition_penalty: float = Field(default=1.05, ge=1.0, le=2.5)
    system_prompt: Optional[str] = Field(default=None, max_length=48000)
    rag_context: Optional[str] = Field(default=None, max_length=4000)
    images: list[str] = Field(default_factory=list)
    fault: FaultInput = Field(default_factory=FaultInput)
    history: list[ChatTurnInput] = Field(default_factory=list)
    compact_trace: bool = Field(default=False)


class VisionAnalyzeRequest(BaseModel):
    image: str = Field(..., min_length=16)


class SandboxCreateRequest(BaseModel):
    template: str = Field(default="python", max_length=24)


class SandboxFileWriteRequest(BaseModel):
    path: str = Field(..., min_length=1, max_length=200)
    content: str = Field(default="", max_length=2_000_000)


class SandboxRunRequest(BaseModel):
    runtime: str = Field(default="python", max_length=24)
    entry: str = Field(..., min_length=1, max_length=200)
    timeout_sec: int = Field(default=15, ge=2, le=60)


class TokenizeRequest(BaseModel):
    prompt: str = Field(default="")


class SwitchModelRequest(BaseModel):
    target: str = Field(..., min_length=1, max_length=128)


class InspectModelRequest(BaseModel):
    ref: str = Field(..., min_length=1, max_length=300)
    source: str = Field(default="auto", max_length=16)
    token: Optional[str] = Field(default=None, max_length=256)
    quant: Optional[str] = Field(default=None, max_length=64)


class DownloadModelRequest(BaseModel):
    model_id: Optional[str] = Field(default=None, max_length=128)
    source: str = Field(default="hf", max_length=16)
    repo_id: Optional[str] = Field(default=None, max_length=300)
    token: Optional[str] = Field(default=None, max_length=256)
    quant: Optional[str] = Field(default=None, max_length=64)


class CancelDownloadRequest(BaseModel):
    model_id: str = Field(..., min_length=1, max_length=128)


def _ensure_latest_moe_loaded() -> Dict[str, Any]:
    q_stat = engine.get_qwen_download_status()
    # Never trigger background model loading while switching models, when unloaded, or when any native backend profile is active.
    if engine._switching_model:
        return q_stat
    if engine.active_profile in ("qwen_moe", "inkling2", "universal_hf", "gguf", "unloaded"):
        return q_stat
    # Only auto-upgrade from base/ultra if no other thread is currently loading a model.
    if not engine._model_lock.acquire(blocking=False):
        return q_stat
    try:
        if engine._switching_model or engine.active_profile in ("qwen_moe", "inkling2", "universal_hf", "gguf", "unloaded"):
            return q_stat
        if q_stat["ready"]:
            engine.load_qwen_moe()
        elif engine.active_profile == "base" and engine.ultra_ckpt_path.exists():
            engine.load_ultra_bundle()
    finally:
        engine._model_lock.release()
    return q_stat


@app.get("/api/info")
def get_info() -> Dict[str, Any]:
    q_stat = _ensure_latest_moe_loaded()
    ink_stat = engine.get_inkling_download_status()

    if engine.active_profile == "unloaded":
        snap = engine._last_info_snapshot
        if snap is None:
            engine._capture_info_snapshot()
            snap = engine._last_info_snapshot
        assert snap is not None
        return {
            "model_config": snap["model_config"],
            "params": snap["params"],
            "device": snap["device"],
            "active_profile": "unloaded",
            "active_model_id": "",
            "switching": engine._switching_model,
            "switching_target": engine._switching_target,
            "has_ultra_checkpoint": engine.ultra_ckpt_path.exists(),
            "qwen_status": q_stat,
            "inkling_status": ink_stat,
            "train_step": engine.train_step_count,
            "loss_history": engine.loss_history[-200:],
            "has_base_checkpoint": engine.base_ckpt_path.exists(),
            "dataset_size": len(engine.encoded_samples),
            "suggested_prompts": SUGGESTED_PROMPTS,
            "knowledge": {
                "components": COMPONENT_KNOWLEDGE,
                "faults": FAULT_KNOWLEDGE,
            },
        }

    native = engine.get_active_native_backend()
    if native is not None:
        return {
            "model_config": native.get_config_summary(),
            "params": native.count_parameters(),
            "device": str(native.device),
            "active_profile": engine.active_profile,
            "active_model_id": engine.active_model_id,
            "switching": engine._switching_model,
            "switching_target": engine._switching_target,
            "has_ultra_checkpoint": engine.ultra_ckpt_path.exists(),
            "qwen_status": q_stat,
            "inkling_status": ink_stat,
            "train_step": engine.train_step_count,
            "loss_history": engine.loss_history[-200:],
            "has_base_checkpoint": engine.base_ckpt_path.exists(),
            "dataset_size": len(engine.encoded_samples),
            "suggested_prompts": SUGGESTED_PROMPTS,
            "knowledge": {
                "components": COMPONENT_KNOWLEDGE,
                "faults": FAULT_KNOWLEDGE,
            },
        }

    snap = engine._last_info_snapshot
    if engine._switching_model and snap is not None:
        return {
            "model_config": snap["model_config"],
            "params": snap["params"],
            "device": snap["device"],
            "active_profile": snap["active_profile"],
            "active_model_id": snap["active_model_id"],
            "switching": True,
            "switching_target": engine._switching_target,
            "has_ultra_checkpoint": engine.ultra_ckpt_path.exists(),
            "qwen_status": q_stat,
            "inkling_status": ink_stat,
            "train_step": engine.train_step_count,
            "loss_history": engine.loss_history[-200:],
            "has_base_checkpoint": engine.base_ckpt_path.exists(),
            "dataset_size": len(engine.encoded_samples),
            "suggested_prompts": SUGGESTED_PROMPTS,
            "knowledge": {
                "components": COMPONENT_KNOWLEDGE,
                "faults": FAULT_KNOWLEDGE,
            },
        }

    assert engine.model is not None
    return {
        "model_config": engine.config.to_dict(),
        "params": engine.model.count_parameters(),
        "device": str(engine.device),
        "active_profile": engine.active_profile,
        "active_model_id": engine.active_model_id,
        "switching": engine._switching_model,
        "switching_target": engine._switching_target,
        "has_ultra_checkpoint": engine.ultra_ckpt_path.exists(),
        "qwen_status": q_stat,
        "inkling_status": ink_stat,
        "train_step": engine.train_step_count,
        "loss_history": engine.loss_history[-200:],
        "has_base_checkpoint": engine.base_ckpt_path.exists(),
        "dataset_size": len(engine.encoded_samples),
        "suggested_prompts": SUGGESTED_PROMPTS,
        "knowledge": {
            "components": COMPONENT_KNOWLEDGE,
            "faults": FAULT_KNOWLEDGE,
        },
    }


@app.post("/api/model/switch")
async def switch_model(req: SwitchModelRequest) -> Dict[str, Any]:
    async with gpu_lock:
        res = await asyncio.to_thread(engine.switch_native_model, req.target)
        return res


@app.post("/api/model/unload")
async def unload_model() -> Dict[str, Any]:
    async with gpu_lock:
        return await asyncio.to_thread(engine.unload_native_model)


@app.get("/api/models/library")
def get_models_library() -> Dict[str, Any]:
    return engine.library.get_library_snapshot(engine.active_model_id)


@app.get("/api/models/search")
async def search_remote_models(q: str = "", source: str = "hf", limit: int = 16) -> Dict[str, Any]:
    try:
        return await asyncio.to_thread(engine.library.search_remote, q, source, limit)
    except Exception as exc:
        return {"source": source, "query": q, "results": [], "error": str(exc)}


@app.post("/api/models/inspect")
async def inspect_remote_model(req: InspectModelRequest) -> Dict[str, Any]:
    try:
        return await asyncio.to_thread(engine.library.inspect_remote, req.ref, req.source, req.token, req.quant)
    except Exception as exc:
        return {"compatible": False, "compat_note": f"Ошибка проверки: {exc}", "error": str(exc)}


@app.post("/api/models/download")
async def start_model_download(req: DownloadModelRequest) -> Dict[str, Any]:
    return await asyncio.to_thread(
        engine.library.start_download,
        req.model_id,
        req.source,
        req.repo_id,
        req.token,
        req.quant,
    )


@app.post("/api/models/download/cancel")
def cancel_model_download(req: CancelDownloadRequest) -> Dict[str, Any]:
    return engine.library.cancel_download(req.model_id)


@app.delete("/api/models/{model_id}")
def delete_installed_model(model_id: str) -> Dict[str, Any]:
    if engine._switching_model and engine._switching_target and model_id.lower() == engine._switching_target.lower():
        return {"status": "cannot_delete_active", "model_id": model_id}
    return engine.library.delete_model(model_id, engine.active_model_id)


@app.post("/api/models/{model_id}/ensure_mmproj")
async def ensure_model_mmproj(model_id: str) -> Dict[str, Any]:
    return await asyncio.to_thread(engine.library.ensure_mmproj_download, model_id)


@app.post("/api/vision/analyze")
async def analyze_uploaded_image(req: VisionAnalyzeRequest) -> Dict[str, Any]:
    try:
        res = await asyncio.to_thread(analyze_image_b64, req.image)
        native = engine.get_active_native_backend()
        supports_v = bool(getattr(native, "supports_vision", False)) if native is not None else False
        out = {k: v for k, v in res.items() if k != "model_data_url"}
        out["supports_vision"] = supports_v
        out["vision_mode"] = "native_mmproj" if supports_v else "metadata_only"
        return out
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Ошибка анализа изображения: {exc}")


# --- Isolated Coding Sandbox API (Python, Node.js, Rust, HTML/Three.js) ---
@app.get("/api/sandbox/vendor/three.module.js")
def serve_sandbox_three_module():
    f = sandbox.three_dir / "build" / "three.module.min.js"
    if not f.exists():
        f = sandbox.three_dir / "build" / "three.module.js"
    if not f.exists():
        raise HTTPException(status_code=404, detail="Local Three.js module not found")
    return FileResponse(str(f), media_type="application/javascript")


@app.get("/api/sandbox/vendor/addons/{subpath:path}")
def serve_sandbox_three_addon(subpath: str):
    base = (sandbox.three_dir / "examples" / "jsm").resolve()
    target = (base / subpath).resolve()
    if base not in target.parents or not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Three.js addon not found")
    return FileResponse(str(target), media_type="application/javascript")


@app.post("/api/sandbox/session")
def create_sandbox_session(req: SandboxCreateRequest) -> Dict[str, Any]:
    return sandbox.create_session(req.template)


@app.get("/api/sandbox/{session_id}/files")
def get_sandbox_files(session_id: str) -> Dict[str, Any]:
    try:
        return {"files": sandbox.list_files(session_id)}
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.put("/api/sandbox/{session_id}/file")
def put_sandbox_file(session_id: str, req: SandboxFileWriteRequest) -> Dict[str, Any]:
    try:
        return sandbox.write_file(session_id, req.path, req.content)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/sandbox/{session_id}/file")
def remove_sandbox_file(session_id: str, path: str) -> Dict[str, Any]:
    try:
        return sandbox.delete_file(session_id, path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/sandbox/{session_id}/stop")
def stop_sandbox_run(session_id: str) -> Dict[str, Any]:
    return sandbox.stop_run(session_id)


@app.get("/api/sandbox/{session_id}/artifact/{rel_path:path}")
def get_sandbox_artifact(session_id: str, rel_path: str):
    try:
        target = sandbox.resolve_artifact_path(session_id, rel_path)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return FileResponse(str(target))


@app.post("/api/sandbox/{session_id}/run")
async def run_sandbox_stream(session_id: str, req: SandboxRunRequest, request: Request) -> StreamingResponse:
    async def event_stream() -> AsyncIterator[bytes]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()

        def worker() -> None:
            try:
                for item in sandbox.run_stream(session_id, req.runtime, req.entry, req.timeout_sec):
                    loop.call_soon_threadsafe(q.put_nowait, item)
            except Exception as exc:
                loop.call_soon_threadsafe(q.put_nowait, {"type": "error", "message": str(exc)})
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)

        fut = loop.run_in_executor(None, worker)
        try:
            while True:
                if await request.is_disconnected():
                    sandbox.stop_run(session_id)
                item = await q.get()
                if item is None:
                    break
                yield (json.dumps(item, ensure_ascii=False) + "\n").encode("utf-8")
        except asyncio.CancelledError:
            sandbox.stop_run(session_id)
            raise
        finally:
            await asyncio.wrap_future(fut)

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@app.post("/api/model/load_ultra")
async def load_ultra_if_present() -> Dict[str, Any]:
    if engine._switching_model:
        return {
            "status": "switching",
            "profile": engine.active_profile,
            "model_id": engine.active_model_id,
            "switching_target": engine._switching_target,
        }
    async with gpu_lock:
        if engine.active_profile in ("qwen_moe", "inkling2", "universal_hf", "gguf") and engine.get_active_native_backend() is not None:
            return {
                "status": "already_loaded",
                "profile": engine.active_profile,
                "model_id": engine.active_model_id,
            }
        q_stat = engine.get_qwen_download_status()
        if q_stat["ready"]:
            return await asyncio.to_thread(engine.load_qwen_moe)
        import shutil
        if not engine.ultra_ckpt_path.exists():
            dl_candidate = Path.home() / "Downloads" / "dk_neuro_ultra.pt"
            if dl_candidate.exists():
                shutil.copy2(dl_candidate, engine.ultra_ckpt_path)
        if not engine.ultra_ckpt_path.exists():
            return {"status": "missing", "expected_path": str(engine.ultra_ckpt_path)}
        res = await asyncio.to_thread(engine.load_ultra_bundle)
        res["probes"] = await asyncio.to_thread(engine.quick_probe_samples)
        return res


@app.post("/api/model/upload_ultra")
async def upload_ultra_bundle(request: Request) -> Dict[str, Any]:
    body = await request.body()
    if len(body) < 1024:
        return {"status": "invalid_file"}
    async with gpu_lock:
        engine.ultra_ckpt_path.write_bytes(body)
        res = await asyncio.to_thread(engine.load_ultra_bundle)
        res["probes"] = await asyncio.to_thread(engine.quick_probe_samples)
        return res


@app.post("/api/tokenize")
def tokenize_prompt(req: TokenizeRequest) -> Dict[str, Any]:
    native = engine.get_active_native_backend()
    if native is not None:
        return native.encode_with_trace(req.prompt)
    return engine.tokenizer.encode_with_trace(req.prompt)


@app.post("/api/generate")
async def generate_trace(req: GenerateRequest) -> Dict[str, Any]:
    async with gpu_lock:
        _ensure_latest_moe_loaded()
        if engine.active_profile == "unloaded":
            raise HTTPException(
                status_code=400,
                detail="Модель выгружена из памяти. Выберите и загрузите модель в верхнем меню или в Библиотеке моделей.",
            )

        fault_cfg = FaultConfig(
            mode=req.fault.mode,
            intensity=req.fault.intensity,
            target_layer=req.fault.target_layer,
            disabled_expert=req.fault.disabled_expert,
        )

        hist_dicts = [{"prompt": h.prompt, "answer": h.answer} for h in req.history[-16:]]

        native = engine.get_active_native_backend()
        eff_prompt = req.prompt.strip() or ("Опиши подробно это изображение." if req.images else "Привет")
        if native is not None:
            sig = inspect.signature(native.generate_full_trace)
            extra_kw: Dict[str, Any] = {}
            if "images" in sig.parameters:
                extra_kw["images"] = req.images
            return await asyncio.to_thread(
                native.generate_full_trace,
                eff_prompt,
                req.max_new_tokens,
                req.temperature,
                req.top_k,
                fault_cfg,
                hist_dicts,
                req.top_p,
                req.min_p,
                req.repetition_penalty,
                req.system_prompt,
                req.rag_context,
                **extra_kw,
            )

        assert engine.model is not None
        return await asyncio.to_thread(
            engine.model.generate_full_trace,
            eff_prompt,
            engine.tokenizer,
            req.max_new_tokens,
            req.temperature,
            req.top_k,
            fault_cfg,
        )


@app.post("/api/generate_stream")
async def generate_trace_stream(req: GenerateRequest, request: Request) -> StreamingResponse:
    fault_cfg = FaultConfig(
        mode=req.fault.mode,
        intensity=req.fault.intensity,
        target_layer=req.fault.target_layer,
        disabled_expert=req.fault.disabled_expert,
    )

    hist_dicts = [{"prompt": h.prompt, "answer": h.answer} for h in req.history[-16:]]

    async def event_stream() -> AsyncIterator[bytes]:
        cancel_evt = threading.Event()
        async with gpu_lock:
            _ensure_latest_moe_loaded()
            if engine.active_profile == "unloaded":
                yield (
                    json.dumps(
                        {
                            "type": "error",
                            "message": "Модель выгружена из памяти. Выберите модель в верхнем меню или Библиотеке моделей.",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                ).encode("utf-8")
                return
            native = engine.get_active_native_backend()
            eff_prompt = req.prompt.strip() or ("Подробно проанализируй это изображение." if req.images else "Привет")
            if native is not None:
                loop = asyncio.get_running_loop()
                q: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()

                def worker() -> None:
                    try:
                        sig = inspect.signature(native.iter_generate_trace)
                        accepts_images = "images" in sig.parameters
                        accepts_compact = "compact_trace" in sig.parameters
                        fallback_vis_info: Optional[Dict[str, Any]] = None
                        prompt_for_model = eff_prompt
                        if req.images and not accepts_images:
                            try:
                                fallback_vis_info = analyze_image_b64(req.images[0])
                                prompt_for_model = (
                                    f"[Прикреплено изображение {fallback_vis_info['orig_width']}×{fallback_vis_info['orig_height']}, "
                                    f"доминирующие цвета: {', '.join(fallback_vis_info['dominant_colors'])}. "
                                    f"Примечание: текущая модель текстовая и не видит пиксели — вежливо предупреди пользователя "
                                    f"и предложи переключиться на мультимодальную модель Qwen4-35B-A3B (GGUF + mmproj).]\n"
                                    + eff_prompt
                                )
                            except Exception:
                                fallback_vis_info = None

                        kw: Dict[str, Any] = dict(
                            prompt=prompt_for_model,
                            max_new_tokens=req.max_new_tokens,
                            temperature=req.temperature,
                            top_k=req.top_k,
                            fault=fault_cfg,
                            cancel_event=cancel_evt,
                            history=hist_dicts,
                            top_p=req.top_p,
                            min_p=req.min_p,
                            repetition_penalty=req.repetition_penalty,
                            system_prompt=req.system_prompt,
                            rag_context=req.rag_context,
                        )
                        if accepts_images:
                            kw["images"] = req.images
                        if accepts_compact:
                            kw["compact_trace"] = req.compact_trace

                        for item in native.iter_generate_trace(**kw):
                            if fallback_vis_info is not None:
                                if item.get("type") == "init" and not item.get("vision_init"):
                                    vi = {k: v for k, v in fallback_vis_info.items() if k != "model_data_url"}
                                    vi["supports_vision"] = False
                                    vi["vision_mode"] = "metadata_only"
                                    item["vision_init"] = vi
                                elif item.get("type") == "step" and isinstance(item.get("step"), dict):
                                    st = item["step"]
                                    if not st.get("vision"):
                                        st["vision"] = compute_step_vision_focus(
                                            fallback_vis_info,
                                            str(item.get("token_display") or ""),
                                            int(st.get("step_idx") or 0),
                                            mode="metadata_only",
                                        )
                            loop.call_soon_threadsafe(q.put_nowait, item)
                    except Exception as exc:
                        loop.call_soon_threadsafe(
                            q.put_nowait, {"type": "error", "message": str(exc)}
                        )
                    finally:
                        loop.call_soon_threadsafe(q.put_nowait, None)

                fut = loop.run_in_executor(None, worker)
                try:
                    while True:
                        if await request.is_disconnected():
                            cancel_evt.set()
                        item = await q.get()
                        if item is None:
                            break
                        yield (json.dumps(item, ensure_ascii=False) + "\n").encode("utf-8")
                except asyncio.CancelledError:
                    cancel_evt.set()
                    raise
                finally:
                    cancel_evt.set()
                    await asyncio.wrap_future(fut)
            else:
                assert engine.model is not None
                full = await asyncio.to_thread(
                    engine.model.generate_full_trace,
                    req.prompt.strip(),
                    engine.tokenizer,
                    req.max_new_tokens,
                    req.temperature,
                    req.top_k,
                    fault_cfg,
                )
                yield (
                    json.dumps(
                        {
                            "type": "init",
                            "prompt": full["prompt"],
                            "tokenization": full["tokenization"],
                            "fault": full["fault"],
                            "model_params": full["model_params"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                ).encode("utf-8")
                acc_ids: list[int] = []
                for idx_s, st in enumerate(full["steps"]):
                    is_eos = idx_s >= len(full["generated_token_ids"])
                    if not is_eos:
                        acc_ids.append(full["generated_token_ids"][idx_s])
                    part = engine.tokenizer.decode(acc_ids, skip_special=True).strip()
                    yield (
                        json.dumps(
                            {
                                "type": "step",
                                "step": st,
                                "is_eos": is_eos,
                                "token_id": st["next_token_id"],
                                "token_display": st["sampling"]["chosen_display"],
                                "answer": part,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    ).encode("utf-8")
                yield (
                    json.dumps(
                        {
                            "type": "done",
                            "answer": full["answer"],
                            "generated_token_ids": full["generated_token_ids"],
                            "generated_tokens": full["generated_tokens"],
                            "healthy_comparison": full["healthy_comparison"],
                            "total_steps": len(full["steps"]),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                ).encode("utf-8")

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/model/reset")
def reset_model() -> Dict[str, Any]:
    return engine.reset_for_scratch_training(lr=3.2e-3)


@app.post("/api/model/restore")
def restore_model() -> Dict[str, Any]:
    prev_native = (
        engine.active_profile
        if engine.active_profile == "unloaded"
        or (
            engine.active_profile in ("qwen_moe", "inkling2", "universal_hf", "gguf")
            and engine.get_active_native_backend() is not None
        )
        else None
    )
    if engine.ultra_ckpt_path.exists() and engine.active_profile == "ultra":
        res = engine.load_ultra_bundle()
    else:
        res = engine.load_base_checkpoint(set_active=(prev_native is None))
    if prev_native is not None:
        engine.active_profile = prev_native
        res["profile"] = prev_native
    res["probes"] = engine.quick_probe_samples()
    res["loss_history"] = engine.loss_history[-200:]
    return res


@app.post("/api/model/switch_profile")
async def switch_profile(req: Dict[str, str]) -> Dict[str, Any]:
    prof = req.get("profile", "qwen_moe")
    async with gpu_lock:
        if prof == "qwen_moe" and engine.get_qwen_download_status()["ready"]:
            return await asyncio.to_thread(engine.load_qwen_moe)
        if prof == "base" and engine.base_ckpt_path.exists():
            return await asyncio.to_thread(engine.load_base_checkpoint)
        if prof == "ultra" and engine.ultra_ckpt_path.exists():
            return await asyncio.to_thread(engine.load_ultra_bundle)
        return {"status": "unavailable"}


@app.post("/api/train/step")
def single_train_step() -> Dict[str, Any]:
    rec = engine.train_single_step(batch_size=32, include_probes=True)
    return rec


@app.websocket("/ws/train")
async def websocket_train(ws: WebSocket) -> None:
    await ws.accept()
    running = False
    paused = False
    target_steps = 250
    delay_ms = 60
    batch_size = 36
    runner_task: Optional[asyncio.Task] = None

    async def run_loop() -> None:
        nonlocal running, paused
        steps_done = 0
        while running and steps_done < target_steps:
            if paused:
                await asyncio.sleep(0.1)
                continue
            want_probes = (steps_done == 0) or ((steps_done + 1) % 15 == 0) or (steps_done + 1 == target_steps)
            rec = await asyncio.to_thread(
                engine.train_single_step,
                batch_size=batch_size,
                include_probes=want_probes,
            )
            steps_done += 1
            await ws.send_json({
                "type": "train_step",
                "steps_done": steps_done,
                "target_steps": target_steps,
                "data": rec,
            })
            await asyncio.sleep(max(0.01, delay_ms / 1000.0))

        await asyncio.to_thread(engine.compute_refusal_vectors)
        probes = await asyncio.to_thread(engine.quick_probe_samples)
        running = False
        await ws.send_json({
            "type": "train_complete",
            "step": engine.train_step_count,
            "probes": probes,
        })

    try:
        while True:
            msg = await ws.receive_json()
            action = msg.get("action")
            if action == "start":
                if runner_task and not runner_task.done():
                    running = False
                    await runner_task
                if msg.get("from_scratch", False):
                    reset_info = await asyncio.to_thread(engine.reset_for_scratch_training, 3.2e-3)
                    await ws.send_json({"type": "reset", "data": reset_info})
                target_steps = int(msg.get("steps", 250))
                delay_ms = int(msg.get("delay_ms", 50))
                batch_size = int(msg.get("batch_size", 36))
                running = True
                paused = False
                runner_task = asyncio.create_task(run_loop())
            elif action == "pause":
                paused = True
                await ws.send_json({"type": "status", "state": "paused"})
            elif action == "resume":
                paused = False
                await ws.send_json({"type": "status", "state": "running"})
            elif action == "stop":
                running = False
                paused = False
                if runner_task and not runner_task.done():
                    await runner_task
                await ws.send_json({"type": "status", "state": "stopped"})
            elif action == "set_speed":
                delay_ms = max(5, int(msg.get("delay_ms", 50)))
    except WebSocketDisconnect:
        running = False
        if runner_task and not runner_task.done():
            runner_task.cancel()


FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")

