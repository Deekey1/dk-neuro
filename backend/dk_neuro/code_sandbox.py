from __future__ import annotations

import os
import re
import resource
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple


_SAFE_REL_RE = re.compile(r"^[a-zA-Z0-9._/\-]+$")

_DEFAULT_TEMPLATES: Dict[str, Dict[str, str]] = {
    "python": {
        "main.py": '''import numpy as np
import matplotlib.pyplot as plt

# Пример: визуализация интерференции волн в песочнице DK NEURO
x = np.linspace(-6, 6, 300)
y = np.linspace(-6, 6, 300)
X, Y = np.meshgrid(x, y)
R1 = np.sqrt((X - 1.8) ** 2 + Y ** 2)
R2 = np.sqrt((X + 1.8) ** 2 + Y ** 2)
Z = np.sin(R1 * 2.4) / (1 + 0.35 * R1) + np.cos(R2 * 2.4) / (1 + 0.35 * R2)

plt.style.use("dark_background")
fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=130)
im = ax.imshow(Z, extent=[-6, 6, -6, 6], cmap="inferno", origin="lower")
ax.set_title("Волновая интерференция (DK NEURO Sandbox)", fontsize=11, color="#e2e8f0")
fig.colorbar(im, ax=ax, shrink=0.82)
plt.tight_layout()
plt.show()

print(f"Готово! Размер сетки: {Z.shape}, min={Z.min():.3f}, max={Z.max():.3f}")
'''
    },
    "web": {
        "index.html": '''<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <style>
    html, body { margin: 0; height: 100%; overflow: hidden; background: #070b14; color: #cbd5e1; font-family: system-ui, sans-serif; }
    #hud { position: fixed; top: 12px; left: 14px; font-size: 12px; opacity: 0.85; pointer-events: none; }
  </style>
</head>
<body>
  <div id="hud">Three.js Sandbox · вращайте сцену мышью</div>
  <script type="module">
    import * as THREE from 'three';
    import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x070b14);
    const camera = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, 0.1, 100);
    camera.position.set(0, 2.2, 5.4);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(innerWidth, innerHeight);
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    document.body.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;

    scene.add(new THREE.AmbientLight(0x94a3b8, 0.8));
    const light = new THREE.DirectionalLight(0x38bdf8, 2.2);
    light.position.set(4, 6, 5);
    scene.add(light);

    const knot = new THREE.Mesh(
      new THREE.TorusKnotGeometry(1.15, 0.34, 160, 28),
      new THREE.MeshStandardMaterial({ color: 0x38bdf8, metalness: 0.55, roughness: 0.22, wireframe: false })
    );
    scene.add(knot);

    addEventListener('resize', () => {
      camera.aspect = innerWidth / innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(innerWidth, innerHeight);
    });

    console.log('Three.js сцена запущена:', THREE.REVISION);
    function loop(t) {
      requestAnimationFrame(loop);
      knot.rotation.y = t * 0.0006;
      knot.rotation.x = t * 0.00035;
      controls.update();
      renderer.render(scene, camera);
    }
    loop(0);
  </script>
</body>
</html>
'''
    },
    "node": {
        "index.js": '''// Node.js песочница DK NEURO
function fibonacci(n) {
  let a = 0n, b = 1n;
  for (let i = 0; i < n; i++) [a, b] = [b, a + b];
  return a;
}

for (const n of [10, 25, 50, 75]) {
  console.log(`F(${n}) = ${fibonacci(n)}`);
}
'''
    },
    "rust": {
        "main.rs": '''// Rust песочница DK NEURO: нативная компиляция rustc -O + превью SVG/HTML/PPM + автотесты #[test]
use std::f64::consts::PI;
use std::fs;

fn fibonacci_spiral_points(n: usize) -> Vec<(f64, f64, f64)> {
    let golden = PI * (3.0 - 5.0_f64.sqrt());
    (0..n)
        .map(|i| {
            let r = 14.0 * (i as f64).sqrt();
            let theta = i as f64 * golden;
            (260.0 + r * theta.cos(), 200.0 + r * theta.sin(), 2.2 + (i as f64 / n as f64) * 4.5)
        })
        .collect()
}

fn main() {
    let pts = fibonacci_spiral_points(180);
    let mut svg = String::from(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 400" style="background:#070b14">"##,
    );
    svg.push_str(r##"<text x="18" y="28" fill="#7dd3fc" font-family="monospace" font-size="13">Rust Native SVG Preview · Phyllotaxis (180 точек)</text>"##);
    for (idx, (x, y, rad)) in pts.iter().enumerate() {
        let hue = (195.0 + (idx as f64 / pts.len() as f64) * 140.0) % 360.0;
        svg.push_str(&format!(
            r#"<circle cx="{x:.1}" cy="{y:.1}" r="{rad:.2}" fill="hsl({hue:.0},85%,62%)" fill-opacity="0.86"/>"#
        ));
    }
    svg.push_str("</svg>");
    fs::write("preview.svg", svg).expect("failed to write preview.svg");
    println!("Rust сгенерировал preview.svg ({} узлов) на нативном M4 ARM64!", pts.len());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_spiral_count() {
        let pts = fibonacci_spiral_points(50);
        assert_eq!(pts.len(), 50);
        assert!(pts[0].2 > 0.0);
    }
}
'''
    },
}

# Wrapper script for Python runs so `plt.show()` saves crisp PNG artifacts without shadowing sitecustomize.py
_PY_RUNNER_CODE = '''import os, runpy, sys
os.environ.setdefault("MPLBACKEND", "Agg")
try:
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    _counter = [0]
    def _dk_sandbox_show(*args, **kwargs):
        for fnum in plt.get_fignums():
            _counter[0] += 1
            fig = plt.figure(fnum)
            try:
                fig.savefig(f"plot_{_counter[0]}.png", dpi=130, bbox_inches="tight")
            except Exception:
                pass
        plt.close("all")
    plt.show = _dk_sandbox_show
except Exception:
    pass

target = sys.argv[1]
sys.argv = [target]
sys.path.insert(0, os.path.dirname(os.path.abspath(target)))
runpy.run_path(target, run_name="__main__")
'''


def _find_bin(names: List[str], extra_paths: List[str]) -> Optional[str]:
    for p in extra_paths:
        if p and Path(p).exists() and os.access(p, os.X_OK):
            return p
    for n in names:
        hit = shutil.which(n)
        if hit:
            return hit
    return None


def _sb_escape(path: Path) -> str:
    return str(path.resolve()).replace("\\", "\\\\").replace('"', '\\"')


class CodeSandboxManager:
    """
    Isolated local Coding Sandbox for DK NEURO supporting:
    - Python 3 (with numpy, pillow, matplotlib auto-plot capture)
    - Node.js
    - Rust (rustc -O compile + execute)
    - HTML/CSS/JS/Three.js (browser sandboxed iframe + local Three.js vendor serving)

    Enforces macOS kernel Seatbelt isolation (`/usr/bin/sandbox-exec`), network denial,
    strict write confinement to session_dir, secret-free env, and wall-clock timeouts.
    """

    def __init__(self, workspaces_root: Path, repo_root: Path) -> None:
        self.workspaces_root = workspaces_root.resolve()
        self.workspaces_root.mkdir(parents=True, exist_ok=True)
        self.repo_root = repo_root.resolve()
        self.venv_dir = (self.repo_root / ".venv").resolve()
        self.three_dir = (self.repo_root / "frontend" / "node_modules" / "three").resolve()

        self._lock = threading.Lock()
        self._active_procs: Dict[str, subprocess.Popen[str]] = {}
        self._cancel_events: Dict[str, threading.Event] = {}

        # Clean stale sessions older than 24h on startup
        self._cleanup_stale(max_age_sec=86400)

    def get_capabilities(self) -> Dict[str, bool]:
        py = self._python_bin() is not None
        nd = self._node_bin() is not None
        rs = self._rustc_bin() is not None
        sb = Path("/usr/bin/sandbox-exec").exists()
        th = (self.three_dir / "build" / "three.module.js").exists()
        return {
            "python": py,
            "node": nd,
            "rust": rs,
            "seatbelt": sb,
            "threejs_local": th,
        }

    def _python_bin(self) -> Optional[str]:
        return _find_bin(
            ["python3"],
            [str(self.venv_dir / "bin" / "python"), "/opt/homebrew/bin/python3", "/usr/bin/python3"],
        )

    def _node_bin(self) -> Optional[str]:
        return _find_bin(["node"], ["/opt/homebrew/bin/node", "/usr/local/bin/node"])

    def _rustc_bin(self) -> Optional[str]:
        home = Path.home()
        return _find_bin(
            ["rustc"],
            [
                "/opt/homebrew/bin/rustc",
                "/usr/local/bin/rustc",
                str(home / ".cargo" / "bin" / "rustc"),
            ],
        )

    def _cleanup_stale(self, max_age_sec: int = 86400) -> None:
        now = time.time()
        try:
            for child in self.workspaces_root.iterdir():
                if not child.is_dir():
                    continue
                try:
                    if now - child.stat().st_mtime > max_age_sec:
                        shutil.rmtree(child, ignore_errors=True)
                except OSError:
                    pass
        except Exception:
            pass

    def _session_dir(self, session_id: str) -> Path:
        if not re.match(r"^[a-fA-F0-9]{8,32}$", session_id):
            raise ValueError("Invalid sandbox session ID")
        d = (self.workspaces_root / session_id).resolve()
        if self.workspaces_root not in d.parents:
            raise ValueError("Invalid sandbox session path")
        return d

    def _safe_file_path(self, sdir: Path, rel_path: str) -> Path:
        clean = rel_path.strip().lstrip("/").replace("\\", "/")
        if not clean or ".." in clean.split("/") or not _SAFE_REL_RE.match(clean):
            raise ValueError(f"Недопустимое имя файла: {rel_path}")
        if clean.startswith(".dk_"):
            raise ValueError("Служебные файлы недоступны")
        target = (sdir / clean).resolve()
        if sdir not in target.parents:
            raise ValueError("Путь выходит за пределы песочницы")
        return target

    def create_session(self, template: str = "python") -> Dict[str, Any]:
        sid = uuid.uuid4().hex[:12]
        sdir = self._session_dir(sid)
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / ".dk_tmp").mkdir(exist_ok=True)

        tpl = _DEFAULT_TEMPLATES.get(template, _DEFAULT_TEMPLATES["python"])
        for fname, content in tpl.items():
            fp = self._safe_file_path(sdir, fname)
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")

        return {
            "session_id": sid,
            "files": self.list_files(sid),
            "capabilities": self.get_capabilities(),
        }

    def list_files(self, session_id: str) -> List[Dict[str, Any]]:
        sdir = self._session_dir(session_id)
        if not sdir.exists():
            raise FileNotFoundError("Сессия песочницы не найдена")
        out: List[Dict[str, Any]] = []
        for f in sorted(sdir.rglob("*")):
            if not f.is_file():
                continue
            rel = str(f.relative_to(sdir)).replace("\\", "/")
            if any(part.startswith(".dk_") for part in rel.split("/")):
                continue
            if rel.endswith(".out") or rel == "target_bin":
                continue
            sz = f.stat().st_size
            is_bin = f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".gif", ".pdf", ".wasm", ".bin")
            entry: Dict[str, Any] = {"path": rel, "size": sz, "is_binary": is_bin}
            if not is_bin and sz <= 256 * 1024:
                try:
                    entry["content"] = f.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    entry["is_binary"] = True
            out.append(entry)
        return out

    def write_file(self, session_id: str, rel_path: str, content: str) -> Dict[str, Any]:
        sdir = self._session_dir(session_id)
        if not sdir.exists():
            sdir.mkdir(parents=True, exist_ok=True)
        target = self._safe_file_path(sdir, rel_path)
        if len(content.encode("utf-8")) > 2 * 1024 * 1024:
            raise ValueError("Файл превышает лимит 2 МБ")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"status": "saved", "path": str(target.relative_to(sdir)), "size": target.stat().st_size}

    def delete_file(self, session_id: str, rel_path: str) -> Dict[str, Any]:
        sdir = self._session_dir(session_id)
        target = self._safe_file_path(sdir, rel_path)
        if target.exists() and target.is_file():
            target.unlink()
            return {"status": "deleted", "path": rel_path}
        return {"status": "not_found", "path": rel_path}

    def resolve_artifact_path(self, session_id: str, rel_path: str) -> Path:
        sdir = self._session_dir(session_id)
        target = self._safe_file_path(sdir, rel_path)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(rel_path)
        return target

    def stop_run(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            evt = self._cancel_events.get(session_id)
            if evt:
                evt.set()
            proc = self._active_procs.get(session_id)
        if proc is not None and proc.poll() is None:
            self._kill_proc_group(proc)
            return {"status": "stopped"}
        return {"status": "idle"}

    @staticmethod
    def _kill_proc_group(proc: subprocess.Popen[str]) -> None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _build_seatbelt_profile(self, sdir: Path, tmp_dir: Path) -> str:
        home = Path.home().resolve()
        lines = [
            "(version 1)",
            "(allow default)",
            "(deny network*)",
            "(deny file-write*)",
            "(allow file-write*",
            f'  (subpath "{_sb_escape(sdir)}")',
            f'  (subpath "{_sb_escape(tmp_dir)}")',
            '  (literal "/dev/null")',
            '  (literal "/dev/dtracehelper"))',
            "(deny file-read*",
            f'  (subpath "{_sb_escape(home / ".ssh")}")',
            f'  (subpath "{_sb_escape(home / ".aws")}")',
            f'  (subpath "{_sb_escape(home / ".gnupg")}")',
            f'  (subpath "{_sb_escape(home / ".kube")}")',
            f'  (subpath "{_sb_escape(home / ".config")}")',
            f'  (subpath "{_sb_escape(home / "Desktop")}")',
            f'  (subpath "{_sb_escape(home / "Documents")}")',
            f'  (subpath "{_sb_escape(home / "Downloads")}")',
            f'  (subpath "{_sb_escape(home / "Library")}")',
            f'  (subpath "{_sb_escape(self.repo_root / "backend" / "checkpoints")}")',
            f'  (subpath "{_sb_escape(self.repo_root / ".git")}"))',
            "(allow file-read*",
            f'  (subpath "{_sb_escape(sdir)}")',
            f'  (subpath "{_sb_escape(tmp_dir)}")',
            f'  (subpath "{_sb_escape(self.venv_dir)}"))',
        ]
        return "\n".join(lines) + "\n"

    def _scan_artifacts(self, session_id: str, sdir: Path, before_mtimes: Dict[str, float]) -> List[Dict[str, Any]]:
        # Auto-convert raw PPM/PGM/BMP buffers (e.g. from pure-std Rust raytracers) into crisp PNGs!
        for raw_img in sorted(sdir.rglob("*")):
            if not raw_img.is_file():
                continue
            rel_raw = str(raw_img.relative_to(sdir)).replace("\\", "/")
            if any(part.startswith(".dk_") for part in rel_raw.split("/")):
                continue
            if raw_img.suffix.lower() in (".ppm", ".pgm", ".bmp"):
                is_fresh = (rel_raw not in before_mtimes) or (raw_img.stat().st_mtime > before_mtimes[rel_raw] + 1e-3)
                if is_fresh:
                    try:
                        from PIL import Image
                        png_out = raw_img.with_suffix(".png")
                        with Image.open(raw_img) as im:
                            im.convert("RGB").save(png_out, format="PNG")
                    except Exception:
                        pass

        artifacts: List[Dict[str, Any]] = []
        for f in sorted(sdir.rglob("*")):
            if not f.is_file():
                continue
            rel = str(f.relative_to(sdir)).replace("\\", "/")
            if any(part.startswith(".dk_") for part in rel.split("/")):
                continue
            if rel == "target_bin" or rel.endswith(".d"):
                continue
            ext = f.suffix.lower()
            is_new_or_mod = (rel not in before_mtimes) or (f.stat().st_mtime > before_mtimes[rel] + 1e-3)
            if ext in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
                kind = "image"
            elif ext == ".svg":
                kind = "svg"
            elif ext in (".html", ".htm"):
                kind = "html"
            elif is_new_or_mod and ext in (".csv", ".json", ".txt", ".md"):
                kind = "text"
            else:
                continue
            if not is_new_or_mod and kind not in ("image", "svg", "html"):
                continue
            artifacts.append({
                "path": rel,
                "size": f.stat().st_size,
                "kind": kind,
                "url": f"/api/sandbox/{session_id}/artifact/{rel}?t={int(f.stat().st_mtime * 1000)}",
            })
        # Prioritize visual preview artifacts (preview.html / preview.svg / images) first
        order_map = {"html": 0, "svg": 1, "image": 2, "text": 3, "other": 4}
        artifacts.sort(key=lambda a: (0 if a["path"].startswith("preview.") else 1, order_map.get(a["kind"], 5), a["path"]))
        return artifacts

    def run_stream(
        self,
        session_id: str,
        runtime: str,
        entry: str,
        timeout_sec: int = 15,
    ) -> Iterator[Dict[str, Any]]:
        sdir = self._session_dir(session_id)
        if not sdir.exists():
            yield {"type": "error", "message": "Сессия песочницы не найдена"}
            return
        try:
            entry_path = self._safe_file_path(sdir, entry)
        except ValueError as exc:
            yield {"type": "error", "message": str(exc)}
            return
        if not entry_path.exists():
            yield {"type": "error", "message": f"Файл {entry} не найден в песочнице"}
            return

        timeout_sec = max(2, min(60, int(timeout_sec)))
        tmp_dir = sdir / ".dk_tmp"
        tmp_dir.mkdir(exist_ok=True)

        # Clean old auto-generated plot_*.png / preview.* artifacts before a fresh run
        if runtime == "python":
            for old_p in sdir.glob("plot_*.png"):
                try:
                    old_p.unlink()
                except OSError:
                    pass
        if runtime in ("python", "node", "rust"):
            for preview_name in ("preview.svg", "preview.html", "preview.htm", "preview.ppm", "preview.pgm", "preview.bmp", "preview.png"):
                if preview_name != entry:
                    p_old = sdir / preview_name
                    if p_old.exists() and p_old.is_file():
                        try:
                            p_old.unlink()
                        except OSError:
                            pass

        before_mtimes: Dict[str, float] = {}
        for f in sdir.rglob("*"):
            if f.is_file():
                rel = str(f.relative_to(sdir)).replace("\\", "/")
                before_mtimes[rel] = f.stat().st_mtime

        # Minimal secret-free environment
        clean_env: Dict[str, str] = {
            "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
            "HOME": str(sdir),
            "TMPDIR": str(tmp_dir),
            "DARWIN_USER_TEMP_DIR": str(tmp_dir),
            "DARWIN_USER_CACHE_DIR": str(tmp_dir),
            "LANG": "en_US.UTF-8",
            "LC_ALL": "en_US.UTF-8",
            "PYTHONUNBUFFERED": "1",
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": str(tmp_dir),
        }

        helper_dir = sdir / ".dk_pyhelper"
        if runtime == "python":
            py_bin = self._python_bin()
            if not py_bin:
                yield {"type": "error", "message": "Python 3 не найден"}
                return
            helper_dir.mkdir(exist_ok=True)
            runner_file = helper_dir / "dk_run.py"
            runner_file.write_text(_PY_RUNNER_CODE, encoding="utf-8")
            exec_steps: List[Tuple[str, List[str]]] = [("run", [py_bin, "-u", str(runner_file), str(entry_path)])]
        elif runtime == "node":
            nd_bin = self._node_bin()
            if not nd_bin:
                yield {"type": "error", "message": "Node.js не найден"}
                return
            exec_steps = [("run", [nd_bin, str(entry_path)])]
        elif runtime == "rust":
            rs_bin = self._rustc_bin()
            if not rs_bin:
                yield {
                    "type": "error",
                    "message": "Компилятор Rust (`rustc`) ещё устанавливается или не найден. Попробуйте через минуту.",
                }
                return
            out_bin = tmp_dir / "dk_rust_bin"
            test_bin = tmp_dir / "dk_rust_test"
            for old_b in (out_bin, test_bin):
                if old_b.exists():
                    try:
                        old_b.unlink()
                    except OSError:
                        pass
            rs_cmd = [rs_bin, "-O", str(entry_path), "-o", str(out_bin)]
            clt_clang = Path("/Library/Developer/CommandLineTools/usr/bin/clang")
            clt_sdk = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk")
            if clt_clang.exists():
                rs_cmd.extend(["-C", f"linker={clt_clang}"])
            if clt_sdk.exists():
                clean_env["SDKROOT"] = str(clt_sdk)
            exec_steps = [
                ("compile", rs_cmd),
                ("run", [str(out_bin)]),
            ]
            # Automatically compile and run Rust unit tests if #[test] is present in the source!
            try:
                src_txt = entry_path.read_text(encoding="utf-8", errors="replace")
                if "#[test]" in src_txt:
                    rs_test_cmd = [rs_bin, "--test", str(entry_path), "-o", str(test_bin)]
                    if clt_clang.exists():
                        rs_test_cmd.extend(["-C", f"linker={clt_clang}"])
                    exec_steps.append(("compile_test", rs_test_cmd))
                    exec_steps.append(("run_test", [str(test_bin), "--nocapture"]))
            except Exception:
                pass
        else:
            yield {"type": "error", "message": f"Рантайм {runtime} исполняется на клиенте (iframe)"}
            return

        sb_exec = "/usr/bin/sandbox-exec"
        use_sb = Path(sb_exec).exists()
        sb_profile_path = tmp_dir / "sandbox.sb"
        if use_sb:
            sb_profile_path.write_text(self._build_seatbelt_profile(sdir, tmp_dir), encoding="utf-8")

        cancel_evt = threading.Event()
        with self._lock:
            self._cancel_events[session_id] = cancel_evt

        t0 = time.time()
        yield {"type": "start", "runtime": runtime, "entry": entry}

        total_bytes = 0
        max_bytes = 256 * 1024
        timed_out = False
        exit_code = 0

        def _preexec_limits() -> None:
            try:
                resource.setrlimit(resource.RLIMIT_CPU, (timeout_sec + 5, timeout_sec + 10))
            except Exception:
                pass

        for phase_name, raw_cmd in exec_steps:
            if cancel_evt.is_set():
                exit_code = -15
                break
            if phase_name == "compile":
                yield {"type": "stdout", "text": f"$ rustc -O {entry}\n"}
            elif phase_name == "compile_test":
                yield {"type": "stdout", "text": f"\n$ rustc --test {entry} (авто-тесты)\n"}

            cmd = [sb_exec, "-f", str(sb_profile_path), *raw_cmd] if use_sb else raw_cmd
            proc = subprocess.Popen(
                cmd,
                cwd=str(sdir),
                env=clean_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                start_new_session=True,
                preexec_fn=_preexec_limits if phase_name in ("run", "run_test") else None,
            )
            with self._lock:
                self._active_procs[session_id] = proc

            ev_queue: List[Dict[str, str]] = []
            q_cond = threading.Condition()
            done_readers = [0]

            def _pump(stream: Any, kind: str) -> None:
                try:
                    for line in stream:
                        with q_cond:
                            ev_queue.append({"type": kind, "text": line})
                            q_cond.notify()
                except Exception:
                    pass
                finally:
                    with q_cond:
                        done_readers[0] += 1
                        q_cond.notify()

            t_out = threading.Thread(target=_pump, args=(proc.stdout, "stdout"), daemon=True)
            t_err = threading.Thread(target=_pump, args=(proc.stderr, "stderr"), daemon=True)
            t_out.start()
            t_err.start()

            step_deadline = time.time() + (timeout_sec + (20 if phase_name in ("compile", "compile_test") else 0))

            try:
                while True:
                    with q_cond:
                        if not ev_queue and done_readers[0] < 2:
                            q_cond.wait(timeout=0.15)
                        batch = ev_queue[:]
                        ev_queue.clear()
                        readers_finished = done_readers[0] >= 2

                    for item in batch:
                        chunk_b = len(item["text"].encode("utf-8", errors="ignore"))
                        if total_bytes < max_bytes:
                            total_bytes += chunk_b
                            yield item
                        elif total_bytes == max_bytes:
                            total_bytes += 1
                            yield {"type": "stderr", "text": "\n[Вывод обрезан по лимиту 256 КБ]\n"}

                    if cancel_evt.is_set():
                        self._kill_proc_group(proc)
                        yield {"type": "stderr", "text": "\n[Выполнение остановлено пользователем]\n"}
                        exit_code = -15
                        break

                    if time.time() > step_deadline and proc.poll() is None:
                        timed_out = True
                        self._kill_proc_group(proc)
                        yield {
                            "type": "stderr",
                            "text": f"\n[Превышен таймаут песочницы ({timeout_sec} с) — процесс завершён]\n",
                        }
                        exit_code = 124
                        break

                    if readers_finished and proc.poll() is not None:
                        break
            finally:
                try:
                    rc = proc.wait(timeout=1.5)
                    if not timed_out and not cancel_evt.is_set():
                        exit_code = int(rc)
                except Exception:
                    self._kill_proc_group(proc)
                with self._lock:
                    if self._active_procs.get(session_id) is proc:
                        self._active_procs.pop(session_id, None)

            if exit_code != 0 or timed_out or cancel_evt.is_set():
                break

        duration_ms = int(round((time.time() - t0) * 1000))
        artifacts = self._scan_artifacts(session_id, sdir, before_mtimes)
        yield {
            "type": "done",
            "exit_code": exit_code,
            "duration_ms": duration_ms,
            "timed_out": timed_out,
            "artifacts": artifacts,
        }
