#!/usr/bin/env bash
set -e

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "========================================================"
echo "  DK NEURO — Учебная 3D-лаборатория LLM (Three.js + MoE)"
echo "========================================================"

if [ ! -f "$ROOT_DIR/backend/checkpoints/base_dk_neuro.pt" ]; then
  echo "[1/3] Обучение базового чекпоинта DK NEURO..."
  "$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/backend/train_init.py"
fi

cleanup() {
  echo ""
  echo "Остановка сервисов DK NEURO..."
  kill "$BACKEND_PID" "$FRONTEND_PID" 2>/dev/null || true
  lsof -ti tcp:8000 | xargs kill -9 2>/dev/null || true
  lsof -ti tcp:5173 | xargs kill -9 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# Освобождаем порты 8000 и 5173 от возможных старых фоновых процессов
OLD_8000="$(lsof -ti tcp:8000 2>/dev/null || true)"
if [ -n "$OLD_8000" ]; then
  echo "[•] Остановка старого процесса на порту 8000 (PID: $OLD_8000)..."
  echo "$OLD_8000" | xargs kill -9 2>/dev/null || true
  sleep 0.5
fi

OLD_5173="$(lsof -ti tcp:5173 2>/dev/null || true)"
if [ -n "$OLD_5173" ]; then
  echo "[•] Остановка старого процесса на порту 5173 (PID: $OLD_5173)..."
  echo "$OLD_5173" | xargs kill -9 2>/dev/null || true
  sleep 0.5
fi

echo "[2/3] Запуск Three.js интерфейса на http://localhost:5173 ..."
npm --prefix "$ROOT_DIR/frontend" run dev -- --host 127.0.0.1 --port 5173 &
FRONTEND_PID=$!

echo "[3/3] Запуск PyTorch/FastAPI и загрузка весов Qwen3-30B-A3B (128 экспертов) в память GPU..."
"$ROOT_DIR/.venv/bin/uvicorn" server:app --app-dir "$ROOT_DIR/backend" --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!

for _ in $(seq 1 90); do
  if curl -sf http://127.0.0.1:8000/api/info >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

echo ""
echo "✓ Ядро Qwen3-30B-A3B активно! Откройте в браузере: http://localhost:5173"
echo "Нажмите Ctrl+C для остановки."
wait
