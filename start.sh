#!/bin/bash
# ==============================================================================
# CarePulse AI - One-Click Portal Launch Script
# Academic Project: TYBCA (AI/ML Specialization) - Subject 504
# Institution: SDJ International College
# ==============================================================================

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
BACKEND_DIR="$PROJECT_ROOT/backend"
FRONTEND_DIR="$PROJECT_ROOT/frontend"

echo ""
echo "🏥 =================================================================="
echo "   CarePulse AI: Unified Medical Portal - Starting Services..."
echo "=================================================================="
echo ""

# 1. Detect the Python interpreter with required dependencies
if [ -x "/opt/anaconda3/bin/python3" ] && /opt/anaconda3/bin/python3 -c "import fastapi, pypdf" >/dev/null 2>&1; then
  PYTHON_BIN="/opt/anaconda3/bin/python3"
elif python3 -c "import fastapi, pypdf" >/dev/null 2>&1; then
  PYTHON_BIN="python3"
elif [ -x "/Library/Frameworks/Python.framework/Versions/3.14/bin/python3" ]; then
  PYTHON_BIN="/Library/Frameworks/Python.framework/Versions/3.14/bin/python3"
else
  PYTHON_BIN="python3"
fi

echo "🐍 Using Python Interpreter: $PYTHON_BIN"

# 2. Clean up any existing processes on port 8000 or 5173
lsof -ti :8000 | xargs kill -9 2>/dev/null
lsof -ti :5173 | xargs kill -9 2>/dev/null
sleep 1

# 3. Build production frontend bundle into backend static files (if dist doesn't exist)
if [ ! -d "$FRONTEND_DIR/dist" ]; then
  echo "📦 Building React Frontend bundle..."
  (cd "$FRONTEND_DIR" && npm run build)
fi

# 4. Start Unified FastAPI Backend + Static Web Portal on localhost:8000 only
echo "🚀 Starting Unified Web Portal on http://127.0.0.1:8000..."
cd "$BACKEND_DIR"
nohup "$PYTHON_BIN" -m uvicorn main:app --host 127.0.0.1 --port 8000 > "$PROJECT_ROOT/backend.log" 2>&1 &

# 5. Start Vite dev server on localhost:5173
echo "⚡ Starting Vite Frontend Dev Server on http://localhost:5173..."
cd "$FRONTEND_DIR"
nohup npm run dev -- --host 127.0.0.1 --port 5173 > "$PROJECT_ROOT/frontend.log" 2>&1 &

# 6. Wait for Port 8000 to be live and healthy (up to 8 seconds)
READY=0
for i in {1..8}; do
  if curl -s http://localhost:8000/api/health >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 1
done

if [ $READY -eq 1 ]; then
  echo ""
  echo "✅ CarePulse AI Portal is ONLINE and ALWAYS ACTIVE!"
  echo ""
  echo "=================================================================="
  echo "🌐 ONE UNIFIED PORTAL (Everything in One Place):"
  echo "   👉 http://localhost:8000"
  echo ""
  echo "📋 ALL SERVICES INCLUDED IN THIS PORTAL:"
  echo "   • Main Web App:           http://localhost:8000"
  echo "   • Interactive Swagger:    http://localhost:8000/docs"
  echo "   • API Health Check:       http://localhost:8000/api/health"
  echo "   • Sample Lab Report PDF:  http://localhost:8000/api/download-sample"
  echo "   • Vite Dev Server:        http://localhost:5173"
  echo "=================================================================="
  echo ""
  echo "🛑 To STOP the portal anytime, run:"
  echo "   ./stop.sh"
  echo ""
  
  # Automatically open the unified portal in default browser on macOS
  if which open >/dev/null 2>&1; then
    open "http://localhost:8000"
  fi
else
  echo "⚠️ Portal process launched. Access at: http://localhost:8000"
fi
