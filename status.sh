#!/bin/bash
# ==============================================================================
# CarePulse AI - Service Status Checker
# ==============================================================================

echo ""
echo "🔍 =================================================================="
echo "   CarePulse AI: Service Health & Status Inspector"
echo "=================================================================="
echo ""

PID_8000=$(lsof -ti :8000)
PID_5173=$(lsof -ti :5173)

if [ -n "$PID_8000" ]; then
  echo "🟢 Unified Web Portal & Backend: RUNNING on port 8000 (PID: $PID_8000)"
  echo "   👉 http://localhost:8000"
  echo "   👉 http://localhost:8000/docs"
else
  echo "🔴 Unified Web Portal & Backend: STOPPED (Port 8000 is inactive)"
fi

if [ -n "$PID_5173" ]; then
  echo "🟢 Vite Frontend Dev Server:     RUNNING on port 5173 (PID: $PID_5173)"
  echo "   👉 http://localhost:5173"
else
  echo "⚪ Vite Frontend Dev Server:     INACTIVE (Port 5173)"
fi

echo ""
echo "Commands:"
echo "  • Start:  ./start.sh"
echo "  • Stop:   ./stop.sh"
echo "  • Status: ./status.sh"
echo "=================================================================="
echo ""
