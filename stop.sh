#!/bin/bash
# ==============================================================================
# CarePulse AI - One-Click Portal Stop Script
# Academic Project: TYBCA (AI/ML Specialization) - Subject 504
# Institution: SDJ International College
# ==============================================================================

echo ""
echo "🛑 =================================================================="
echo "   CarePulse AI: Stopping All Web Portal and Backend Services..."
echo "=================================================================="
echo ""

# Find and terminate processes on port 8000 and 5173
PID_8000=$(lsof -ti :8000)
PID_5173=$(lsof -ti :5173)

KILLED=0

if [ -n "$PID_8000" ]; then
  echo "🔌 Stopping Unified Portal & Backend (Port 8000, PID: $PID_8000)..."
  kill -9 $PID_8000 2>/dev/null
  KILLED=1
fi

if [ -n "$PID_5173" ]; then
  echo "🔌 Stopping Vite Frontend Dev Server (Port 5173, PID: $PID_5173)..."
  kill -9 $PID_5173 2>/dev/null
  KILLED=1
fi

sleep 1

echo ""
if [ $KILLED -eq 1 ]; then
  echo "✅ All CarePulse AI services have been cleanly STOPPED."
else
  echo "ℹ️ No CarePulse AI services were running."
fi
echo ""
echo "🚀 To START the portal again anytime, run:"
echo "   ./start.sh"
echo "=================================================================="
echo ""
