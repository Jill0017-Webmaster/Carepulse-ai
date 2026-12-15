#!/usr/bin/env python3
"""
CarePulse AI - One-Click Portal Controller CLI
Usage:
    python3 portal.py start   -> Starts unified portal & opens browser
    python3 portal.py stop    -> Stops all services cleanly
    python3 portal.py status  -> Displays service status
"""

import sys
import os
import subprocess
import time
import webbrowser

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.join(ROOT_DIR, "backend")
FRONTEND_DIR = os.path.join(ROOT_DIR, "frontend")


def get_pids_on_port(port: int):
    try:
        out = subprocess.check_output(["lsof", "-ti", f":{port}"]).decode().strip()
        return [p for p in out.splitlines() if p.strip()]
    except Exception:
        return []


def stop_services():
    print("\n🛑 Stopping CarePulse AI services...")
    killed = 0
    for port in [8000, 5173]:
        pids = get_pids_on_port(port)
        for pid in pids:
            try:
                subprocess.run(["kill", "-9", pid], check=True)
                print(f"   🔌 Terminated process {pid} on port {port}")
                killed += 1
            except Exception as e:
                pass
    if killed > 0:
        print("✅ All services stopped successfully.")
    else:
        print("ℹ️ No services were running.")


def check_status():
    p8000 = get_pids_on_port(8000)
    p5173 = get_pids_on_port(5173)

    print("\n" + "="*60)
    print("🏥 CarePulse AI: Service Health & Status")
    print("="*60)
    if p8000:
        print(f"🟢 Unified Portal & Backend: RUNNING on port 8000 (PID: {', '.join(p8000)})")
        print("   👉 Main Portal:  http://localhost:8000")
        print("   👉 Swagger Docs: http://localhost:8000/docs")
    else:
        print("🔴 Unified Portal & Backend: STOPPED")

    if p5173:
        print(f"🟢 Vite Dev Server:         RUNNING on port 5173 (PID: {', '.join(p5173)})")
        print("   👉 Vite App:     http://localhost:5173")
    else:
        print("⚪ Vite Dev Server:         INACTIVE")
    print("="*60 + "\n")


def start_services():
    print("\n" + "="*65)
    print("🏥 Starting CarePulse AI: Unified Medical Web Portal...")
    print("="*65)

    # 1. Clean existing
    stop_services()
    time.sleep(1)

    # 2. Check if build exists
    dist_dir = os.path.join(FRONTEND_DIR, "dist")
    if not os.path.exists(dist_dir):
        print("📦 Building frontend production bundle...")
        subprocess.run(["npm", "run", "build"], cwd=FRONTEND_DIR)

    # 3. Start Unified FastAPI Backend on port 8000
    print("🚀 Launching Unified Web Portal & Backend on http://localhost:8000...")
    backend_log = open(os.path.join(ROOT_DIR, "backend.log"), "w")
    subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"],
        cwd=BACKEND_DIR,
        stdout=backend_log,
        stderr=backend_log,
    )

    # 4. Start Vite dev server on port 5173
    print("⚡ Launching Vite Frontend Dev Server on http://localhost:5173...")
    frontend_log = open(os.path.join(ROOT_DIR, "frontend.log"), "w")
    subprocess.Popen(
        ["npm", "run", "dev", "--", "--host", "0.0.0.0", "--port", "5173"],
        cwd=FRONTEND_DIR,
        stdout=frontend_log,
        stderr=frontend_log,
    )

    time.sleep(2)

    print("\n" + "="*65)
    print("✅ CarePulse AI Portal is ONLINE and ALWAYS ACTIVE!")
    print("="*65)
    print("🌐 ALL-IN-ONE UNIFIED PORTAL:")
    print("   👉 http://localhost:8000")
    print("\n📋 INCLUDED SERVICES IN THIS PORTAL:")
    print("   • Complete Web Application:  http://localhost:8000")
    print("   • Interactive Swagger Docs:  http://localhost:8000/docs")
    print("   • API Health Status:         http://localhost:8000/api/health")
    print("   • Sample Report Download:    http://localhost:8000/api/download-sample")
    print("   • Vite Development Server:   http://localhost:5173")
    print("="*65)
    print("\n🛑 Commands:")
    print("   • To stop:    python3 portal.py stop   (or ./stop.sh)")
    print("   • To restart: python3 portal.py start  (or ./start.sh)")
    print("   • To check:   python3 portal.py status (or ./status.sh)\n")

    # Automatically open in browser
    try:
        webbrowser.open("http://localhost:8000")
    except Exception:
        pass


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "start"
    if action == "start":
        start_services()
    elif action == "stop":
        stop_services()
    elif action == "status":
        check_status()
    else:
        print(f"Unknown command: '{action}'. Usage: python3 portal.py [start|stop|status]")
