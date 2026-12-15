"""
CarePulse AI - Automated Full Suite Test
Tests all backend API endpoints, RAG pipeline, Groq AI, and frontend static bundle.
"""

import os
import sys
import json
import time

# Ensure backend directory is in python path
backend_dir = "/Users/jaytailor/Desktop/carepulse_ai/backend"
sys.path.insert(0, backend_dir)

from fastapi.testclient import TestClient
from main import app
from rag_agent import rag_pipeline

client = TestClient(app)

def test_suite():
    passed = 0
    total = 0
    print("=" * 65)
    print("🏥 CarePulse AI - Running Full Diagnostic & Function Test Suite")
    print("=" * 65)

    # Test 1: Health Check
    total += 1
    print(f"\n[Test {total}] Testing /api/health...")
    r = client.get("/api/health")
    assert r.status_code == 200, f"Expected 200, got {r.status_code}: {r.text}"
    data = r.json()
    assert data["status"] == "online"
    assert "groq" in data
    assert "ollama" in data
    print(f"  ✅ Health check passed! Status: {data['status']}, Groq model: {data['groq'].get('model')}")
    passed += 1

    # Test 2: Groq Status
    total += 1
    print(f"\n[Test {total}] Testing /api/groq-status...")
    r = client.get("/api/groq-status")
    assert r.status_code == 200
    data = r.json()
    assert data.get("valid") is True, f"Groq key should be valid, got: {data}"
    print(f"  ✅ Groq status verified! Active model: {data.get('model')}, Masked key: {data.get('masked_key')}")
    passed += 1

    # Test 3: Download Sample PDF endpoints
    total += 1
    print(f"\n[Test {total}] Testing /api/sample-pdf and /api/download-sample...")
    r1 = client.get("/api/sample-pdf")
    assert r1.status_code == 200
    assert len(r1.content) > 1000
    assert r1.headers["content-type"] == "application/pdf"
    
    r2 = client.get("/api/download-sample")
    assert r2.status_code == 200
    assert len(r2.content) == len(r1.content)
    print(f"  ✅ Both PDF download endpoints passed ({len(r1.content)} bytes received)")
    passed += 1

    # Test 4: Ingest Text Report
    total += 1
    print(f"\n[Test {total}] Testing /api/ingest-text...")
    payload = {
        "text": "PATIENT LAB REPORT\nPatient Name: Ankit Mehta\nAge: 45 | Gender: Male\nFasting Blood Sugar: 160 mg/dL (Normal: 70-99)\nHbA1c: 7.8% (Normal: < 5.7)\nTotal Cholesterol: 245 mg/dL (Normal: < 200)\nCreatinine: 1.0 mg/dL (Normal: 0.7-1.3)",
        "filename": "Pasted_Medical_Report.txt"
    }
    r = client.post("/api/ingest-text", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert data["success"] is True
    assert len(data["abnormal_biomarkers"]) >= 2
    print(f"  ✅ Text ingestion passed! Total chunks: {data['total_chunks']}, Abnormal biomarkers: {len(data['abnormal_biomarkers'])}")
    passed += 1

    # Test 5: Load Pre-configured Sample Report
    total += 1
    print(f"\n[Test {total}] Testing /api/load-sample...")
    r = client.post("/api/load-sample")
    assert r.status_code == 200
    data = r.json()
    assert data["success"] is True
    assert data["filename"] == "Sample_Rajesh_Sharma_Lab_Report.pdf"
    assert len(data["abnormal_biomarkers"]) >= 2
    print(f"  ✅ Load sample report passed! Biomarkers flagged: {len(data['abnormal_biomarkers'])}")
    passed += 1

    # Test 6: Upload PDF File
    total += 1
    print(f"\n[Test {total}] Testing /api/upload (PDF ingestion)...")
    pdf_path = os.path.join(backend_dir, "sample_patient_lab_report.pdf")
    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()
    files = {"file": ("test_patient_report.pdf", pdf_bytes, "application/pdf")}
    r = client.post("/api/upload", files=files)
    assert r.status_code == 200
    data = r.json()
    assert data["success"] is True
    assert data["total_chunks"] >= 1
    print(f"  ✅ PDF Upload passed! Extracted {data['total_chunks']} chunks, {len(data['abnormal_biomarkers'])} abnormal values.")
    passed += 1

    # Test 7: Chat Query with Symptoms (Fever, chills, medicines)
    total += 1
    print(f"\n[Test {total}] Testing /api/chat (Symptom consultation & prescriptions)...")
    chat_payload = {
        "question": "I have a high fever with chills and severe body pain. What medicines should I take and what should I do?"
    }
    r = client.post("/api/chat", json=chat_payload)
    assert r.status_code == 200
    data = r.json()
    assert "answer" in data and len(data["answer"]) > 100
    assert "Medical Disclaimer" in data["answer"]
    assert "model_used" in data
    print(f"  ✅ Symptom consultation passed! Engine used: {data['model_used']}")
    print(f"     Answer excerpt: {data['answer'][:150]}...")
    passed += 1

    # Test 8: Chat Query about specific Biomarkers
    total += 1
    print(f"\n[Test {total}] Testing /api/chat (Lab biomarker query)...")
    chat_payload_bio = {
        "question": "What are my fasting blood sugar and HbA1c results in the uploaded report?"
    }
    r = client.post("/api/chat", json=chat_payload_bio)
    assert r.status_code == 200
    data = r.json()
    assert len(data["answer"]) > 50
    print(f"  ✅ Lab biomarker query passed! Engine: {data['model_used']}")
    passed += 1

    # Test 9: Full Report Analysis
    total += 1
    print(f"\n[Test {total}] Testing /api/analyze-report...")
    r = client.post("/api/analyze-report", json={"question": "Analyze my report"})
    assert r.status_code == 200
    data = r.json()
    assert data.get("success") is True
    assert len(data.get("analysis", "")) > 100
    print(f"  ✅ Full report analysis passed! Model: {data.get('model_used')}")
    passed += 1

    # Test 10: Unified Portal Static Files Mount
    total += 1
    print(f"\n[Test {total}] Testing Unified Web Portal static mount (/)...")
    r = client.get("/")
    assert r.status_code == 200
    assert "CarePulse AI" in r.text or "vite" in r.text or "html" in r.text.lower()
    print(f"  ✅ Web portal HTML served successfully at root path '/' ({len(r.text)} bytes)")
    passed += 1

    print("\n" + "=" * 65)
    print(f"🎉 ALL TESTS PASSED: {passed}/{total} functions verified with zero errors!")
    print("=" * 65)

if __name__ == "__main__":
    test_suite()
