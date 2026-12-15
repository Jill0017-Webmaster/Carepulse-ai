"""
CarePulse AI - FastAPI REST Server
Module: main.py

Author: TYBCA AI/ML Specialization Project
Subject: 504 - Artificial Intelligence Application using Opensource Tools
Institution: SDJ International College

Description:
FastAPI REST API server serving the CarePulse AI Patient Health Assistant.
Integrates PII de-identification, LangChain ChromaDB RAG, and Ollama Llama 3.2.
"""

import os
from typing import Dict, Any, Optional
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from pii_sanitizer import anonymize_pii, extract_abnormal_biomarkers
from rag_agent import rag_pipeline
from learned_knowledge import learned_kb
from sample_report import SAMPLE_REPORT_TEXT, create_sample_pdf

app = FastAPI(
    title="CarePulse AI - Healthcare Assistant API",
    description="Privacy-Preserving Medical Lab Report & Patient Health Assistant",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

IS_CLOUD = bool(os.getenv("RENDER") or os.getenv("FRONTEND_URL"))
FRONTEND_URL = os.getenv("FRONTEND_URL", "").strip().rstrip("/")

allowed_origins = [
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]
if FRONTEND_URL:
    allowed_origins.append(FRONTEND_URL)

# Strict CORS: local CarePulse origins locally, or Vercel/configured frontend in cloud
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=r"^https://.*\.vercel\.app$" if IS_CLOUD else None,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def restrict_to_localhost(request: Request, call_next):
    """Blocks external network clients locally; validates allowed origins in cloud."""
    if request.url.path.startswith("/api/"):
        origin = request.headers.get("origin", "")
        if not IS_CLOUD:
            client_host = request.client.host if request.client else ""
            if client_host not in ("127.0.0.1", "::1", "localhost", "testclient"):
                return JSONResponse(status_code=403, content={"detail": "Forbidden"})
            if origin and not (
                origin.startswith("http://localhost:")
                or origin.startswith("http://127.0.0.1:")
            ):
                return JSONResponse(status_code=403, content={"detail": "Forbidden origin"})
        else:
            if origin and not (
                origin == FRONTEND_URL
                or (origin.startswith("https://") and origin.endswith(".vercel.app"))
                or origin.startswith("http://localhost:")
                or origin.startswith("http://127.0.0.1:")
            ):
                return JSONResponse(status_code=403, content={"detail": "Forbidden origin"})
    return await call_next(request)


class ChatRequest(BaseModel):
    question: str
    groq_model: Optional[str] = None


class GroqModelPayload(BaseModel):
    model: str


class TextIngestRequest(BaseModel):
    text: str
    filename: Optional[str] = "Pasted_Medical_Report.txt"


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    """Health status check and Ollama + Groq connectivity inspection."""
    ollama_status = rag_pipeline.check_ollama_status()
    groq_status = rag_pipeline.check_groq_status()
    return {
        "status": "online",
        "service": "CarePulse AI RAG Backend",
        "version": "1.1.0",
        "academic_affiliation": "TYBCA (AI/ML) - SDJ International College",
        "subject": "504 - AI Application using Opensource Tools",
        "groq": groq_status,
        "ollama": ollama_status,
        "active_document": rag_pipeline.current_filename,
        "indexed_chunks": len(rag_pipeline.chunks),
        "abnormal_biomarkers_count": len(rag_pipeline.abnormal_biomarkers),
    }


@app.get("/api/groq-status")
def get_groq_status() -> Dict[str, Any]:
    """Inspects backend Groq AI configuration and connectivity status."""
    return rag_pipeline.check_groq_status()


@app.get("/api/knowledge-stats")
def get_knowledge_stats() -> Dict[str, Any]:
    """Returns stats on CarePulse's self-learned offline clinical knowledge base."""
    return learned_kb.stats()


@app.post("/api/set-groq-model")
def set_groq_model(payload: GroqModelPayload) -> Dict[str, Any]:
    """Switches the active Groq model on the backend (API key remains backend-only)."""
    rag_pipeline.set_groq_model(payload.model)
    status = rag_pipeline.check_groq_status()
    return {
        "success": status.get("valid", False),
        "status": status,
    }


@app.post("/api/upload")
async def upload_medical_pdf(file: UploadFile = File(...)) -> Dict[str, Any]:
    """
    Accepts PDF lab report upload, executes PII redaction,
    indexes into ChromaDB vector store, and returns audit + biomarkers.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file format. Please upload a PDF medical laboratory report.",
        )

    try:
        contents = await file.read()
        if len(contents) == 0:
            raise HTTPException(status_code=400, detail="The uploaded PDF file is empty.")

        result = rag_pipeline.ingest_pdf_bytes(contents, file.filename)
        return {
            "success": True,
            "filename": result["filename"],
            "raw_text": result["raw_text"],
            "anonymized_text": result["anonymized_text"],
            "pii_audit": result["pii_audit"],
            "abnormal_biomarkers": result["abnormal_biomarkers"],
            "total_chunks": result["total_chunks"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process PDF report: {str(e)}")


@app.post("/api/ingest-text")
def ingest_text_report(payload: TextIngestRequest) -> Dict[str, Any]:
    """Ingests raw report text directly without needing a PDF file."""
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    result = rag_pipeline.ingest_text(payload.text, payload.filename or "Report.txt")
    return {
        "success": True,
        "filename": result["filename"],
        "raw_text": result["raw_text"],
        "anonymized_text": result["anonymized_text"],
        "pii_audit": result["pii_audit"],
        "abnormal_biomarkers": result["abnormal_biomarkers"],
        "total_chunks": result["total_chunks"],
    }


@app.post("/api/load-sample")
def load_sample_report() -> Dict[str, Any]:
    """
    Loads the pre-configured comprehensive medical lab report into the RAG vector store
    for immediate 1-click live testing during presentations.
    """
    result = rag_pipeline.ingest_text(SAMPLE_REPORT_TEXT, "Sample_Rajesh_Sharma_Lab_Report.pdf")
    return {
        "success": True,
        "filename": result["filename"],
        "raw_text": result["raw_text"],
        "anonymized_text": result["anonymized_text"],
        "pii_audit": result["pii_audit"],
        "abnormal_biomarkers": result["abnormal_biomarkers"],
        "total_chunks": result["total_chunks"],
    }


@app.get("/api/sample-pdf")
@app.get("/api/download-sample")
def download_sample_pdf():
    """Provides a downloadable sample patient PDF for drag-and-drop testing."""
    pdf_path = os.path.join(os.path.dirname(__file__), "sample_patient_lab_report.pdf")
    if not os.path.exists(pdf_path):
        create_sample_pdf(pdf_path)
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename="CarePulse_Sample_Medical_Report.pdf",
    )


@app.post("/api/chat")
def chat_with_report(payload: ChatRequest) -> Dict[str, Any]:
    """
    Accepts patient question, queries ChromaDB, Groq AI (Llama 3.3 70B), or Ollama (Llama 3.2),
    returns grounded plain-English answer, sources, and safety disclaimer.
    """
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    result = rag_pipeline.query(
        question,
        groq_model=payload.groq_model,
    )
    return {
        "question": question,
        "answer": result["answer"],
        "sources": result["sources"],
        "model_used": result["model_used"],
    }




@app.post("/api/analyze-report")
def analyze_full_report(payload: ChatRequest) -> Dict[str, Any]:
    """
    Sends the full uploaded lab report text directly to Groq AI for a complete
    structured medical analysis: biomarker breakdown, health risks, medicines,
    diet recommendations, and follow-up tests.
    """
    result = rag_pipeline.analyze_report_with_groq(
        groq_model=payload.groq_model,
    )
    return result

# Mount built frontend directly for a unified, single-portal experience on port 8000
frontend_dist = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend", "dist"))
if os.path.exists(frontend_dist):
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
