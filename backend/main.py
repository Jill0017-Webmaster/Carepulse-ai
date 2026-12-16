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
import time
from typing import Dict, Any, Optional, List
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

from pii_sanitizer import anonymize_pii, extract_abnormal_biomarkers
from rag_agent import rag_pipeline
from learned_knowledge import learned_kb
from guardrails import rate_limiter, detect_prompt_injection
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
async def security_ratelimit_and_latency(request: Request, call_next):
    """Enforces localhost/origin security, per-IP rate limiting, and measures latency."""
    start_ts = time.perf_counter()
    client_host = request.client.host if request.client else "unknown"

    if request.url.path.startswith("/api/"):
        origin = request.headers.get("origin", "")
        if not IS_CLOUD:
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

        # Sliding-window rate limiting (exempt local testclient so test suite runs freely)
        if client_host != "testclient":
            is_heavy = request.url.path in (
                "/api/chat", "/api/analyze-report", "/api/upload", "/api/ingest-text"
            )
            limit = 25 if is_heavy else 90
            bucket = f"{client_host}:{'heavy' if is_heavy else 'general'}"
            allowed, remaining, retry_after = rate_limiter.check(bucket, limit, 60)
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded. Please wait before sending more requests."},
                    headers={"Retry-After": str(retry_after), "X-RateLimit-Remaining": "0"},
                )
        else:
            remaining = 999

        response = await call_next(request)
        latency_ms = round((time.perf_counter() - start_ts) * 1000, 2)
        response.headers["X-Response-Time-Ms"] = str(latency_ms)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        return response

    return await call_next(request)


ALLOWED_MODELS = {"openai/gpt-oss-120b", "qwen/qwen3.8-27b", "carepulse-local"}


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000, description="Patient health question or symptoms")
    groq_model: Optional[str] = Field(default=None, description="Target AI model")

    @field_validator("question")
    @classmethod
    def clean_question(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty.")
        return cleaned


class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: List[str] = Field(default_factory=list)
    model_used: str
    guardrail_status: str = "passed"
    latency_ms: float = 0.0


class AnalyzeReportResponse(BaseModel):
    success: bool
    analysis: str
    model_used: str
    filename: str
    biomarkers_found: int = 0
    latency_ms: float = 0.0


class GroqModelPayload(BaseModel):
    model: str = Field(..., min_length=2, max_length=100)

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: str) -> str:
        cleaned = v.strip()
        if cleaned not in ALLOWED_MODELS:
            raise ValueError(f"Unsupported model '{cleaned}'. Allowed: {sorted(ALLOWED_MODELS)}")
        return cleaned


class TextIngestRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=100000)
    filename: Optional[str] = Field(default="Pasted_Medical_Report.txt", max_length=120)

    @field_validator("text")
    @classmethod
    def check_injection_in_report(cls, v: str) -> str:
        if detect_prompt_injection(v):
            raise ValueError("Uploaded text contains unsafe prompt injection instructions.")
        return v


class KnowledgeStatsResponse(BaseModel):
    total_learned: int
    models_contributed: List[str] = Field(default_factory=list)
    last_updated: Optional[str] = None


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


@app.get("/api/knowledge-stats", response_model=KnowledgeStatsResponse)
def get_knowledge_stats() -> KnowledgeStatsResponse:
    """Returns stats on CarePulse's self-learned offline clinical knowledge base."""
    return KnowledgeStatsResponse(**learned_kb.stats())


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


@app.post("/api/chat", response_model=ChatResponse)
def chat_with_report(payload: ChatRequest) -> ChatResponse:
    """
    Accepts patient question, applies security/clinical guardrails, queries AI with
    exponential backoff, and returns structured Pydantic output with latency.
    """
    t0 = time.perf_counter()
    result = rag_pipeline.query(
        payload.question,
        groq_model=payload.groq_model,
    )
    return ChatResponse(
        question=payload.question,
        answer=result["answer"],
        sources=result.get("sources", []),
        model_used=result["model_used"],
        guardrail_status=result.get("guardrail_status", "passed"),
        latency_ms=result.get("latency_ms", round((time.perf_counter() - t0) * 1000, 2)),
    )


@app.post("/api/analyze-report", response_model=AnalyzeReportResponse)
def analyze_full_report(payload: ChatRequest) -> AnalyzeReportResponse:
    """
    Sends the full uploaded lab report text to AI for structured clinical analysis
    with latency tracking and Pydantic output validation.
    """
    t0 = time.perf_counter()
    result = rag_pipeline.analyze_report_with_groq(
        groq_model=payload.groq_model,
    )
    return AnalyzeReportResponse(
        success=bool(result.get("success", True)),
        analysis=result.get("analysis", ""),
        model_used=result.get("model_used", "CarePulse Universal Extractor"),
        filename=result.get("filename", rag_pipeline.current_filename),
        biomarkers_found=int(result.get("biomarkers_found", 0)),
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
    )

# Mount built frontend directly for a unified, single-portal experience on port 8000
frontend_dist = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend", "dist"))
if os.path.exists(frontend_dist):
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
