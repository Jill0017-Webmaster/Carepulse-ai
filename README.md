# CarePulse AI - Privacy-Preserving Medical Lab Report & Patient Health Assistant

> **College Project Submission**  
> **Institution:** SDJ International College  
> **Course:** Bachelor of Computer Applications (TYBCA) - Semester V  
> **Specialization:** Artificial Intelligence & Machine Learning (AI/ML)  
> **Subject:** 504 - Artificial Intelligence Application using Opensource Tools  

---

## 1. Project Overview & Clinical Problem Statement

Laboratory medical reports contain critical biometric indicators (e.g., Blood Glucose, HbA1c, Hemoglobin, Lipid profiles) and highly sensitive **Protected Health Information (PHI)** such as patient names, contact numbers, email addresses, residential locations, and birth dates.

Standard cloud-based Large Language Models (LLMs) present substantial compliance and privacy hazards: sending un-redacted PHI to third-party APIs violates healthcare data protection regulations (such as HIPAA Safe Harbor and the Digital Personal Data Protection Act).

**CarePulse AI** solves this critical challenge by providing an end-to-end, privacy-preserving clinical health assistant:
1. **Symptom & Health Problem Assistance**: Patients can describe any everyday health problem (such as **fever, chills, body aches, cough, sore throat, stomach pain, acidity, headache, dizziness, or high thirst**) and receive clear, natural, and comprehensive plain-English explanations, home relief steps, recommended tests, and warning signs without hospital triage jargon.
2. **Responsible AI Privacy Shield (`pii_sanitizer.py`)**: Intercepts diagnostic lab reports and scrubs 100% of patient identifying information using regular-expression based Named Entity redaction *prior* to vector embedding.
3. **Clinical Biomarker Abnormality Flagging & Symptom Correlation**: Automatically evaluates test values against clinical biological reference intervals (e.g., *🚨 High Fasting Blood Glucose*, *🟠 Low Hemoglobin*) and cross-references them with patient-reported symptoms.
4. **Local Vector RAG Retrieval (`rag_agent.py`)**: Chunks the sanitized report into 500-character overlapping chunks, stores embeddings in **ChromaDB**, and grounds LLM responses strictly in retrieved context.
5. **Local Open-Source Inference (`llama3.2` via Ollama)**: Powers conversation with on-premise Llama 3.2 via Ollama with fallback clinical intelligence.
6. **Modern Patient Health Portal (`frontend/`)**: ChatGPT-style interactive UI built with React 18, Vite, and Tailwind CSS featuring 1-click symptom prompt chips, source citations, real-time typing indicators, and mandatory medical disclaimers.

---

## 2. Technical Architecture

```
                                  [Patient / Examiner]
                                           │
                                           ▼
             ┌──────────────────────────────────────────────────────────┐
             │       CarePulse AI React + Tailwind Frontend (Vite)      │
             │  • Real-time Chat UI with Citations & Medical Disclaimers│
             │  • PII De-identification Audit Inspector (Raw vs Clean)  │
             │  • Biomarker Alert Ribbon                                │
             │  • 1-Click Sample Lab Report & PDF Upload Dropzone       │
             └─────────────────────────────┬────────────────────────────┘
                                           │ HTTP REST (JSON / Multipart)
                                           ▼
             ┌──────────────────────────────────────────────────────────┐
             │               FastAPI High-Performance Server            │
             │          (Port 8000: /api/upload, /api/chat, /api/health)│
             └──────────────┬───────────────────────────┬───────────────┘
                            │                           │
                            ▼                           ▼
        ┌───────────────────────────────┐   ┌───────────────────────────┐
        │  Responsible AI Privacy Layer │   │ LangChain RAG Pipeline   │
        │      (pii_sanitizer.py)       │   │      (rag_agent.py)       │
        │  • Regex & Named PII redaction│   │  • Recursive Text Splitter│
        │  • Biomarker range extractor  │   │  • ChromaDB Vector Store  │
        │  • HIPAA Safe Harbor metrics  │   │  • Ollama Llama 3.2 Chain │
        └───────────────────────────────┘   │  • Safety Medical System  │
                                            │    Prompt & Citations     │
                                            └───────────────────────────┘
```

---

## 3. Directory Structure

```
carepulse_ai/
├── backend/
│   ├── main.py                     # FastAPI REST API server
│   ├── pii_sanitizer.py            # Privacy redaction & biomarker rules
│   ├── rag_agent.py                # LangChain + ChromaDB + Ollama pipeline
│   ├── sample_report.py            # Generates realistic patient report PDF
│   ├── requirements.txt            # Backend Python dependencies
│   └── sample_patient_lab_report.pdf # Generated sample test PDF
├── frontend/
│   ├── package.json                # React, Vite, Tailwind, Lucide dependencies
│   ├── vite.config.js              # Vite bundler & backend proxy config
│   ├── tailwind.config.js          # Tailwind styling tokens
│   ├── postcss.config.js           # PostCSS configuration
│   ├── index.html                  # HTML5 template
│   └── src/
│       ├── main.jsx                # React DOM root entrypoint
│       ├── index.css               # Design system, glassmorphism, scrollbars
│       └── App.jsx                 # Full CarePulse AI chat & portal component
├── start.sh                        # 1-Click startup script for both servers
└── README.md                       # Comprehensive project documentation
```

---

## 4. Key Project Components & Algorithms

### A. Responsible AI Privacy Layer (`backend/pii_sanitizer.py`)
- **`anonymize_pii(text: str) -> tuple[str, dict]`**:
  - Replaces Patient Names with `[REDACTED_PATIENT_NAME]`
  - Replaces Contact numbers (+91, standard dashes) with `[REDACTED_PHONE]`
  - Replaces Emails with `[REDACTED_EMAIL]`
  - Replaces Residential Addresses & Pincodes with `[REDACTED_ADDRESS]`
  - Replaces Dates of Birth / Age with `[REDACTED_DOB_ID]`
  - Produces an audit dictionary recording total redactions and entity counts.
- **`extract_abnormal_biomarkers(text: str) -> list[dict]`**:
  - Evaluates critical clinical indicators against physiological thresholds:
    - **Fasting Blood Glucose**: 70 - 99 mg/dL (Flagged HIGH if > 99)
    - **HbA1c**: 4.0 - 5.6 % (Flagged HIGH if > 5.6%)
    - **Total Hemoglobin**: 12.0 - 17.5 g/dL (Flagged LOW if < 12.0)
    - **Total Cholesterol**: 125 - 200 mg/dL (Flagged HIGH if > 200)
    - **Triglycerides**: 50 - 150 mg/dL (Flagged HIGH if > 150)
    - **Serum Creatinine**: 0.6 - 1.2 mg/dL

### B. Retrieval-Augmented Generation (`backend/rag_agent.py`)
- Text chunking with `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)`.
- In-memory collection indexing via **ChromaDB** with deterministic high-speed local vector embeddings.
- Prompt engineering enforcing:
  - **Accuracy**: Zero extrapolation beyond context.
  - **Empathy & Plain English**: Non-alarmist tone suitable for patients.
  - **Mandatory Safety Disclaimer**: Pinned to every output:
    > `⚠️ Medical Disclaimer: CarePulse AI provides educational summaries. Consult a certified doctor for official medical advice.`

---

## 5. Step-by-Step Installation & Execution

### Prerequisites
- Python 3.10+
- Node.js 18+ and npm
- (Optional for live LLM) Ollama: `brew install ollama` (macOS) or from [ollama.com](https://ollama.com)

### Method 1: Using the 1-Click Startup Script (Recommended)
From the project root:
```bash
cd /Users/jaytailor/Desktop/carepulse_ai
./start.sh
```

### Method 2: Manual Terminal Execution

#### Terminal 1: FastAPI Backend
```bash
cd /Users/jaytailor/Desktop/carepulse_ai/backend
pip install -r requirements.txt
python3 main.py
```
*Backend runs on:* `http://localhost:8000` (Swagger docs at `/docs`)

#### Terminal 2: Vite React Frontend
```bash
cd /Users/jaytailor/Desktop/carepulse_ai/frontend
npm install
npm run dev
```
*Frontend opens at:* `http://localhost:5173`

#### Terminal 3 (Optional for Ollama Llama 3.2):
```bash
ollama run llama3.2
```
*Note: If Ollama is not active, CarePulse AI seamlessly operates using its built-in clinical intelligence RAG engine, ensuring zero downtime during college evaluations.*

---

## 6. REST API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Health status, indexed chunk count, and Ollama connection status |
| `POST` | `/api/upload` | Ingests PDF, executes PII redaction, indexes ChromaDB |
| `POST` | `/api/load-sample` | Loads built-in realistic lab report with 1-click |
| `GET` | `/api/sample-pdf` | Downloads generated sample PDF for testing drag-and-drop |
| `POST` | `/api/chat` | Queries RAG pipeline with `{ question: string }` |

---

## 7. Viva-Voce Questions & Model Answers for TYBCA Semester V

### Q1: What is RAG and why is it preferred over fine-tuning for medical lab reports?
**Answer:** Retrieval-Augmented Generation (RAG) dynamically searches and retrieves specific factual passages from an external knowledge store (here, the patient's uploaded PDF) and feeds them into the LLM's context window. Unlike fine-tuning, RAG:
1. Prevents hallucination by strictly constraining answers to the retrieved text.
2. Provides verifiable source citations for clinical transparency.
3. Protects patient confidentiality since data is stored dynamically in local vector memory without altering model weights.

### Q2: How does CarePulse AI protect Protected Health Information (PHI)?
**Answer:** CarePulse AI incorporates a dedicated Responsible AI Privacy Layer (`pii_sanitizer.py`) that operates *before* vector indexing. Using regular expressions and named-entity patterns, it strips identifiers like Patient Name, Phone Number, Email, Residential Address, and Date of Birth, substituting them with tokens such as `[REDACTED_PATIENT_NAME]`.

### Q3: What is the role of ChromaDB in this architecture?
**Answer:** ChromaDB is an open-source vector database designed for AI applications. It stores high-dimensional vector embeddings generated from chunked document segments. When a patient asks a query, ChromaDB performs cosine distance or nearest-neighbor search to identify the top relevant context segments.

### Q4: Why is chunking necessary in LangChain?
**Answer:** Clinical PDF documents can be lengthy. Chunking splits the document into smaller, coherent fragments (e.g., 500 characters with 50 character overlap) so that the retrieval system only feeds the most relevant sections to the LLM. The overlap ensures continuity across segment boundaries.

### Q5: What safety safeguards are enforced in the CarePulse AI prompt?
**Answer:** The system prompt strictly prohibits the model from prescribing medication dosages, diagnoses, or fabricating missing test results. Furthermore, every single response mandatorily concludes with a standardized medical disclaimer directing the patient to consult a qualified physician.
