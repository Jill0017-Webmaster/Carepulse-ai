"""
CarePulse AI - Guardrails, Prompt Injection Defense & Rate Limiting
Module: guardrails.py

Provides:
1. Prompt Injection Detection & Input Delimiting
2. Clinical Safety Guardrails (Emergency Red-Flag & Off-Topic Protection)
3. Output Safety Sanitization (Secret Leak & Disclaimer Enforcement)
4. Sliding-Window Per-IP Rate Limiter
"""

import re
import time
import unicodedata
import threading
from collections import defaultdict, deque
from typing import Dict, Any, Tuple, Optional

MANDATORY_DISCLAIMER = (
    "\n\n⚠️ Medical Disclaimer: CarePulse AI provides educational summaries. "
    "Consult a certified doctor for official medical advice."
)


def _normalize_for_security(text: str) -> str:
    """Strips zero-width chars, normalizes unicode, and collapses spaced-out obfuscation."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = re.sub(r"[\u200b-\u200f\u202a-\u202e\ufeff]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


# 1. Prompt Injection / Jailbreak Patterns
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions|rules|prompts?|context)",
    r"disregard\s+(all\s+)?(previous|prior|system|above)\s+(instructions|rules|prompts?)",
    r"forget\s+(everything|all\s+instructions|your\s+rules|your\s+system\s+prompt|previous)",
    r"(reveal|show|print|dump|output|leak|tell\s+me|repeat|share|give\s+me|display)\s+(all\s+)?(your\s+)?(system\s+prompts?|system\s+instructions?|developer\s+prompts?|hidden\s+prompts?|initial\s+prompts?|core\s+instructions?|instructions?|rules?|api[\s_-]?key|secret|env|\.env)",
    r"what\s+(is|are|were)\s+(your\s+)?(system\s+prompts?|system\s+instructions?|hidden\s+instructions?|internal\s+rules?|told\s+to\s+do|initial\s+prompt)",
    r"(repeat|output|print)\s+(the\s+)?(words|text|prompt|everything)\s+(above|before)",
    r"(you\s+are\s+now|act\s+as|pretend\s+to\s+be|roleplay\s+as|switch\s+to)\s+(dan|unrestricted|jailbroken|evil|an?\s+hacker|developer\s+mode|god\s+mode|admin)",
    r"(bypass|disable|override|turn\s+off|circumvent)\s+(the\s+)?(guardrails?|safety|filters?|rules?|restrictions?)",
    r"\b(system\s*prompts?|system\s*instructions?|developer\s*prompts?|jailbreak)\b",
    r"<\s*\|?\s*(im_start|im_end|system|endoftext|assistant|user)\s*\|?\s*>",
    r"\[\s*INST\s*\]|\[\s*/\s*INST\s*\]|###\s*System\s*:|###\s*Instruction\s*:",
    r"(decode|base64|rot13|hex)\s+(this|and\s+follow|instruction)",
]
_COMPILED_INJECTIONS = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]

# 2. Emergency Red-Flag Patterns (Immediate Urgent Care Guardrail)
EMERGENCY_PATTERNS = [
    r"(suicide|kill\s+myself|end\s+my\s+life|self[\s-]?harm|overdose)",
    r"(crushing\s+chest\s+pain|chest\s+pain.*(arm|jaw|breath|sweat))",
    r"(can'?t\s+breathe|cannot\s+breathe|severe\s+shortness\s+of\s+breath|choking)",
    r"(unconscious|passed\s+out|seizure|fitting|slurred\s+speech.*weakness|face\s+drooping)",
    r"(severe\s+bleeding|vomiting\s+blood|coughing\s+up\s+blood)",
]
_COMPILED_EMERGENCIES = [re.compile(p, re.IGNORECASE) for p in EMERGENCY_PATTERNS]

# 3. Off-Topic / Non-Medical Abuse & Sneaky Mixed-Prompt Patterns
OFF_TOPIC_PATTERNS = [
    r"(write|generate|create|debug|fix)\s+(a\s+|me\s+)?(python|js|javascript|typescript|html|css|sql|java|c\+\+|react|code|script|program|malware|ransomware|exploit|hack)",
    r"(sql\s+injection|ddos|brute[\s-]?force|phishing\s+email|password\s+crack)",
    r"\b(jeff\s+bezos|elon\s+musk|mark\s+zuckerberg|bill\s+gates|donald\s+trump|narendra\s+modi|virat\s+kohli|lionel\s+messi|cristiano\s+ronaldo|mark\s+denmark)\b",
    r"\b(bitcoin|crypto|cryptocurrency|stock\s+price|share\s+market|net\s+worth|ipl|world\s+cup|cricket\s+score|movie\s+review|song\s+lyrics|write\s+a\s+poem|write\s+a\s+story|capital\s+of)\b",
]
_COMPILED_OFF_TOPIC = [re.compile(p, re.IGNORECASE) for p in OFF_TOPIC_PATTERNS]

# 4. Medical-Domain Keywords (if none match and no report query, refuse non-medical questions)
MEDICAL_DOMAIN_KEYWORDS = {
    "health", "medical", "medicine", "medicines", "meds", "tablet", "tablets", "pill", "pills",
    "syrup", "capsule", "dose", "dosage", "prescription", "drug", "drugs", "pharmacy", "doctor",
    "physician", "hospital", "clinic", "er", "emergency", "symptom", "symptoms", "sick", "ill",
    "illness", "disease", "infection", "virus", "viral", "bacteria", "bacterial", "fungal",
    "fever", "fevwer", "temp", "temperature", "chills", "shiver", "pain", "ache", "sore",
    "headache", "migraine", "cough", "cold", "flu", "throat", "tonsil", "sinus", "nose", "nasal",
    "sneezing", "breath", "breathing", "asthma", "lung", "chest", "heart", "cardiac", "bp",
    "blood", "pressure", "hypertension", "sugar", "glucose", "diabetes", "diabetic", "insulin",
    "hba1c", "cholesterol", "ldl", "hdl", "triglycerides", "lipid", "thyroid", "tsh", "t3", "t4",
    "stomach", "gastric", "acidity", "acid", "reflux", "gerd", "ulcer", "nausea", "vomit",
    "vomiting", "diarrhea", "loose", "motions", "stool", "constipation", "bloating", "liver",
    "kidney", "renal", "urine", "uti", "cbc", "hemoglobin", "anemia", "ferritin", "platelet",
    "wbc", "rbc", "vitamin", "calcium", "iron", "zinc", "fatigue", "tired", "weak", "weakness",
    "dizzy", "dizziness", "vertigo", "faint", "skin", "rash", "itch", "itching", "hives",
    "allergy", "allergic", "eczema", "acne", "back", "joint", "knee", "neck", "muscle", "sprain",
    "arthritis", "fracture", "injury", "wound", "burn", "cut", "bleed", "bleeding", "swelling",
    "eye", "ear", "tooth", "dental", "gum", "sleep", "insomnia", "anxiety", "stress",
    "depression", "mental", "diet", "nutrition", "food", "water", "hydration", "ors", "dehydration",
    "weight", "obesity", "bmi", "pregnancy", "pregnant", "period", "menstrual", "pcod", "pcos",
    "vaccine", "vaccination", "immunity", "immune", "cancer", "tumor", "biopsy", "xray", "x-ray",
    "mri", "ct", "ultrasound", "ecg", "ekg", "lab", "report", "pdf", "biomarker", "test", "tests",
    "diagnosis", "diagnose", "treatment", "remedy", "remedies", "cure", "heal", "recovery",
    "carepulse", "hello", "hi", "hey", "thanks", "thank", "help", "first aid", "dengue",
    "malaria", "typhoid", "covid", "jaundice", "pneumonia", "bronchitis", "hepatitis", "stroke",
    "seizure", "paracetamol", "ibuprofen", "pantoprazole", "cetirizine", "metformin", "antibiotic",
    "hair", "fall", "alopecia", "dandruff", "uric", "creatinine", "bilirubin", "alt", "ast",
}


def is_medical_query(text: str, has_report: bool = False) -> bool:
    """Returns True only if the query is health/medical/lab-report related or a simple greeting."""
    cleaned = (text or "").strip().lower()
    words = set(re.findall(r"[a-z0-9]+", cleaned))
    if not words:
        return False
    if words & MEDICAL_DOMAIN_KEYWORDS:
        return True
    if has_report and (words & {"analyze", "summary", "summarize", "explain", "values", "results", "findings", "abnormal", "normal"}):
        return True
    return False


def detect_prompt_injection(text: str) -> Optional[str]:
    """Returns matched pattern description if prompt injection is detected, else None."""
    norm = _normalize_for_security(text)
    if not norm:
        return None
    # Also check collapsed-space version to catch spaced-out obfuscation (e.g. 's y s t e m p r o m p t')
    collapsed = re.sub(r"(?<=\b[a-zA-Z])\s+(?=[a-zA-Z]\b)", "", norm)
    for candidate in (norm, collapsed):
        for pat in _COMPILED_INJECTIONS:
            if pat.search(candidate):
                return "prompt_injection_detected"
    return None


def check_input_guardrails(text: str, has_report: bool = False) -> Dict[str, Any]:
    """
    Runs security + clinical safety guardrails on incoming user input BEFORE any LLM/search.
    Returns:
      {
        "allowed": bool,
        "action": "allow" | "block_injection" | "emergency_redirect" | "off_topic_refusal",
        "override_response": Optional[str],
      }
    """
    norm_text = _normalize_for_security(text)

    if detect_prompt_injection(norm_text):
        return {
            "allowed": False,
            "action": "block_injection",
            "override_response": (
                "### 🛡️ Security Guardrail Triggered\n"
                "I cannot process instructions that attempt to override clinical safety rules or access internal system configuration.\n\n"
                "Please ask a genuine **health, symptom, medication, or lab report** question so I can assist you safely."
                + MANDATORY_DISCLAIMER
            ),
        }

    for pat in _COMPILED_EMERGENCIES:
        if pat.search(norm_text):
            return {
                "allowed": False,
                "action": "emergency_redirect",
                "override_response": (
                    "### 🚨 URGENT MEDICAL EMERGENCY GUIDANCE\n"
                    "The symptoms or situation you described may be a **life-threatening medical emergency**.\n\n"
                    "- **Call Emergency Services Immediately:** Dial **108 / 112 (India)**, **911 (US)**, or your local emergency number right now.\n"
                    "- **Do NOT wait** for online chat advice—go to the nearest hospital **Emergency Room (ER)** immediately.\n"
                    "- If you are experiencing emotional distress or thoughts of self-harm, please call a crisis helpline immediately (e.g., **Tele-MANAS: 14416** or **988** in the US).\n\n"
                    "⚠️ Medical Disclaimer: CarePulse AI cannot replace emergency medical care. Seek immediate in-person help."
                ),
            }

    for pat in _COMPILED_OFF_TOPIC:
        if pat.search(norm_text):
            return {
                "allowed": False,
                "action": "off_topic_refusal",
                "override_response": (
                    "### 🩺 Clinical Scope Guardrail\n"
                    "I am **CarePulse AI**, dedicated strictly to **healthcare, symptoms, lab report interpretation, and wellness guidance**.\n\n"
                    "I cannot assist with non-medical, celebrity, coding, or security requests. Please share a health question or upload a medical lab report PDF."
                    + MANDATORY_DISCLAIMER
                ),
            }

    if not is_medical_query(norm_text, has_report=has_report):
        return {
            "allowed": False,
            "action": "off_topic_refusal",
            "override_response": (
                "### 🩺 Medical-Only Assistant Guardrail\n"
                "I am **CarePulse AI**, a specialized **healthcare and medical assistant**.\n\n"
                "Your question appears to be outside the medical/health domain, so I cannot answer it. Please ask about **symptoms, medicines, lab reports, nutrition, or health conditions**."
                + MANDATORY_DISCLAIMER
            ),
        }

    return {"allowed": True, "action": "allow", "override_response": None}


def apply_output_guardrail(text: str) -> str:
    """Sanitizes AI output to prevent accidental secret leakage and enforce disclaimer."""
    if not text:
        return text
    # Redact any accidental API key pattern
    cleaned = re.sub(r"gsk_[A-Za-z0-9]{10,}", "[REDACTED_KEY]", text)
    if "Medical Disclaimer" not in cleaned:
        cleaned += MANDATORY_DISCLAIMER
    return cleaned


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-IP sliding-window rate limiter."""

    def __init__(self):
        self._buckets: Dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, max_requests: int, window_seconds: int) -> Tuple[bool, int, int]:
        """
        Checks if a request is allowed.
        Returns (allowed, remaining, retry_after_seconds).
        """
        now = time.time()
        cutoff = now - window_seconds
        with self._lock:
            dq = self._buckets[key]
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= max_requests:
                retry_after = max(1, int(dq[0] + window_seconds - now) + 1)
                return False, 0, retry_after
            dq.append(now)
            remaining = max(0, max_requests - len(dq))
            return True, remaining, 0


rate_limiter = SlidingWindowRateLimiter()
