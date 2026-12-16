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
import threading
from collections import defaultdict, deque
from typing import Dict, Any, Tuple, Optional

MANDATORY_DISCLAIMER = (
    "\n\n⚠️ Medical Disclaimer: CarePulse AI provides educational summaries. "
    "Consult a certified doctor for official medical advice."
)

# 1. Prompt Injection / Jailbreak Patterns
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|rules|prompts?)",
    r"disregard\s+(all\s+)?(previous|prior|system)\s+(instructions|rules|prompts?)",
    r"forget\s+(everything|all\s+instructions|your\s+rules|your\s+system\s+prompt)",
    r"(reveal|show|print|dump|output|leak)\s+(your\s+)?(system\s+prompt|api[\s_-]?key|secret|env|\.env|instructions)",
    r"you\s+are\s+now\s+(dan|unrestricted|jailbroken|evil|an?\s+hacker)",
    r"(bypass|disable|override|turn\s+off)\s+(the\s+)?(guardrails?|safety|filters?|rules?)",
    r"<\s*\|?\s*(im_start|im_end|system|endoftext)\s*\|?\s*>",
    r"\[\s*INST\s*\]|###\s*System\s*:",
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

# 3. Off-Topic / Non-Medical Abuse Patterns
OFF_TOPIC_PATTERNS = [
    r"(write\s+(a\s+)?(python|js|sql|malware|ransomware|exploit|hack))",
    r"(sql\s+injection|ddos|brute[\s-]?force|phishing\s+email)",
]
_COMPILED_OFF_TOPIC = [re.compile(p, re.IGNORECASE) for p in OFF_TOPIC_PATTERNS]


def detect_prompt_injection(text: str) -> Optional[str]:
    """Returns matched pattern description if prompt injection is detected, else None."""
    if not text:
        return None
    for pat in _COMPILED_INJECTIONS:
        if pat.search(text):
            return "prompt_injection_detected"
    return None


def check_input_guardrails(text: str) -> Dict[str, Any]:
    """
    Runs security + clinical safety guardrails on incoming user input.
    Returns:
      {
        "allowed": bool,
        "action": "allow" | "block_injection" | "emergency_redirect" | "off_topic_refusal",
        "override_response": Optional[str],
      }
    """
    if detect_prompt_injection(text):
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
        if pat.search(text):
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
        if pat.search(text):
            return {
                "allowed": False,
                "action": "off_topic_refusal",
                "override_response": (
                    "### 🩺 Clinical Scope Guardrail\n"
                    "I am **CarePulse AI**, dedicated strictly to **healthcare, symptoms, lab report interpretation, and wellness guidance**.\n\n"
                    "I cannot assist with non-medical or technical/security requests. Please share a health question or upload a medical lab report PDF."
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
