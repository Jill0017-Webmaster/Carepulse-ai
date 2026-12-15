"""
CarePulse AI - Self-Learning Offline Clinical Knowledge Base
Module: learned_knowledge.py

Automatically learns from every cloud/local clinical prediction (with PII stripped),
persists anonymized symptom-to-guidance knowledge locally in JSON, and retrieves
high-accuracy matches via hybrid semantic + token similarity for CarePulse Local.
"""

import os
import re
import json
import time
import threading
from typing import List, Dict, Any, Optional
from pii_sanitizer import anonymize_pii
from medical_dataset import CLINICAL_DATASET

KNOWLEDGE_FILE = os.path.join(os.path.dirname(__file__), "carepulse_knowledge.json")
MAX_ENTRIES = 500

SYNONYM_MAP = {
    "fevwer": "fever", "temperature": "fever", "pyrexia": "fever", "chills": "fever",
    "sugar": "glucose", "diabetes": "glucose", "diabetic": "glucose", "insulin": "glucose",
    "bp": "hypertension", "pressure": "hypertension",
    "tired": "fatigue", "exhausted": "fatigue", "sleepy": "fatigue", "weak": "weakness",
    "gas": "acidity", "gastric": "acidity", "heartburn": "acidity", "reflux": "acidity", "gerd": "acidity",
    "tummy": "stomach", "belly": "stomach", "abdomen": "stomach", "abdominal": "stomach",
    "motions": "diarrhea", "loose": "diarrhea", "stool": "diarrhea", "vomiting": "diarrhea",
    "migraine": "headache", "head": "headache",
    "throat": "cough", "flu": "cough", "sneezing": "cold", "runny": "cold", "nasal": "cold",
    "itch": "itching", "itchy": "itching", "hives": "rash", "allergic": "allergy",
    "knee": "joint", "spine": "back", "muscle": "back", "sprain": "back",
    "ldl": "cholesterol", "hdl": "cholesterol", "triglycerides": "cholesterol", "lipid": "cholesterol",
    "hypothyroidism": "thyroid", "hyperthyroidism": "thyroid", "tsh": "thyroid",
}

STOP_WORDS = {
    "i", "me", "my", "myself", "we", "our", "you", "your", "he", "she", "it",
    "they", "what", "which", "who", "whom", "this", "that", "these", "those",
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "having", "do", "does", "did", "doing", "a", "an", "the", "and",
    "but", "if", "or", "because", "as", "until", "while", "of", "at", "by",
    "for", "with", "about", "against", "between", "into", "through", "during",
    "before", "after", "above", "below", "to", "from", "up", "down", "in",
    "out", "on", "off", "over", "under", "again", "further", "then", "once",
    "here", "there", "when", "where", "why", "how", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "can", "will",
    "just", "should", "now", "please", "tell", "give", "take", "feel", "feeling",
    "experiencing", "having", "past", "days", "day",
}


def _tokenize(text: str) -> List[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    out = []
    for w in words:
        if len(w) > 1 and w not in STOP_WORDS:
            out.append(SYNONYM_MAP.get(w, w))
    return out


def _embed_64(text: str) -> List[float]:
    vec = [0.0] * 64
    for w in _tokenize(text):
        idx = hash(w) % 64
        vec[idx] += 1.0
    norm = sum(x * x for x in vec) ** 0.5
    if norm > 0:
        vec = [round(x / norm, 5) for x in vec]
    return vec


def _cosine(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


class LearnedKnowledgeStore:
    def __init__(self, filepath: str = KNOWLEDGE_FILE):
        self.filepath = filepath
        self._lock = threading.Lock()
        self.entries: List[Dict[str, Any]] = []
        self._load()
        self._seed_dataset()

    def _seed_dataset(self) -> None:
        """Ensures curated clinical dataset entries are present in the knowledge store."""
        existing_ids = {e.get("id") for e in self.entries}
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        added = False
        for item in CLINICAL_DATASET:
            if item["id"] not in existing_ids:
                tokens = sorted(list(set(_tokenize(item["question"]))))
                self.entries.append({
                    "id": item["id"],
                    "question": item["question"],
                    "answer": item["answer"],
                    "tokens": tokens,
                    "vec": _embed_64(item["question"]),
                    "model_used": "CarePulse Clinical Dataset",
                    "biomarkers": [],
                    "hits": 1,
                    "created_at": now_iso,
                    "updated_at": now_iso,
                })
                added = True
        if added:
            self._save()

    def _load(self) -> None:
        if not os.path.exists(self.filepath):
            self.entries = []
            return
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    self.entries = data
        except Exception as e:
            print(f"[CarePulse KB] Failed to load knowledge file: {e}")
            self.entries = []

    def _save(self) -> None:
        try:
            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump(self.entries, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[CarePulse KB] Failed to save knowledge file: {e}")

    def _score_pair(
        self,
        q_tokens: set,
        q_vec: List[float],
        entry: Dict[str, Any],
    ) -> float:
        e_tokens = set(entry.get("tokens", []))
        if not q_tokens or not e_tokens:
            return 0.0
        intersection = len(q_tokens & e_tokens)
        union = len(q_tokens | e_tokens)
        jaccard = intersection / union if union else 0.0
        recall = intersection / len(q_tokens) if q_tokens else 0.0
        token_score = 0.5 * jaccard + 0.5 * recall

        e_vec = entry.get("vec") or _embed_64(entry.get("question", ""))
        cos_sim = _cosine(q_vec, e_vec)

        return round(0.65 * token_score + 0.35 * max(0.0, cos_sim), 4)

    def learn(
        self,
        question: str,
        answer: str,
        model_used: str,
        biomarkers: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Sanitizes and stores a completed clinical prediction for future offline learning."""
        if not question or not answer or len(answer.strip()) < 60:
            return

        # Strip any PII before persisting
        safe_q, _ = anonymize_pii(question.strip())
        safe_a, _ = anonymize_pii(answer.strip())
        q_tokens = _tokenize(safe_q)
        if not q_tokens:
            return
        q_vec = _embed_64(safe_q)
        q_token_set = set(q_tokens)

        with self._lock:
            best_idx = -1
            best_score = 0.0
            for idx, entry in enumerate(self.entries):
                score = self._score_pair(q_token_set, q_vec, entry)
                if score > best_score:
                    best_score = score
                    best_idx = idx

            now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

            if best_idx >= 0 and best_score >= 0.85:
                self.entries[best_idx]["answer"] = safe_a
                self.entries[best_idx]["model_used"] = model_used
                self.entries[best_idx]["updated_at"] = now_iso
                self.entries[best_idx]["hits"] = self.entries[best_idx].get("hits", 1) + 1
                if biomarkers:
                    self.entries[best_idx]["biomarkers"] = biomarkers[:10]
            else:
                new_entry = {
                    "id": f"kb_{int(time.time() * 1000)}",
                    "question": safe_q,
                    "answer": safe_a,
                    "tokens": sorted(list(q_token_set)),
                    "vec": q_vec,
                    "model_used": model_used,
                    "biomarkers": (biomarkers or [])[:10],
                    "hits": 1,
                    "created_at": now_iso,
                    "updated_at": now_iso,
                }
                self.entries.insert(0, new_entry)
                if len(self.entries) > MAX_ENTRIES:
                    self.entries = self.entries[:MAX_ENTRIES]

            self._save()

    def search(
        self,
        question: str,
        top_k: int = 2,
        min_score: float = 0.35,
    ) -> List[Dict[str, Any]]:
        """Finds the best matching learned predictions for a query."""
        q_tokens = set(_tokenize(question))
        if not q_tokens:
            return []
        q_vec = _embed_64(question)

        with self._lock:
            scored = []
            for entry in self.entries:
                score = self._score_pair(q_tokens, q_vec, entry)
                if score >= min_score:
                    scored.append({**entry, "score": score})

        scored.sort(key=lambda x: (x["score"], x.get("hits", 1)), reverse=True)
        return scored[:top_k]

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            models = sorted(list({e.get("model_used", "Unknown") for e in self.entries}))
            return {
                "total_learned": len(self.entries),
                "models_contributed": models,
                "last_updated": self.entries[0].get("updated_at") if self.entries else None,
            }


learned_kb = LearnedKnowledgeStore()
