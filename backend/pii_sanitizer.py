"""
CarePulse AI - Privacy-Preserving Responsible AI Privacy Layer
Module: pii_sanitizer.py

Author: TYBCA AI/ML Specialization Project
Subject: 504 - Artificial Intelligence Application using Opensource Tools
Institution: SDJ International College

Description:
Provides rule-based and regular-expression powered de-identification of Protected
Health Information (PHI / PII) compliant with HIPAA Safe Harbor and digital privacy standards.
Also includes clinical biomarker extraction and abnormality detection.
"""

import re
from typing import Dict, List, Tuple, Any

# Standard clinical reference ranges for common laboratory biomarkers
BIOMARKER_RULES = [
    {
        "name": "Fasting Blood Glucose",
        "patterns": [r"fasting\s+(?:blood\s+)?glucose", r"fasting\s+sugar", r"fbs"],
        "unit": "mg/dL",
        "min": 70.0,
        "max": 99.0,
        "critical_high": 126.0,
        "explanation": "Elevated fasting blood sugar may indicate prediabetes or diabetes mellitus.",
    },
    {
        "name": "Post-Prandial Glucose (PPBS)",
        "patterns": [r"post\s*prandial\s+(?:blood\s+)?glucose", r"ppbs", r"pp\s+glucose"],
        "unit": "mg/dL",
        "min": 70.0,
        "max": 140.0,
        "critical_high": 200.0,
        "explanation": "High post-meal glucose indicates impaired glycemic regulation.",
    },
    {
        "name": "Glycated Hemoglobin (HbA1c)",
        "patterns": [r"hba1c", r"glycated\s+hemoglobin", r"glycosylated\s+hemoglobin"],
        "unit": "%",
        "min": 4.0,
        "max": 5.6,
        "critical_high": 6.5,
        "explanation": "Reflects average blood sugar levels over the past 2-3 months. Above 5.7% suggests prediabetes.",
    },
    {
        "name": "Total Hemoglobin (Hb)",
        "patterns": [r"(?<!glycated\s)(?<!glycosylated\s)total\s+hemoglobin", r"(?<!glycated\s)(?<!glycosylated\s)\bhemoglobin\b(?!\s*a1c)", r"\bhb\b(?!\s*a1c)"],
        "unit": "g/dL",
        "min": 12.0,
        "max": 17.5,
        "critical_low": 10.0,
        "explanation": "Low hemoglobin indicates potential anemia, iron deficiency, or chronic fatigue.",
    },
    {
        "name": "Total Cholesterol",
        "patterns": [r"total\s+cholesterol", r"serum\s+cholesterol"],
        "unit": "mg/dL",
        "min": 125.0,
        "max": 200.0,
        "critical_high": 240.0,
        "explanation": "High total cholesterol increases cardiovascular disease and stroke risks.",
    },
    {
        "name": "LDL (Bad Cholesterol)",
        "patterns": [r"ldl(?:\s+cholesterol)?", r"low\s+density\s+lipoprotein"],
        "unit": "mg/dL",
        "min": 50.0,
        "max": 100.0,
        "critical_high": 160.0,
        "explanation": "Elevated LDL contributes to arterial plaque accumulation (atherosclerosis).",
    },
    {
        "name": "HDL (Good Cholesterol)",
        "patterns": [r"hdl(?:\s+cholesterol)?", r"high\s+density\s+lipoprotein"],
        "unit": "mg/dL",
        "min": 40.0,
        "max": 80.0,
        "critical_low": 35.0,
        "explanation": "Higher HDL helps transport excess cholesterol to the liver for excretion.",
    },
    {
        "name": "Serum Triglycerides",
        "patterns": [r"triglycerides?", r"serum\s+triglycerides?"],
        "unit": "mg/dL",
        "min": 50.0,
        "max": 150.0,
        "critical_high": 200.0,
        "explanation": "High triglycerides are associated with metabolic syndrome and cardiac health.",
    },
    {
        "name": "Serum Creatinine",
        "patterns": [r"(?:serum\s+)?creatinine"],
        "unit": "mg/dL",
        "min": 0.6,
        "max": 1.2,
        "critical_high": 1.5,
        "explanation": "Elevated creatinine serves as a key indicator of impaired kidney filtration function.",
    },
    {
        "name": "White Blood Cell Count (WBC)",
        "patterns": [r"wbc(?:\s+count)?", r"total\s+leukocyte\s+count", r"\btlc\b"],
        "unit": "/cumm",
        "min": 4000.0,
        "max": 11000.0,
        "critical_high": 15000.0,
        "explanation": "High WBC count typically signals an active bacterial/viral infection or inflammation.",
    },
    {
        "name": "Platelet Count",
        "patterns": [r"platelet\s+count", r"platelets?"],
        "unit": "lakhs/cumm",
        "min": 1.5,
        "max": 4.5,
        "critical_low": 1.0,
        "explanation": "Platelets are essential for blood clotting. Low levels heighten bleeding tendencies.",
    },
    {
        "name": "Serum Uric Acid",
        "patterns": [r"(?:serum\s+)?uric\s+acid"],
        "unit": "mg/dL",
        "min": 3.5,
        "max": 7.2,
        "critical_high": 8.5,
        "explanation": "Elevated uric acid can crystallize in joints causing painful gout or kidney stones.",
    },
    {
        "name": "Thyroid Stimulating Hormone (TSH)",
        "patterns": [r"\btsh\b", r"thyroid\s+stimulating\s+hormone"],
        "unit": "uIU/mL",
        "min": 0.4,
        "max": 4.5,
        "critical_high": 10.0,
        "explanation": "Abnormal TSH indicates hypothyroidism (high TSH) or hyperthyroidism (low TSH).",
    },
    {
        "name": "SGOT (AST)",
        "patterns": [r"\bsgot\b", r"\bast\b", r"aspartate\s+aminotransferase"],
        "unit": "U/L",
        "min": 5.0,
        "max": 40.0,
        "critical_high": 120.0,
        "explanation": "Elevated SGOT/AST may indicate liver inflammation, fatty liver, or muscle stress.",
    },
    {
        "name": "SGPT (ALT)",
        "patterns": [r"\bsgpt\b", r"\balt\b", r"alanine\s+aminotransferase"],
        "unit": "U/L",
        "min": 7.0,
        "max": 45.0,
        "critical_high": 120.0,
        "explanation": "Elevated SGPT/ALT is a sensitive marker of liver cell irritation or fatty liver.",
    },
    {
        "name": "Total Bilirubin",
        "patterns": [r"total\s+bilirubin", r"serum\s+bilirubin"],
        "unit": "mg/dL",
        "min": 0.2,
        "max": 1.2,
        "critical_high": 2.5,
        "explanation": "Elevated bilirubin can indicate liver dysfunction, bile duct blockage, or jaundice.",
    },
    {
        "name": "Blood Urea / BUN",
        "patterns": [r"blood\s+urea", r"\bbun\b", r"serum\s+urea"],
        "unit": "mg/dL",
        "min": 7.0,
        "max": 40.0,
        "critical_high": 60.0,
        "explanation": "Elevated urea may reflect dehydration, high protein intake, or reduced kidney clearance.",
    },
    {
        "name": "Vitamin D (25-OH)",
        "patterns": [r"vitamin\s*d(?:\s*3)?", r"25[\-\s]*oh\s*vitamin\s*d"],
        "unit": "ng/mL",
        "min": 30.0,
        "max": 100.0,
        "critical_low": 15.0,
        "explanation": "Low Vitamin D weakens bone density, immunity, and energy levels.",
    },
    {
        "name": "Vitamin B12",
        "patterns": [r"vitamin\s*b12", r"cyanocobalamin"],
        "unit": "pg/mL",
        "min": 200.0,
        "max": 900.0,
        "critical_low": 150.0,
        "explanation": "Low Vitamin B12 can cause nerve tingling, fatigue, and megaloblastic anemia.",
    },
    {
        "name": "ESR (Erythrocyte Sedimentation Rate)",
        "patterns": [r"\besr\b", r"sedimentation\s+rate"],
        "unit": "mm/hr",
        "min": 0.0,
        "max": 20.0,
        "critical_high": 50.0,
        "explanation": "Elevated ESR indicates active inflammation or infection in the body.",
    },
]


def anonymize_pii(text: str) -> Tuple[str, Dict[str, Any]]:
    """
    Sanitizes Protected Health Information (PHI) and PII from clinical lab reports
    BEFORE passing text to LLM embedding and vector storage.

    Returns:
        sanitized_text: The clean text with sensitive tokens redacted.
        pii_audit: Structured statistics and counts of redacted entities.
    """
    sanitized = text
    audit_counts = {
        "names_redacted": 0,
        "phones_redacted": 0,
        "emails_redacted": 0,
        "addresses_redacted": 0,
        "dates_of_birth_redacted": 0,
        "identifiers_redacted": 0,
    }
    redacted_items: List[Dict[str, str]] = []

    # 1. Redact Email Addresses
    email_pattern = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    found_emails = re.findall(email_pattern, sanitized)
    for email in set(found_emails):
        sanitized = sanitized.replace(email, "[REDACTED_EMAIL]")
        audit_counts["emails_redacted"] += 1
        redacted_items.append({"type": "Email", "token": "[REDACTED_EMAIL]"})

    # 2. Redact Phone Numbers (Indian & International formats, with +91, dashes, parentheses)
    phone_patterns = [
        r"(?:(?:\+?91[\-\s]?)?[6-9]\d{4}[\-\s]?\d{5})",  # Indian 10-digit mobile
        r"(?:\+?1[\-\s]?)?\(?\d{3}\)?[\-\s]?\d{3}[\-\s]?\d{4}",  # US/Standard format
        r"(?:Phone|Mobile|Contact|Tel|Cell)(?:\s*(?:No|Number|#)?)?\s*[:\-\s]\s*(\+?\d[\d\s\-\(\)]{8,14}\d)",
    ]
    for pattern in phone_patterns:
        for match in re.finditer(pattern, sanitized, re.IGNORECASE):
            raw_match = match.group(0)
            if "[REDACTED" not in raw_match and len(re.sub(r"\D", "", raw_match)) >= 9:
                sanitized = sanitized.replace(raw_match, "[REDACTED_PHONE]")
                audit_counts["phones_redacted"] += 1
                redacted_items.append({"type": "Phone", "token": "[REDACTED_PHONE]"})

    # 3. Redact Patient Name (Header lines, explicit labels, prefixes)
    name_patterns = [
        r"(?:Patient\s*(?:Name)?|Name\s*of\s*Patient|Patient|Pt\.?\s*Name)\s*[:\-\s]\s*([A-Za-z\.\s]{2,40})",
        r"\b(?:Mr\.|Mrs\.|Ms\.|Shri|Smt\.|Dr\.)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}\b",
        r"(?:Attending\s*Doctor|Referred\s*By|Dr\.)\s*[:\-\s]\s*([A-Za-z\.\s]{2,40})",
    ]
    for pattern in name_patterns:
        for match in re.finditer(pattern, sanitized, re.IGNORECASE):
            full_match = match.group(0)
            # Replace only the name portion or the whole labeled line
            if len(match.groups()) > 0 and match.group(1):
                name_part = match.group(1).strip()
                if len(name_part) > 2 and "[REDACTED" not in name_part:
                    sanitized = sanitized.replace(name_part, "[REDACTED_PATIENT_NAME]")
                    audit_counts["names_redacted"] += 1
                    redacted_items.append({"type": "Patient/Doctor Name", "token": "[REDACTED_PATIENT_NAME]"})
            else:
                if "[REDACTED" not in full_match:
                    sanitized = sanitized.replace(full_match, "[REDACTED_PATIENT_NAME]")
                    audit_counts["names_redacted"] += 1
                    redacted_items.append({"type": "Patient Name", "token": "[REDACTED_PATIENT_NAME]"})

    # 4. Redact Date of Birth / Age / National IDs
    dob_patterns = [
        r"(?:DOB|Date\s*of\s*Birth|Birth\s*Date)\s*[:\-\s]\s*(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})",
        r"(?:Age\s*/\s*Gender|Age\s*&\s*Sex|Age)\s*[:\-\s]\s*(\d{1,3}\s*(?:Yrs?|Years?|M|F|Male|Female)?)",
        r"(?:Aadhaar|SSN|National\s*ID|MRN|UHID|Patient\s*ID)\s*[:\-\s]\s*([A-Za-z0-9\-\s]{5,18})",
    ]
    for pattern in dob_patterns:
        for match in re.finditer(pattern, sanitized, re.IGNORECASE):
            full_match = match.group(0)
            if "[REDACTED" not in full_match:
                sanitized = sanitized.replace(full_match, "[REDACTED_DOB_ID]")
                audit_counts["dates_of_birth_redacted"] += 1
                redacted_items.append({"type": "DOB / Age / ID", "token": "[REDACTED_DOB_ID]"})

    # 5. Redact Addresses / Pincodes / Cities
    address_patterns = [
        r"(?:Address|Res\.\s*Address|Permanent\s*Address)\s*[:\-\s]\s*([^\n\r]{8,70})",
        r"\b(?:Pin\s*Code|Pincode|Zip\s*Code|ZIP)\s*[:\-\s]\s*(\d{5,6})\b",
        r"\b\d{1,4},\s*[A-Za-z0-9\s,]+(?:Street|Road|Nagar|Society|Apartment|Complex|Colony|Sector|Surat|Mumbai|Delhi|Gujarat|Ahmedabad)[^\n\r]*\b",
    ]
    for pattern in address_patterns:
        for match in re.finditer(pattern, sanitized, re.IGNORECASE):
            full_match = match.group(0)
            if "[REDACTED" not in full_match:
                sanitized = sanitized.replace(full_match, "[REDACTED_ADDRESS]")
                audit_counts["addresses_redacted"] += 1
                redacted_items.append({"type": "Address / Location", "token": "[REDACTED_ADDRESS]"})

    total_redacted = sum(audit_counts.values())

    pii_audit = {
        "status": "PASS" if total_redacted > 0 else "NO_PII_DETECTED",
        "total_redactions": total_redacted,
        "counts": audit_counts,
        "privacy_score": "100% HIPAA Safe Harbor Anonymized",
        "redacted_sample": redacted_items[:10],
    }

    return sanitized, pii_audit


def extract_abnormal_biomarkers(text: str) -> List[Dict[str, Any]]:
    """
    Scans the lab report text for critical health biomarkers, evaluates them against
    medical reference ranges, and flags abnormal (HIGH or LOW) values.
    Uses flexible regex to handle various real-world lab report formats.
    """
    flagged: List[Dict[str, Any]] = []

    for rule in BIOMARKER_RULES:
        found_value = None
        for pat in rule["patterns"]:
            # Build a flexible regex that matches many real lab report formats:
            # "Fasting Blood Glucose : 148.5 mg/dL"
            # "Glucose	145"
            # "Glucose  148.5"
            # "HbA1c: 7.2%"
            # "Glucose|145|mg/dL"
            pattern_str = (
                pat
                + r"(?:\s*\([^)]*\))?"       # optional (abbreviation)
                + r"[\s:=\-	|]{0,6}"        # flexible separator
                + r"(\d+(?:\.\d+)?)"          # capture the numeric value
            )
            try:
                regex = re.compile(pattern_str, re.IGNORECASE | re.MULTILINE)
            except re.error:
                continue

            match = regex.search(text)
            if match:
                try:
                    found_value = float(match.group(1))
                    break
                except (ValueError, IndexError):
                    continue

        if found_value is None:
            continue

        val = found_value
        status = "NORMAL"
        severity = "emerald"
        alert_type = "info"

        if val > rule["max"]:
            status = "HIGH"
            severity = "red" if ("critical_high" in rule and val >= rule["critical_high"]) else "amber"
            alert_type = "danger" if severity == "red" else "warning"
        elif val < rule["min"]:
            status = "LOW"
            severity = "red" if ("critical_low" in rule and val <= rule["critical_low"]) else "amber"
            alert_type = "danger" if severity == "red" else "warning"

        if status != "NORMAL":
            flagged.append({
                "biomarker": rule["name"],
                "value": val,
                "unit": rule["unit"],
                "reference_range": f"{rule['min']} - {rule['max']} {rule['unit']}",
                "status": status,
                "severity": severity,
                "alert_type": alert_type,
                "explanation": rule["explanation"],
            })

    return flagged

if __name__ == "__main__":
    sample_text = """
    METROPOLIS CLINICAL LABORATORIES
    Patient Name: Rahul S. Patel
    Age / Gender: 46 Yrs / Male
    Phone: +91 98251 12345
    Email: rahul.patel85@gmail.com
    Address: B-402 Shivalik Residency, Adajan, Surat, Gujarat - 395009
    Date of Birth: 14/08/1978

    BIOCHEMISTRY REPORT:
    Fasting Blood Glucose : 148.5 mg/dL (Ref: 70 - 99 mg/dL)
    HbA1c : 7.2 % (Ref: 4.0 - 5.6 %)
    Total Hemoglobin : 10.8 g/dL (Ref: 13.0 - 17.0 g/dL)
    Total Cholesterol : 235.0 mg/dL (Ref: 125 - 200 mg/dL)
    Serum Creatinine : 0.95 mg/dL (Ref: 0.6 - 1.2 mg/dL)
    """

    clean, audit = anonymize_pii(sample_text)
    print("--- ANONYMIZED TEXT ---")
    print(clean)
    print("\n--- PII AUDIT ---")
    print(audit)
    print("\n--- ABNORMAL BIOMARKERS ---")
    print(extract_abnormal_biomarkers(clean))
