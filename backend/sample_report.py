"""
CarePulse AI - Sample Clinical Medical Report Generator
Module: sample_report.py

Generates realistic lab reports with intentional PII (to test privacy anonymization)
and abnormal clinical biomarkers (to test RAG and alert ribbons).
"""

import os

SAMPLE_REPORT_TEXT = """METROPOLIS CENTRAL DIAGNOSTIC & PATHOLOGY LABS
Accreditation: NABL & ISO 15189 Certified Healthcare Facility
Branch: Ring Road Centre, Surat, Gujarat - 395002

================================================================================
PATIENT CONFIDENTIAL DEMOGRAPHICS (PROTECTED HEALTH INFORMATION - PHI)
================================================================================
Patient Name     : Rajesh K. Sharma
Age / Gender     : 48 Yrs / Male
Date of Birth    : 18/06/1976
Phone Number     : +91 98251 84729
Email Address    : rajesh.sharma1976@gmail.com
Residential Addr : 504, Silver Crest Towers, Adajan Hazira Road, Surat, Gujarat 395009
Patient ID / MRN : MED-SRT-894210
Referring Doctor : Dr. Arvind Mehta, MD (Internal Medicine)
Date of Collection: 02/09/2026 07:30 AM
Date of Report   : 02/09/2026 04:15 PM

================================================================================
COMPREHENSIVE METABOLIC & BIOCHEMISTRY PROFILE
================================================================================
Test Description                 Observed Value   Units      Biological Reference Interval
--------------------------------------------------------------------------------
1. Fasting Blood Glucose (FBS)   142.5            mg/dL      70.0 - 99.0     [ALERT: HIGH]
   Method: Hexokinase / Enzymatic
   Clinical Note: Values between 100-125 indicate prediabetes; >= 126 suggests diabetes.

2. Glycated Hemoglobin (HbA1c)   7.4              %          4.0 - 5.6       [ALERT: HIGH]
   Method: HPLC
   Estimated Average Glucose     166              mg/dL

3. Total Hemoglobin (Hb)         10.5             g/dL       13.0 - 17.0     [ALERT: LOW]
   Method: Photometric Cyanmethemoglobin
   Clinical Note: Suggests mild microcytic hypochromic anemia. Recommend Ferritin study.

4. White Blood Cell Count (WBC)  7800             /cumm      4000 - 11000    [NORMAL]
   Method: Automated 5-Part Cell Counter

5. Platelet Count                2.4              lakhs/cumm 1.5 - 4.5       [NORMAL]

================================================================================
LIPID PROFILE (CARDIOVASCULAR RISK PANEL)
================================================================================
Test Description                 Observed Value   Units      Biological Reference Interval
--------------------------------------------------------------------------------
6. Total Cholesterol             238.0            mg/dL      125.0 - 200.0   [ALERT: HIGH]
7. Serum Triglycerides           192.0            mg/dL      50.0 - 150.0    [ALERT: HIGH]
8. LDL (Bad Cholesterol)         148.0            mg/dL      50.0 - 100.0    [ALERT: HIGH]
9. HDL (Good Cholesterol)        36.0             mg/dL      40.0 - 80.0     [ALERT: LOW]

================================================================================
RENAL (KIDNEY) FUNCTION TESTS
================================================================================
Test Description                 Observed Value   Units      Biological Reference Interval
--------------------------------------------------------------------------------
10. Serum Creatinine             0.95             mg/dL      0.6 - 1.2       [NORMAL]
11. Blood Urea Nitrogen (BUN)    14.0             mg/dL      7.0 - 20.0      [NORMAL]
12. Serum Uric Acid              5.8              mg/dL      3.5 - 7.2       [NORMAL]

================================================================================
PATHOLOGIST REMARKS & RECOMMENDATIONS
================================================================================
Impression:
1. Significant dysglycemia with elevated Fasting Blood Glucose (142.5 mg/dL) and HbA1c (7.4%), 
   consistent with Type 2 Diabetes Mellitus.
2. Atherogenic lipid profile with elevated Total Cholesterol (238 mg/dL), LDL (148 mg/dL), 
   and sub-optimal protective HDL (36 mg/dL).
3. Mild anemia noted with Hemoglobin at 10.5 g/dL.
4. Renal filtration parameters are within healthy normal baseline limits.

Attending Pathologist: Dr. Sunita Kulkarni, MBBS, MD (Pathology)
End of Diagnostic Report.
"""


def create_sample_pdf(output_path: str) -> str:
    """
    Creates a valid standard PDF document containing the sample lab report
    without requiring third-party heavy C libraries.
    """
    # Simple direct PDF generator
    lines = SAMPLE_REPORT_TEXT.strip().split("\n")
    
    # Escape parentheses and backslashes for PDF text stream
    def escape_pdf(text: str) -> str:
        return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    pdf_content = []
    y = 750
    for line in lines:
        if y < 40:
            break
        escaped = escape_pdf(line[:90])
        pdf_content.append(f"BT /F1 9 Tf 40 {y} Td ({escaped}) Tj ET")
        y -= 13

    stream_data = "\n".join(pdf_content)
    stream_len = len(stream_data)

    pdf_template = f"""%PDF-1.4
1 0 obj
<< /Type /Catalog /Pages 2 0 R >>
endobj
2 0 obj
<< /Type /Pages /Kids [3 0 R] /Count 1 >>
endobj
3 0 obj
<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>
endobj
4 0 obj
<< /Length {stream_len} >>
stream
{stream_data}
endstream
endobj
5 0 obj
<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>
endobj
xref
0 6
0000000000 65535 f 
0000000009 00000 n 
0000000058 00000 n 
0000000115 00000 n 
0000000242 00000 n 
000000{str(242 + stream_len + 55).zfill(4)} 00000 n 
trailer
<< /Size 6 /Root 1 0 R >>
startxref
{str(242 + stream_len + 120)}
%%EOF"""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(pdf_template.encode("latin-1"))

    return output_path


if __name__ == "__main__":
    pdf_path = os.path.join(os.path.dirname(__file__), "sample_patient_lab_report.pdf")
    create_sample_pdf(pdf_path)
    print(f"Generated sample PDF at: {pdf_path}")
