"""
CarePulse AI - Curated Clinical Medical Dataset
Module: medical_dataset.py

Provides a rich, doctor-structured baseline dataset of common conditions,
biomarker interpretations, medications, home care, tests, and red flags
so CarePulse Local (Model #3) delivers strong, accurate predictions offline
from day one while continuing to learn from new consultations.
"""

CLINICAL_DATASET = [
    {
        "id": "ds_fever_viral",
        "question": "High fever, chills, shivering, and body pain or viral infection",
        "answer": (
            "### 👨‍⚕️ Clinical Assessment & Explanation\n"
            "- **Root Cause:** Fever with chills and body aches typically indicates your immune system is actively fighting a viral or bacterial infection (such as seasonal influenza, viral fever, or dengue). Your brain's thermostat raises body temperature to slow down pathogen replication, while immune cytokines cause muscle soreness.\n\n"
            "### 💊 Recommended Supportive Prescription & Medication Regimen\n"
            "- **Paracetamol 650 mg (Acetaminophen):** 1 tablet every 6–8 hours as needed for fever > 100°F or body pain (Max 3–4 tablets in 24 hours). **Timing:** After meals. **Duration:** 3–5 days.\n"
            "- **Oral Rehydration Salts (ORS):** 1 sachet dissolved in 1 liter of clean water, sipped throughout the day to replace fever-induced fluid loss.\n"
            "- **Crucial Precautions:** Avoid self-medicating with NSAIDs (Ibuprofen, Diclofenac, Aspirin) until dengue or platelet drop is ruled out. Avoid Paracetamol if you have severe liver disease.\n\n"
            "### ✅ What TO DO (Essential Home Care & Lifestyle)\n"
            "- Drink 2.5–3 liters of fluids daily (water, ORS, coconut water, clear soups).\n"
            "- Use lukewarm water sponging on forehead and limbs if fever exceeds 102°F.\n"
            "- Rest in a well-ventilated room with light cotton clothing.\n\n"
            "### ❌ What NOT TO DO (Critical Mistakes to Avoid)\n"
            "- Do NOT take antibiotics without a doctor's prescription (ineffective against viral fevers).\n"
            "- Do NOT bundle up in heavy blankets while running a high fever.\n"
            "- Do NOT skip meals completely; eat light, easily digestible food (khichdi, porridge, bananas).\n\n"
            "### 🧪 Diagnostic Lab Tests to Ask Your Doctor For\n"
            "- **CBC (Complete Blood Count)** with platelet count (especially if fever lasts > 48 hours).\n"
            "- **Dengue NS1 / IgM**, **Malaria Antigen**, or **Widal / Typhoid** test if clinically indicated.\n\n"
            "### ⚠️ Red Flag Symptoms (When to Seek Urgent Hospital Care)\n"
            "- Fever above **103°F (39.4°C)** not responding to Paracetamol.\n"
            "- Severe headache, neck stiffness, confusion, persistent vomiting, skin rash, or breathing difficulty.\n\n"
            "### 📋 Targeted Questions to Ask Your Doctor\n"
            "- Could this fever be viral or bacterial, and do I need a CBC or Dengue test?\n"
            "- What warning signs mean I should return immediately?\n\n"
            "⚠️ Medical Disclaimer: CarePulse AI provides educational summaries. Consult a certified doctor for official medical advice."
        ),
    },
    {
        "id": "ds_cough_cold",
        "question": "Cough, cold, runny nose, nasal congestion, and sore throat",
        "answer": (
            "### 👨‍⚕️ Clinical Assessment & Explanation\n"
            "- **Root Cause:** Cough, nasal congestion, and sore throat are most commonly caused by an acute upper respiratory viral infection (common cold, pharyngitis, or seasonal flu) or allergic rhinitis. Inflammation of the throat and nasal lining triggers mucus production and the cough reflex.\n\n"
            "### 💊 Recommended Supportive Prescription & Medication Regimen\n"
            "- **Cetirizine 10 mg** (or **Levocetirizine 5 mg**): 1 tablet once daily at bedtime for sneezing and runny nose. **Duration:** 3–5 days. *(Note: May cause mild drowsiness.)*\n"
            "- **Paracetamol 500 mg:** 1 tablet twice daily after food if throat pain or mild fever is present.\n"
            "- **Saline Nasal Spray / Drops:** 2 sprays per nostril 2–3 times daily to clear nasal congestion safely.\n"
            "- **Dextromethorphan / Honey-based Cough Syrup** (for dry cough) or **Ambroxol / Guaifenesin** (for wet/mucus cough): 5–10 mL after meals as directed.\n\n"
            "### ✅ What TO DO (Essential Home Care & Lifestyle)\n"
            "- Gargle with warm salt water (1/2 tsp salt in a glass of warm water) 3 times a day.\n"
            "- Inhale plain steam for 10 minutes twice daily to loosen mucus.\n"
            "- Drink warm herbal tea, ginger-honey water, or warm broths.\n\n"
            "### ❌ What NOT TO DO (Critical Mistakes to Avoid)\n"
            "- Do NOT drink ice-cold beverages, eat fried/oily foods, or expose yourself to smoke/dust.\n"
            "- Do NOT overuse decongestant nasal sprays (like oxymetazoline) for more than 3–5 days.\n\n"
            "### 🧪 Diagnostic Lab Tests to Ask Your Doctor For\n"
            "- Usually none needed for mild colds; if persistent > 10 days: **CBC**, **Throat Swab**, or **Chest X-Ray**.\n\n"
            "### ⚠️ Red Flag Symptoms (When to Seek Urgent Hospital Care)\n"
            "- Shortness of breath, wheezing, chest pain, coughing up blood, or high fever > 102°F.\n\n"
            "### 📋 Targeted Questions to Ask Your Doctor\n"
            "- Is my cough dry or productive, and do I need a throat examination?\n"
            "- How many days should I wait before getting a chest check if the cough continues?\n\n"
            "⚠️ Medical Disclaimer: CarePulse AI provides educational summaries. Consult a certified doctor for official medical advice."
        ),
    },
    {
        "id": "ds_stomach_acidity",
        "question": "Stomach pain, acidity, gastritis, heartburn, bloating, nausea, and indigestion",
        "answer": (
            "### 👨‍⚕️ Clinical Assessment & Explanation\n"
            "- **Root Cause:** Upper abdominal burning, acidity, bloating, and nausea commonly result from **gastritis** or **acid reflux (GERD)**, where excess stomach acid irritates the stomach lining or flows back into the esophagus. Triggers include spicy/oily food, skipped meals, stress, or NSAID painkillers.\n\n"
            "### 💊 Recommended Supportive Prescription & Medication Regimen\n"
            "- **Pantoprazole 40 mg** (or **Omeprazole 20 mg**): 1 tablet once daily **30–45 minutes before breakfast** on an empty stomach. **Duration:** 5–7 days.\n"
            "- **Liquid Antacid (Sucralfate / Magaldrate + Simethicone):** 10–15 mL after meals and at bedtime for immediate heartburn and gas relief.\n"
            "- **Ondansetron 4 mg** (if persistent nausea/vomiting): 1 tablet before meals as advised by a physician.\n"
            "- **Precautions:** Avoid taking ibuprofen, diclofenac, or aspirin on an empty stomach.\n\n"
            "### ✅ What TO DO (Essential Home Care & Lifestyle)\n"
            "- Eat small, frequent, bland meals (boiled rice, curd, oats, bananas, toast).\n"
            "- Stay upright for at least **45–60 minutes after eating**; elevate your head slightly when sleeping.\n"
            "- Sip lukewarm water or ORS if experiencing nausea.\n\n"
            "### ❌ What NOT TO DO (Critical Mistakes to Avoid)\n"
            "- Do NOT eat spicy, deep-fried, citrus, caffeinated (coffee/tea), or carbonated drinks.\n"
            "- Do NOT lie down immediately after dinner.\n\n"
            "### 🧪 Diagnostic Lab Tests to Ask Your Doctor For\n"
            "- **H. pylori Stool Antigen / Breath Test**, **Liver Function Test (LFT)**, or **Abdominal Ultrasound** if pain recurs.\n\n"
            "### ⚠️ Red Flag Symptoms (When to Seek Urgent Hospital Care)\n"
            "- Severe sharp right-lower abdominal pain, black/tarry stools, vomiting blood, or chest pain radiating to the jaw/arm.\n\n"
            "### 📋 Targeted Questions to Ask Your Doctor\n"
            "- Could my symptoms be GERD, gastritis, or an H. pylori infection?\n"
            "- Should I get an ultrasound or blood panel if acidity returns after stopping antacids?\n\n"
            "⚠️ Medical Disclaimer: CarePulse AI provides educational summaries. Consult a certified doctor for official medical advice."
        ),
    },
    {
        "id": "ds_headache_migraine",
        "question": "Severe headache, migraine, throbbing head pain, sensitivity to light",
        "answer": (
            "### 👨‍⚕️ Clinical Assessment & Explanation\n"
            "- **Root Cause:** Headaches are most commonly **tension headaches** (tightness around the forehead/neck from stress, screen strain, or dehydration) or **migraines** (throbbing one-sided pain often accompanied by nausea or sensitivity to light and sound).\n\n"
            "### 💊 Recommended Supportive Prescription & Medication Regimen\n"
            "- **Paracetamol 650 mg:** 1 tablet at the onset of headache after food (repeat after 6–8 hours if needed).\n"
            "- **Naproxen 250–500 mg** (for migraine, if no stomach ulcer/kidney disease): 1 tablet after meals as advised by your doctor.\n"
            "- **Hydration + Electrolytes:** Drink 500 mL of water immediately, as mild dehydration is a leading headache trigger.\n\n"
            "### ✅ What TO DO (Essential Home Care & Lifestyle)\n"
            "- Rest in a quiet, dark room and apply a cool compress to your forehead.\n"
            "- Take a 15-minute break from phone and computer screens.\n"
            "- Maintain regular sleep and meal times.\n\n"
            "### ❌ What NOT TO DO (Critical Mistakes to Avoid)\n"
            "- Do NOT overuse painkillers more than 2–3 days per week (can cause rebound headaches).\n"
            "- Do NOT skip meals or stay dehydrated.\n\n"
            "### 🧪 Diagnostic Lab Tests to Ask Your Doctor For\n"
            "- **Blood Pressure Check**, **Vision/Eye Exam**, **CBC**, **Vitamin D / B12**, or **CT/MRI Brain** if red flags exist.\n\n"
            "### ⚠️ Red Flag Symptoms (When to Seek Urgent Hospital Care)\n"
            "- Sudden \"thunderclap\" worst-ever headache, fever with stiff neck, blurred vision, slurred speech, or weakness on one side.\n\n"
            "### 📋 Targeted Questions to Ask Your Doctor\n"
            "- Do my symptoms fit tension headache, migraine, or sinusitis?\n"
            "- Should I check my blood pressure and vitamin levels?\n\n"
            "⚠️ Medical Disclaimer: CarePulse AI provides educational summaries. Consult a certified doctor for official medical advice."
        ),
    },
    {
        "id": "ds_fatigue_weakness",
        "question": "Fatigue, tiredness, dizziness, body weakness, low energy, anemia, vitamin deficiency",
        "answer": (
            "### 👨‍⚕️ Clinical Assessment & Explanation\n"
            "- **Root Cause:** Persistent fatigue, dizziness, and weakness for several days commonly stem from **nutritional deficiencies** (Iron/Anemia, Vitamin B12, Vitamin D), **dehydration/electrolyte imbalance**, **thyroid imbalance**, or **blood sugar fluctuations**.\n\n"
            "### 💊 Recommended Supportive Prescription & Medication Regimen\n"
            "- **Electrolyte / ORS Solution:** 1–2 glasses daily to correct mild dehydration.\n"
            "- **Multivitamin with Methylcobalamin (B12 1500 mcg) & Vitamin D3:** Once daily after breakfast *(confirm exact deficiency via blood tests first)*.\n"
            "- **Iron + Folic Acid** *(only if Hemoglobin/Ferritin is confirmed low on CBC)*: Once daily with vitamin C/lemon water, away from tea/coffee.\n\n"
            "### ✅ What TO DO (Essential Home Care & Lifestyle)\n"
            "- Eat iron- and protein-rich foods (spinach, lentils, eggs, nuts, dates, citrus fruits).\n"
            "- Get 7–8 hours of quality sleep and 15 minutes of morning sunlight.\n"
            "- Stand up slowly from sitting or lying positions to avoid dizzy spells.\n\n"
            "### ❌ What NOT TO DO (Critical Mistakes to Avoid)\n"
            "- Do NOT rely on excess caffeine or energy drinks to mask fatigue.\n"
            "- Do NOT start high-dose iron supplements without confirming anemia on a blood test.\n\n"
            "### 🧪 Diagnostic Lab Tests to Ask Your Doctor For\n"
            "- **CBC (Hemoglobin)**, **Serum Ferritin**, **Vitamin B12**, **Vitamin D (25-OH)**, **TSH (Thyroid)**, and **Fasting Blood Glucose / HbA1c**.\n\n"
            "### ⚠️ Red Flag Symptoms (When to Seek Urgent Hospital Care)\n"
            "- Fainting, chest pain, shortness of breath at rest, severe spinning vertigo, or pale/yellowing skin.\n\n"
            "### 📋 Targeted Questions to Ask Your Doctor\n"
            "- Which blood panel (CBC, B12, Vitamin D, Thyroid) should I take first?\n"
            "- Could my weakness be related to blood sugar or blood pressure?\n\n"
            "⚠️ Medical Disclaimer: CarePulse AI provides educational summaries. Consult a certified doctor for official medical advice."
        ),
    },
    {
        "id": "ds_diabetes_hba1c",
        "question": "Diabetes, high blood sugar, fasting glucose, HbA1c, prediabetes, insulin resistance",
        "answer": (
            "### 👨‍⚕️ Clinical Assessment & Explanation\n"
            "- **Root Cause:** Elevated fasting blood sugar (**> 100 mg/dL** prediabetes, **>= 126 mg/dL** diabetes) and **HbA1c** (**5.7–6.4%** prediabetes, **>= 6.5%** diabetes) indicate reduced insulin sensitivity or insufficient insulin production, causing glucose to remain in the bloodstream instead of entering cells.\n\n"
            "### 🔬 Diagnostic Lab Data & Reference Ranges\n"
            "- **Fasting Blood Glucose:** Normal `70–99 mg/dL` | Prediabetes `100–125 mg/dL` | Diabetes `>= 126 mg/dL`\n"
            "- **HbA1c (3-month average):** Normal `< 5.7%` | Prediabetes `5.7–6.4%` | Diabetes `>= 6.5%`\n\n"
            "### 💊 Recommended Supportive Regimen (Doctor-Guided)\n"
            "- **Metformin 500 mg** (first-line prescription if diagnosed by your physician): Typically started once or twice daily **with or after meals** to reduce stomach upset.\n"
            "- **Precaution:** Never start or adjust diabetes medication on your own due to hypoglycemia (low sugar) risk.\n\n"
            "### ✅ What TO DO (Essential Home Care & Lifestyle)\n"
            "- Walk for **20–30 minutes after meals** to naturally lower post-meal glucose spikes.\n"
            "- Fill half your plate with non-starchy vegetables, pair carbs with protein/fiber (dal, paneer, eggs, nuts).\n"
            "- Monitor fasting and 2-hour post-meal glucose regularly.\n\n"
            "### ❌ What NOT TO DO (Critical Mistakes to Avoid)\n"
            "- Do NOT consume sugary drinks, fruit juices, white bread, sweets, or refined flour.\n"
            "- Do NOT skip meals if taking blood-sugar-lowering medication.\n\n"
            "### 🧪 Diagnostic Lab Tests to Ask Your Doctor For\n"
            "- **HbA1c** (every 3 months), **Fasting & Postprandial Glucose**, **Lipid Profile**, **Kidney Function (Creatinine + Urine Microalbumin)**, and annual **Retinal Eye Exam**.\n\n"
            "### ⚠️ Red Flag Symptoms (When to Seek Urgent Hospital Care)\n"
            "- Shakiness, sweating, confusion (hypoglycemia `< 70 mg/dL`), or extreme thirst, fruity breath, nausea, rapid breathing (DKA).\n\n"
            "### 📋 Targeted Questions to Ask Your Doctor\n"
            "- What is my target HbA1c goal, and can I manage this with lifestyle first or medication?\n"
            "- Should I check my kidney function and cholesterol alongside HbA1c?\n\n"
            "⚠️ Medical Disclaimer: CarePulse AI provides educational summaries. Consult a certified doctor for official medical advice."
        ),
    },
    {
        "id": "ds_hypertension_bp",
        "question": "High blood pressure, hypertension, BP reading, chest tightness, palpitations",
        "answer": (
            "### 👨‍⚕️ Clinical Assessment & Explanation\n"
            "- **Root Cause:** **Hypertension (High BP)** occurs when the force of blood pushing against artery walls stays elevated (`>= 130/80 mmHg`, or `>= 140/90 mmHg`). Often silent, it increases strain on the heart, brain, and kidneys over time.\n\n"
            "### 🔬 Blood Pressure Reference Categories\n"
            "- **Normal:** `< 120 / < 80 mmHg` | **Elevated:** `120–129 / < 80 mmHg` | **Stage 1:** `130–139 / 80–89 mmHg` | **Stage 2:** `>= 140 / >= 90 mmHg`\n\n"
            "### ✅ What TO DO (Essential Home Care & Lifestyle)\n"
            "- Reduce sodium/salt intake to **< 5 g (1 tsp) per day**.\n"
            "- Follow a DASH-style diet rich in potassium (bananas, spinach, legumes, low-fat dairy).\n"
            "- Practice 30 minutes of brisk walking daily and 10 minutes of deep breathing/stress reduction.\n"
            "- Measure BP seated after 5 minutes of rest, twice daily, and log readings.\n\n"
            "### ❌ What NOT TO DO (Critical Mistakes to Avoid)\n"
            "- Do NOT eat pickles, papad, processed/canned foods, or excess salty snacks.\n"
            "- Do NOT stop prescribed BP medicines abruptly even if readings normalize.\n\n"
            "### 🧪 Diagnostic Lab Tests to Ask Your Doctor For\n"
            "- **ECG**, **Lipid Profile**, **Kidney Function Test (KFT)**, **Serum Electrolytes**, and **Fasting Blood Sugar**.\n\n"
            "### ⚠️ Red Flag Symptoms (When to Seek Urgent Hospital Care)\n"
            "- BP **>= 180/120 mmHg**, severe chest pain, shortness of breath, sudden severe headache, vision loss, or numbness/weakness.\n\n"
            "### 📋 Targeted Questions to Ask Your Doctor\n"
            "- Based on my home BP log, do I need medication or a 4-week lifestyle trial?\n"
            "- Should we screen my cholesterol, kidneys, and ECG?\n\n"
            "⚠️ Medical Disclaimer: CarePulse AI provides educational summaries. Consult a certified doctor for official medical advice."
        ),
    },
    {
        "id": "ds_cholesterol_lipid",
        "question": "High cholesterol, LDL, HDL, triglycerides, lipid profile report",
        "answer": (
            "### 👨‍⚕️ Clinical Assessment & Explanation\n"
            "- **Root Cause:** Elevated **Total Cholesterol (`>= 200 mg/dL`)**, high **LDL (\"bad\" cholesterol, `>= 130 mg/dL`)**, or high **Triglycerides (`>= 150 mg/dL`)** can gradually form plaque in arteries, raising cardiovascular risk.\n\n"
            "### 🔬 Lipid Profile Optimal Targets\n"
            "- **Total Cholesterol:** `< 200 mg/dL` | **LDL:** `< 100 mg/dL` | **HDL (\"good\"):** `>= 40 mg/dL` (men) / `>= 50 mg/dL` (women) | **Triglycerides:** `< 150 mg/dL`\n\n"
            "### ✅ What TO DO (Essential Home Care & Lifestyle)\n"
            "- Eat soluble fiber daily (oats, flaxseeds, chia seeds, apples, beans) to bind and lower LDL.\n"
            "- Replace butter/ghee/fried oils with heart-healthy fats (olive oil, walnuts, almonds, fatty fish).\n"
            "- Exercise 150 minutes per week to boost protective HDL cholesterol.\n\n"
            "### ❌ What NOT TO DO (Critical Mistakes to Avoid)\n"
            "- Do NOT eat trans fats, bakery pastries, deep-fried snacks, or processed meats.\n"
            "- Do NOT ignore high triglycerides driven by excess sugar, white rice, and alcohol.\n\n"
            "### 🧪 Diagnostic Lab Tests to Ask Your Doctor For\n"
            "- Repeat **Fasting Lipid Profile** in 3 months, **HbA1c**, **TSH**, and **hs-CRP** if cardiovascular risk is elevated.\n\n"
            "### ⚠️ Red Flag Symptoms (When to Seek Urgent Hospital Care)\n"
            "- Chest pressure/tightness during exertion, pain radiating to left arm/jaw, or sudden shortness of breath.\n\n"
            "### 📋 Targeted Questions to Ask Your Doctor\n"
            "- What is my 10-year heart risk score, and can I lower LDL with diet/exercise first or do I need a statin?\n\n"
            "⚠️ Medical Disclaimer: CarePulse AI provides educational summaries. Consult a certified doctor for official medical advice."
        ),
    },
    {
        "id": "ds_diarrhea_dehydration",
        "question": "Diarrhea, loose motions, watery stool, food poisoning, dehydration, vomiting",
        "answer": (
            "### 👨‍⚕️ Clinical Assessment & Explanation\n"
            "- **Root Cause:** Acute diarrhea and vomiting usually result from viral or bacterial gastroenteritis (food poisoning / stomach bug). The main immediate risk is **dehydration and electrolyte loss**.\n\n"
            "### 💊 Recommended Supportive Prescription & Medication Regimen\n"
            "- **ORS (Oral Rehydration Salts):** Sip 200 mL after every loose stool to prevent dehydration.\n"
            "- **Zinc Sulfate 20 mg:** Once daily for 10–14 days (supports gut lining recovery).\n"
            "- **Probiotic Capsule / Sachet (Saccharomyces boulardii or Lactobacillus):** Twice daily to restore healthy gut flora.\n"
            "- **Precaution:** Avoid anti-diarrheal drugs like Loperamide if you have high fever or bloody stools.\n\n"
            "### ✅ What TO DO (Essential Home Care & Lifestyle)\n"
            "- Follow the BRAT-style bland diet: bananas, plain rice, curd/yogurt, toast, boiled potatoes, and clear soup.\n"
            "- Rest your digestive tract and take small, frequent sips of fluids.\n\n"
            "### ❌ What NOT TO DO (Critical Mistakes to Avoid)\n"
            "- Do NOT drink milk (temporary lactose sensitivity is common), coffee, alcohol, or sugary sodas.\n"
            "- Do NOT eat street food, spicy curries, or raw salads until fully recovered.\n\n"
            "### 🧪 Diagnostic Lab Tests to Ask Your Doctor For\n"
            "- **Stool Routine & Culture**, **Serum Electrolytes**, and **CBC** if symptoms last > 48 hours.\n\n"
            "### ⚠️ Red Flag Symptoms (When to Seek Urgent Hospital Care)\n"
            "- Blood or mucus in stool, high fever, inability to keep any liquids down, sunken eyes, or no urination for 6–8 hours.\n\n"
            "### 📋 Targeted Questions to Ask Your Doctor\n"
            "- Do I need IV fluids or stool testing if my loose motions persist beyond 2 days?\n\n"
            "⚠️ Medical Disclaimer: CarePulse AI provides educational summaries. Consult a certified doctor for official medical advice."
        ),
    },
    {
        "id": "ds_thyroid_tsh",
        "question": "Thyroid, high TSH, hypothyroidism, hyperthyroidism, weight gain, hair fall",
        "answer": (
            "### 👨‍⚕️ Clinical Assessment & Explanation\n"
            "- **Root Cause:** **Hypothyroidism** (high **TSH > 4.5 mIU/L**, low Free T4) slows metabolism—causing fatigue, weight gain, dry skin, hair fall, and cold sensitivity. **Hyperthyroidism** (low **TSH < 0.4 mIU/L**) speeds metabolism—causing weight loss, palpitations, and anxiety.\n\n"
            "### 💊 Recommended Supportive Regimen (Doctor-Guided)\n"
            "- **Levothyroxine** (for hypothyroidism, prescribed by your doctor): Taken **first thing in the morning on an empty stomach** with plain water, **45–60 minutes before breakfast/tea/coffee**.\n"
            "- **Precaution:** Keep calcium, iron, and antacids at least 4 hours apart from thyroid tablets.\n\n"
            "### ✅ What TO DO (Essential Home Care & Lifestyle)\n"
            "- Take thyroid medication at the exact same time every morning if prescribed.\n"
            "- Ensure adequate iodine (iodized salt), selenium (nuts/seeds), and regular exercise.\n\n"
            "### ❌ What NOT TO DO (Critical Mistakes to Avoid)\n"
            "- Do NOT change your thyroid dose or skip pills without repeating a TSH test.\n\n"
            "### 🧪 Diagnostic Lab Tests to Ask Your Doctor For\n"
            "- **TSH**, **Free T3**, **Free T4**, and **Anti-TPO Antibodies**.\n\n"
            "### ⚠️ Red Flag Symptoms (When to Seek Urgent Hospital Care)\n"
            "- Rapid irregular heartbeat, severe chest pain, neck swelling causing breathing/swallowing trouble, or extreme confusion.\n\n"
            "### 📋 Targeted Questions to Ask Your Doctor\n"
            "- Should we recheck TSH in 6–8 weeks to fine-tune my management?\n\n"
            "⚠️ Medical Disclaimer: CarePulse AI provides educational summaries. Consult a certified doctor for official medical advice."
        ),
    },
    {
        "id": "ds_back_joint_pain",
        "question": "Back pain, joint pain, knee pain, muscle sprain, neck stiffness, arthritis",
        "answer": (
            "### 👨‍⚕️ Clinical Assessment & Explanation\n"
            "- **Root Cause:** Acute back, neck, or joint pain usually stems from **muscle strain**, **poor posture**, **ligament sprain**, or **joint inflammation/arthritis**.\n\n"
            "### 💊 Recommended Supportive Prescription & Medication Regimen\n"
            "- **Topical Diclofenac Gel:** Apply gently over the painful area 2–3 times daily (safe local relief with minimal stomach irritation).\n"
            "- **Paracetamol 650 mg:** 1 tablet after meals every 8 hours if pain interferes with sleep.\n"
            "- **Precaution:** Avoid long-term oral NSAIDs if you have acidity, kidney issues, or hypertension.\n\n"
            "### ✅ What TO DO (Essential Home Care & Lifestyle)\n"
            "- Use an **ice pack** for the first 48 hours after a fresh injury/sprain, then switch to a **warm heating pad** for muscle stiffness.\n"
            "- Perform gentle stretching and maintain ergonomic sitting posture.\n\n"
            "### ❌ What NOT TO DO (Critical Mistakes to Avoid)\n"
            "- Do NOT lift heavy weights or twist your spine suddenly.\n"
            "- Do NOT stay on strict bed rest for > 1–2 days; gentle walking speeds recovery.\n\n"
            "### 🧪 Diagnostic Lab Tests to Ask Your Doctor For\n"
            "- **Vitamin D**, **Serum Calcium**, **Uric Acid**, **CRP/ESR**, or **X-Ray / MRI** if pain persists > 2 weeks.\n\n"
            "### ⚠️ Red Flag Symptoms (When to Seek Urgent Hospital Care)\n"
            "- Numbness or weakness in legs/arms, pain shooting down below the knee with foot drop, or loss of bladder/bowel control.\n\n"
            "### 📋 Targeted Questions to Ask Your Doctor\n"
            "- Would physiotherapy or a Vitamin D / X-ray check help identify the root cause?\n\n"
            "⚠️ Medical Disclaimer: CarePulse AI provides educational summaries. Consult a certified doctor for official medical advice."
        ),
    },
    {
        "id": "ds_skin_allergy",
        "question": "Skin rash, itching, hives, allergy, redness, allergic reaction",
        "answer": (
            "### 👨‍⚕️ Clinical Assessment & Explanation\n"
            "- **Root Cause:** Itchy rashes and hives (urticaria) usually occur when your immune system releases **histamine** in response to an allergen (food, medicine, insect bite, dust, or contact detergent/cosmetic).\n\n"
            "### 💊 Recommended Supportive Prescription & Medication Regimen\n"
            "- **Cetirizine 10 mg** (or **Fexofenadine 120 mg** for non-drowsy daytime relief): 1 tablet once daily for 3–5 days.\n"
            "- **Calamine Lotion:** Apply gently over itchy patches 2–3 times daily for cooling relief.\n\n"
            "### ✅ What TO DO (Essential Home Care & Lifestyle)\n"
            "- Apply a cool, damp cloth to soothe itching and wear loose cotton clothing.\n"
            "- Note any new foods, soaps, or medications started in the last 24–48 hours.\n\n"
            "### ❌ What NOT TO DO (Critical Mistakes to Avoid)\n"
            "- Do NOT scratch vigorously (can cause secondary skin infection).\n"
            "- Do NOT apply unprescribed strong steroid creams on the face or unknown rashes.\n\n"
            "### 🧪 Diagnostic Lab Tests to Ask Your Doctor For\n"
            "- **CBC (Eosinophil count)**, **Serum IgE**, or **Allergy Patch/Prick Test** if recurring.\n\n"
            "### ⚠️ Red Flag Symptoms (When to Seek Urgent Hospital Care)\n"
            "- Swelling of lips, tongue, or throat, wheezing, difficulty breathing, or dizziness (**anaphylaxis — call emergency services immediately!**).\n\n"
            "### 📋 Targeted Questions to Ask Your Doctor\n"
            "- Could this be contact dermatitis, urticaria, or a drug/food allergy?\n\n"
            "⚠️ Medical Disclaimer: CarePulse AI provides educational summaries. Consult a certified doctor for official medical advice."
        ),
    },
]
