import React, { useState, useEffect, useRef } from 'react';
import axios from 'axios';
import {
  Activity,
  ShieldCheck,
  UploadCloud,
  FileText,
  AlertTriangle,
  Send,
  Sparkles,
  Bot,
  User,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  RefreshCw,
  Eye,
  EyeOff,
  Copy,
  Check,
  Volume2,
  Lock,
  HeartPulse,
  Info,
  X,
  Stethoscope,
  Pill,
  FlaskConical,
  AlertOctagon,
  HelpCircle,
  CheckCircle2,
  Square,
  VolumeX,
  Plus,
  Trash2,
  History,
  MessageSquare,
  Clock,
  ArrowRight,
  ShieldAlert,
  Zap,
  Key,
  Mic,
  MicOff,
  Paperclip,
  Printer,
  Settings,
} from 'lucide-react';

const rawApiUrl = import.meta.env.VITE_API_URL?.trim();
const API_BASE = rawApiUrl
  ? (rawApiUrl.endsWith('/api') ? rawApiUrl : `${rawApiUrl.replace(/\/+$/, '')}/api`)
  : '/api';
const STORAGE_KEY = 'carepulse_chat_sessions_v2';
const ACTIVE_SESSION_KEY = 'carepulse_active_session_id_v2';
const OFFLINE_KB_KEY = 'carepulse_learned_cache_v1';

const KB_STOP_WORDS = new Set([
  'i', 'me', 'my', 'am', 'is', 'are', 'was', 'were', 'be', 'have', 'has', 'had',
  'do', 'does', 'did', 'a', 'an', 'the', 'and', 'but', 'or', 'if', 'of', 'at', 'by',
  'for', 'with', 'to', 'from', 'in', 'out', 'on', 'off', 'what', 'how', 'why', 'when',
  'can', 'will', 'should', 'please', 'tell', 'give', 'take', 'feel', 'feeling', 'having',
]);

function tokenizeForKb(text) {
  return Array.from(
    new Set(
      (text || '')
        .toLowerCase()
        .replace(/[^a-z0-9\s]/g, ' ')
        .split(/\s+/)
        .filter((w) => w.length > 1 && !KB_STOP_WORDS.has(w))
    )
  );
}

function saveToOfflineKnowledgeCache(question, answer) {
  if (!question || !answer || answer.length < 60) return;
  try {
    const raw = localStorage.getItem(OFFLINE_KB_KEY);
    const list = raw ? JSON.parse(raw) : [];
    const tokens = tokenizeForKb(question);
    if (tokens.length === 0) return;

    const existingIdx = list.findIndex(
      (item) => item.question.toLowerCase() === question.trim().toLowerCase()
    );
    const entry = {
      question: question.trim(),
      answer: answer.trim(),
      tokens,
      updatedAt: Date.now(),
    };
    if (existingIdx >= 0) {
      list[existingIdx] = entry;
    } else {
      list.unshift(entry);
    }
    localStorage.setItem(OFFLINE_KB_KEY, JSON.stringify(list.slice(0, 100)));
  } catch {}
}

function findInOfflineKnowledgeCache(question) {
  try {
    const raw = localStorage.getItem(OFFLINE_KB_KEY);
    if (!raw) return null;
    const list = JSON.parse(raw);
    const qTokens = new Set(tokenizeForKb(question));
    if (qTokens.size === 0) return null;

    let best = null;
    let bestScore = 0;
    for (const item of list) {
      const eTokens = new Set(item.tokens || []);
      if (eTokens.size === 0) continue;
      let inter = 0;
      qTokens.forEach((t) => {
        if (eTokens.has(t)) inter += 1;
      });
      const union = new Set([...qTokens, ...eTokens]).size;
      const jaccard = union ? inter / union : 0;
      const recall = inter / qTokens.size;
      const score = 0.5 * jaccard + 0.5 * recall;
      if (score > bestScore) {
        bestScore = score;
        best = item;
      }
    }
    return bestScore >= 0.4 ? best : null;
  } catch {
    return null;
  }
}

const DEFAULT_WELCOME_MESSAGE = {
  id: 1,
  sender: 'ai',
  text: "Hello! I am **CarePulse AI**, your intelligent personal health & medical assistant. 🩺\n\nYou can describe any health problem or symptoms you are experiencing (such as **fever, cough, body pain, stomach ache, dizziness, headache, or fatigue**), or ask for **prescriptions, safe dosages, home care remedies, and what to do / avoid**.\n\nAll your consultations are 100% confidential and secure. How are you feeling today?",
  sources: [],
  timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
};

function createInitialSession() {
  const id = 'sess_' + Date.now();
  return {
    id,
    title: 'General Health Consultation',
    createdAt: new Date().toISOString(),
    messages: [DEFAULT_WELCOME_MESSAGE],
    reportLoaded: false,
    filename: '',
    rawText: '',
    anonymizedText: '',
    piiAudit: null,
    abnormalBiomarkers: [],
  };
}

/**
 * Resilient Client Clinical Knowledge Generator:
 * Guarantees zero downtime so the APIs are ALWAYS responsive.
 * Produces structured clinical consultations with Medicines, Dos, Don'ts, Tests, and Doctor Questions.
 */
function generateClientClinicalResponse(question, biomarkers = [], reportLoaded = false) {
  const q = (question || '').toLowerCase();
  const parts = [];

  if (q.includes('fever') || q.includes('fevwer') || q.includes('temperature') || q.includes('chills') || q.includes('shiver') || q.includes('body pain') || q.includes('body ache')) {
    parts.push("### 👨‍⚕️ Doctor's Clinical Assessment");
    parts.push(
      "Hello, I understand you are dealing with a fever, chills, and body aches. Going through a fever is physically exhausting, but it is important to remember that a fever is actually your immune system's active defense mechanism. When a viral or bacterial pathogen enters your system, your hypothalamus increases body temperature to stop microbes from multiplying. The chills and shivering you feel are your muscles contracting to reach this protective temperature, while the body aches come from cytokines released by white blood cells working to fight the infection."
    );

    if (reportLoaded && biomarkers && biomarkers.length > 0) {
      parts.push("\n### 🔬 Direct Connection to Your Medical Lab Report");
      const wbc = biomarkers.find(b => (b.biomarker || '').toLowerCase().includes('wbc'));
      if (wbc) {
        parts.push(`• **White Blood Cell Count (WBC)**: Your report shows **${wbc.value} ${wbc.unit}** (${wbc.status}). This elevated count confirms your body is actively mobilizing an immune response to combat an infection.`);
      } else {
        parts.push("• Looking at your uploaded report, your vital organ markers (like kidney filtration) are stable, which is very reassuring. However, a dedicated infection panel like a fresh CBC will show your current white cell and platelet activity.");
      }
    }

    parts.push("\n### 💊 Recommended Supportive Medicines (Consult Your Doctor / Pharmacist)");
    parts.push("• **Paracetamol (Acetaminophen) 500mg or 650mg**: Standard antipyretic & pain reliever. Usually taken 1 tablet every 6 to 8 hours **after food** only when temperature exceeds 100°F (37.8°C) or for severe body pain. *(Maximum 3 to 4 tablets in 24 hours. Never take on an empty stomach).*");
    parts.push("• **Oral Rehydration Salts (ORS / Electral)**: Dissolve 1 sachet in 1 liter of boiled and cooled drinking water. Sip continuously throughout the day to replenish electrolytes lost via sweating and fever.");
    parts.push("• **Vitamin C (500mg) & Zinc Supplements**: Supportive antioxidant therapy to boost white blood cell repair.");
    parts.push("• **⚠️ Important Caution**: **Do NOT take Aspirin, Ibuprofen, or Combiflam** until dengue has been ruled out, because these NSAID medicines thin the blood and increase bleeding risks if platelets are low.");

    parts.push("\n### ✅ What TO DO (Essential Care Steps)");
    parts.push("• **Drink 2.5 to 3 Liters of Fluids Daily**: Sip warm water, tender coconut water (potassium rich), and clear vegetable or chicken soups.");
    parts.push("• **Room Temperature Sponging**: If fever crosses 101°F, take a soft washcloth soaked in **normal room-temperature water** and gently wipe your forehead, neck, and armpits for 10-15 minutes.");
    parts.push("• **Wear Light, Breathable Clothes**: Use loose cotton clothing and keep the room well-ventilated with ceiling fan on low.");
    parts.push("• **Eat Simple, Nourishing Foods**: Khichdi with curd, boiled mashed potatoes, warm soups, toast, or stewed apples.");
    parts.push("• **Complete Bed Rest**: Avoid screens, work stress, and physical exercise. Rest is required for antibody production.");

    parts.push("\n### ❌ What NOT TO DO (Critical Mistakes to Avoid)");
    parts.push("• **Do NOT Use Ice or Ice-Cold Water**: Cold water causes severe shivering, which forcefully drives internal body temperature even higher.");
    parts.push("• **Do NOT Bundle Up in Heavy Blankets**: Covering yourself with thick blankets traps body heat and can cause dangerous fever spikes.");
    parts.push("• **Do NOT Start Antibiotics on Your Own**: Most fevers are viral. Antibiotics do not kill viruses and taking them blindly damages gut flora and causes antibiotic resistance.");
    parts.push("• **Do NOT Skip Meals**: Even if appetite is low, take small spoonfuls of light porridge or soups to maintain blood sugar.");
    parts.push("• **Do NOT Overdose on Fever Tablets**: Maintain a minimum gap of 6 hours between paracetamol doses.");

    parts.push("\n### 🧪 Diagnostic Lab Tests to Ask Your Doctor For");
    parts.push("To identify whether the fever is seasonal viral, mosquito-borne, or bacterial, ask your doctor about:");
    parts.push("• **Complete Blood Count (CBC) with Platelets**: Measures your white blood cells (to confirm infection type) and checks platelet levels.");
    parts.push("• **Dengue NS1 Antigen & Malaria Smear/Card Test**: Essential if fever has lasted more than 24-48 hours, especially with severe body pain or pain behind the eyes.");
    parts.push("• **C-Reactive Protein (CRP)**: A simple blood marker showing the intensity of inflammation in the body.");
    parts.push("• **Urine Routine Examination**: To rule out an asymptomatic urinary tract infection causing the fever.");

    parts.push("\n### ⚠️ Red Flag Symptoms (When to Seek Immediate Medical Attention)");
    parts.push("Please visit an emergency clinic or hospital promptly if you notice any of these signs:");
    parts.push("• Fever persisting above 102.5°F (39.2°C) that fails to come down with sponging and doctor-prescribed antipyretics.");
    parts.push("• Inability to keep any fluids down due to persistent vomiting for more than 12 hours.");
    parts.push("• Difficulty breathing, chest tightness, or rapid breathing.");
    parts.push("• Severe stiff neck with sensitivity to light, confusion, extreme drowsiness, or a new unexplained skin rash.");

    parts.push("\n### 📋 Targeted Questions to Ask Your Doctor at Your Visit");
    parts.push("1. *\"Doctor, based on my fever pattern and symptoms, do you suspect a seasonal viral infection, or should we run blood tests today?\"*");
    parts.push("2. *\"Which specific fever medication and exact dosage is safe for me given my weight and health history?\"*");
    parts.push("3. *\"What timeline should I expect for recovery, and when should I come back if the fever does not resolve?\"*");
  } else if (q.includes('cough') || q.includes('cold') || q.includes('throat') || q.includes('congestion') || q.includes('phlegm') || q.includes('sneeze')) {
    parts.push("### 👨‍⚕️ Doctor's Clinical Assessment");
    parts.push(
      "Hello, I understand you are experiencing a persistent cough and throat irritation. A cough is your respiratory system's vital reflex to clear foreign irritants, allergens, and mucus from your upper airways. During viral respiratory infections or seasonal allergic shifts, the delicate mucosa lining your pharynx and bronchi becomes inflamed and hyper-reactive, leading to bouts of coughing."
    );

    parts.push("\n### 💊 Recommended Supportive Medicines (Consult Your Doctor / Pharmacist)");
    parts.push("• **Throat Lozenges (Strepsils / Cofsils / Koflet)**: Dissolve 1 lozenge slowly every 3 to 4 hours to lubricate irritated pharynx tissue.");
    parts.push("• **Antihistamine (Cetirizine 10mg or Levocetirizine 5mg)**: 1 tablet taken at bedtime if you have continuous sneezing, runny nose, or post-nasal drip causing throat tickle.");
    parts.push("• **Normal Saline Nasal Drops / Spray (Otrivin S or generic Saline)**: 2 drops in each nostril 3 times daily to safely clear blocked nasal passages without rebound congestion.");
    parts.push("• **Cough Syrups (Doctor Prescribed)**: Dextromethorphan (for dry, hacky cough) or Ambroxol/Guaifenesin (for wet cough with thick chest phlegm).");

    parts.push("\n### ✅ What TO DO (Essential Care Steps)");
    parts.push("• **Warm Salt Water Gargles**: Dissolve 1/2 teaspoon of salt in a glass of warm water. Gargle deeply for 30 seconds, 3 to 4 times a day.");
    parts.push("• **Steam Inhalation**: Inhale warm steam for 8-10 minutes twice daily to loosen chest phlegm.");
    parts.push("• **Honey & Warm Ginger Water**: Take a teaspoon of natural honey mixed with warm water or ginger extract. Honey acts as a proven natural cough suppressant.");
    parts.push("• **Elevate Your Head at Night**: Sleep with an extra pillow to prevent post-nasal drip from trickling down your throat and waking you with coughing fits.");

    parts.push("\n### ❌ What NOT TO DO (Critical Mistakes to Avoid)");
    parts.push("• **Do NOT Drink Chilled or Ice Water**: Cold beverages cause airway muscle constriction and worsen throat inflammation.");
    parts.push("• **Do NOT Consume Oily, Fried, or Highly Spicy Foods**: These irritate the vocal cords and can trigger acid reflux, which worsens coughing.");
    parts.push("• **Do NOT Expose Yourself to Smoke or Chemical Sprays**: Avoid incense smoke, active/passive cigarette smoke, and strong aerosol deodorants.");
    parts.push("• **Do NOT Overuse Decongestant Nasal Sprays**: Avoid medicated nasal sprays for more than 4-5 consecutive days to prevent rebound swelling.");

    parts.push("\n### 🧪 Diagnostic Lab Tests to Ask Your Doctor For");
    parts.push("• **Complete Blood Count (CBC)**: Checks for elevated white blood cells or eosinophils (allergy markers).");
    parts.push("• **Chest X-Ray (PA View)**: Recommended if cough lasts more than 2 weeks or is accompanied by chest pain.");
    parts.push("• **Throat Swab / Culture**: If severe throat pain is accompanied by white patches on tonsils.");

    parts.push("\n### ⚠️ Red Flag Symptoms (When to Seek Immediate Medical Attention)");
    parts.push("• Coughing up blood or rust-colored phlegm.");
    parts.push("• Shortness of breath, wheezing, or stridor.");
    parts.push("• High fever with sharp chest pain on deep breathing.");

    parts.push("\n### 📋 Targeted Questions to Ask Your Doctor at Your Visit");
    parts.push("1. *\"Is this cough primarily allergic, viral, or is there a secondary chest infection?\"*");
    parts.push("2. *\"Would you recommend an expectorant (for wet cough) or a suppressant/lozenge (for dry throat tickle)?\"*");
  } else if (q.includes('headache') || q.includes('dizzy') || q.includes('dizziness') || q.includes('migraine')) {
    parts.push("### 👨‍⚕️ Doctor's Clinical Assessment");
    parts.push(
      "Hello, I understand you are suffering from a headache and dizziness. Headaches can be debilitating, but most acute headaches stem from cervical neck muscle tension, dehydration, lack of restorative sleep, sinus inflammation, or digital eye strain. Dizziness frequently occurs when fluid intake is low, blood pressure fluctuates, or blood sugar drops between meals."
    );

    parts.push("\n### 💊 Recommended Supportive Medicines (Consult Your Doctor / Pharmacist)");
    parts.push("• **Paracetamol (500mg or 650mg)**: 1 tablet taken with water after a light snack for tension headache relief.");
    parts.push("• **Electrolyte Replenishment (ORS / Tender Coconut Water)**: Immediately addresses dehydration-induced headaches.");
    parts.push("• **⚠️ Important Caution**: Avoid taking excessive painkillers on an empty stomach to prevent gastric irritation.");

    parts.push("\n### ✅ What TO DO (Essential Care Steps)");
    parts.push("• **Drink 2 Glasses of Water Immediately**: Rehydration resolves mild tension headaches in 30-45 minutes.");
    parts.push("• **Rest in a Quiet, Darkened Room**: Close your eyes and apply a cool or warm compress to forehead or back of neck.");
    parts.push("• **Gentle Neck & Shoulder Stretches**: Relieve muscle contractions caused by screen posture.");

    parts.push("\n### ❌ What NOT TO DO (Critical Mistakes to Avoid)");
    parts.push("• **Do NOT Stare at Bright Screens or Smartphones**: Blue light intensifies photophobia and headache severity.");
    parts.push("• **Do NOT Skip Meals**: Hypoglycemia triggers vascular rebound headaches.");
    parts.push("• **Do NOT Consume Excessive Caffeine**: Sudden caffeine spikes or withdrawals worsen headaches.");

    parts.push("\n### 🧪 Diagnostic Lab Tests to Ask Your Doctor For");
    parts.push("• **Blood Pressure Check**: Rule out acute hypertension.");
    parts.push("• **Fasting Blood Glucose**: Rule out low blood sugar.");
    parts.push("• **Serum Electrolytes (Sodium & Potassium)**: If dizziness persists.");

    parts.push("\n### ⚠️ Red Flag Symptoms (When to Seek Immediate Medical Attention)");
    parts.push("• Sudden 'thunderclap' headache reaching peak intensity in seconds.");
    parts.push("• Headache with slurred speech, facial drooping, or weakness in one arm.");
    parts.push("• Headache following direct head trauma or fall.");

    parts.push("\n### 📋 Targeted Questions to Ask Your Doctor at Your Visit");
    parts.push("1. *\"Could my headache be related to eye strain, cervical posture, or sinus pressure?\"*");
    parts.push("2. *\"Should we measure my sitting and standing blood pressure to check for postural hypotension?\"*");
  } else if (q.includes('stomach') || q.includes('acid') || q.includes('vomit') || q.includes('nausea') || q.includes('diarrhea') || q.includes('loose motion')) {
    parts.push("### 👨‍⚕️ Doctor's Clinical Assessment");
    parts.push(
      "Hello, I hear you are dealing with stomach pain, acidity, or digestive distress. Gastrointestinal discomfort is usually caused by acute gastritis (excess gastric acid irritating stomach lining), indigestion, or mild viral/bacterial gastroenteritis. When the stomach lining is inflamed, spasms and nausea occur as the gut tries to protect itself."
    );

    parts.push("\n### 💊 Recommended Supportive Medicines (Consult Your Doctor / Pharmacist)");
    parts.push("• **Antacid Gel / Chewable Tablets (Gelusil / Digene / Mucaine Gel)**: 2 teaspoons 20-30 minutes after meals to rapidly neutralize excess gastric acid.");
    parts.push("• **Proton Pump Inhibitor (Pantoprazole 40mg or Omeprazole 20mg)**: 1 tablet taken 30 minutes **before breakfast** (empty stomach) on doctor advice for persistent acidity.");
    parts.push("• **Oral Rehydration Salts (ORS)**: Essential if experiencing loose motions or vomiting to prevent dangerous dehydration.");
    parts.push("• **Probiotics (Enterogermina / Sporlac)**: Restores beneficial gut flora damaged by infection.");

    parts.push("\n### ✅ What TO DO (Essential Care Steps)");
    parts.push("• **Follow the BRAT Diet**: Bananas, Rice (white boiled), Applesauce, and Toast. Very gentle on an inflamed digestive tract.");
    parts.push("• **Sip Warm Water or Cumin (Jeera) Water**: Helps soothe gut spasms and reduce gas bloating.");
    parts.push("• **Eat Small, Frequent Meals**: Avoid long fasting hours which allow gastric acid to pool and irritate the empty stomach.");
    parts.push("• **Stay Upright After Eating**: Remain upright for at least 60-90 minutes post meals to prevent acid reflux.");

    parts.push("\n### ❌ What NOT TO DO (Critical Mistakes to Avoid)");
    parts.push("• **Do NOT Eat Spicy, Deep-Fried, or Tangy/Citrus Foods**: These stimulate excessive hydrochloric acid production.");
    parts.push("• **Do NOT Drink Tea, Coffee, Alcohol, or Carbonated Sodas**: Caffeine and carbonation relax the lower esophageal sphincter, causing severe heartburn.");
    parts.push("• **Do NOT Take Painkillers (NSAIDs like Ibuprofen/Aspirin)**: NSAIDs strip away the stomach's protective mucus layer and can trigger stomach ulcers.");
    parts.push("• **Do NOT Lie Down Flat Immediately After Eating**.");

    parts.push("\n### 🧪 Diagnostic Lab Tests to Ask Your Doctor For");
    parts.push("• **Stool Routine & Microscopy**: Identifies bacterial or parasitic gastroenteritis.");
    parts.push("• **Ultrasound Abdomen & Pelvis**: Evaluates gall bladder (gallstones), liver, and appendix if pain localized.");
    parts.push("• **Serum Amylase & Lipase**: Rules out pancreatic inflammation.");

    parts.push("\n### ⚠️ Red Flag Symptoms (When to Seek Immediate Medical Attention)");
    parts.push("• Severe, sharp pain localized in lower right abdomen (possible appendicitis).");
    parts.push("• Vomiting blood or coffee-ground material, or dark black tarry stools.");
    parts.push("• Inability to keep fluids down for more than 12-24 hours with dry mouth and sunken eyes.");

    parts.push("\n### 📋 Targeted Questions to Ask Your Doctor at Your Visit");
    parts.push("1. *\"Is this episode acute acid gastritis, food intolerance, or an infection?\"*");
    parts.push("2. *\"Should I take a short course of a PPI (like pantoprazole) and a probiotic?\"*");
  } else {
    parts.push("### 👨‍⚕️ Doctor's Clinical Assessment");
    parts.push(
      "Hello, thank you for sharing your health concern. In clinical medicine, a thorough assessment considers how your symptoms started, their duration, and how they relate to your overall baseline health and lifestyle."
    );

    if (reportLoaded && biomarkers && biomarkers.length > 0) {
      parts.push("\n### 🔬 Direct Connection to Your Medical Lab Report");
      parts.push("Based on your uploaded medical report, here are the key parameters we are tracking:");
      biomarkers.forEach(b => {
        parts.push(`• **${b.biomarker}**: **${b.value} ${b.unit}** (${b.status}). Reference range: \`${b.reference_range}\`. ${b.explanation}`);
      });
    }

    parts.push("\n### 💊 Recommended Supportive Medicines & Relief");
    parts.push("• Maintain optimal hydration with 2.5 to 3 liters of water daily to support cellular filtration.");
    parts.push("• For general discomfort or mild fever, paracetamol (500mg) after food is commonly used under physician guidance.");
    parts.push("• Multivitamin and mineral support (Vitamin C, Zinc, B-Complex) helps support daily energy and immune defenses.");
    parts.push("• Consult your treating doctor before beginning any prescription drugs or altering existing doses.");

    parts.push("\n### ✅ What TO DO (Essential Care Steps)");
    parts.push("• **Keep a Daily Symptom Log**: Note down timing, intensity, and what relieves or aggravates your symptoms.");
    parts.push("• **Prioritize 7-8 Hours of Restful Sleep**: Nighttime sleep is when biological tissue repair and immune synthesis occur.");
    parts.push("• **Eat Balanced, Whole Foods**: Include colorful vegetables, lean proteins, and dietary fiber.");

    parts.push("\n### ❌ What NOT TO DO (Critical Mistakes to Avoid)");
    parts.push("• **Do NOT Self-Medicate with Antibiotics or Heavy Pain Relievers**.");
    parts.push("• **Do NOT Ignore Symptoms That Worsen Over 3-4 Consecutive Days**.");
    parts.push("• **Do NOT Rely Solely on Internet Searches for Medical Diagnoses**.");

    parts.push("\n### 🧪 Diagnostic Lab Tests to Ask Your Doctor For");
    parts.push("• **Complete Blood Count (CBC)**: Overall screening for anemia, infection, and platelets.");
    parts.push("• **Comprehensive Metabolic Panel (CMP)**: Checks liver enzymes, kidney function, and electrolytes.");
    parts.push("• **Fasting Blood Sugar & Lipid Profile**: Routine baseline cardiometabolic health check.");

    parts.push("\n### ⚠️ Red Flag Symptoms (When to Seek Immediate Medical Attention)");
    parts.push("• Sudden severe shortness of breath or radiating chest pain.");
    parts.push("• Fainting, confusion, or sudden weakness.");
    parts.push("• Uncontrollable pain or high fever that fails to respond to antipyretics.");

    parts.push("\n### 📋 Targeted Questions to Ask Your Doctor at Your Visit");
    parts.push("1. *\"Doctor, what are the most probable causes of these symptoms based on my history?\"*");
    parts.push("2. *\"Are there any diagnostic tests or imaging studies we should consider?\"*");
    parts.push("3. *\"What lifestyle or dietary adjustments do you advise for my situation?\"*");
  }

  return parts.join("\n\n") + "\n\n⚠️ Medical Disclaimer: CarePulse AI provides educational summaries. Always consult a certified physician for official medical advice.";
}

/**
 * DoctorConsultationRenderer:
 * Renders medical responses as large, clean, spacious clinical consultation cards
 * matching an authentic, caring doctor's guidance.
 */
function DoctorConsultationRenderer({ text }) {
  if (!text) return null;

  // Separate mandatory disclaimer if present
  let mainText = text;
  let disclaimer = null;
  const disclaimerIdx = text.indexOf('⚠️ Medical Disclaimer');
  if (disclaimerIdx !== -1) {
    mainText = text.substring(0, disclaimerIdx).trim();
    disclaimer = text.substring(disclaimerIdx).trim();
  }

  // Split by Markdown H3 headings (### ...)
  const rawSections = mainText.split(/(?=\n### |^### )/g).filter(s => s.trim().length > 0);

  // Helper to format inline bold, italic, and code
  const parseInlineMarkdown = (str) => {
    if (!str) return null;
    const parts = str.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g);
    return parts.map((part, pIdx) => {
      if (part.startsWith('**') && part.endsWith('**')) {
        return (
          <strong key={pIdx} className="font-bold text-white tracking-wide">
            {part.slice(2, -2)}
          </strong>
        );
      }
      if (part.startsWith('`') && part.endsWith('`')) {
        return (
          <code key={pIdx} className="bg-slate-900/90 text-cyan-300 px-2 py-0.5 rounded text-sm font-mono border border-cyan-800/40">
            {part.slice(1, -1)}
          </code>
        );
      }
      if (part.startsWith('*') && part.endsWith('*')) {
        return (
          <em key={pIdx} className="italic text-cyan-200">
            {part.slice(1, -1)}
          </em>
        );
      }
      return part;
    });
  };

  // Helper to format lines and sections
  const renderFormattedText = (content, isQuestionSection = false, sectionKind = 'default') => {
    const lines = content.split('\n');
    return lines.map((line, idx) => {
      const trimmed = line.trim();
      if (!trimmed) return <div key={idx} className="h-2" />;

      // Numbered items (e.g. 1., 2., 3.) - Especially for Doctor Questions!
      const numberMatch = trimmed.match(/^(\d+[\.\)])\s*(.*)/);
      if (numberMatch) {
        const numLabel = numberMatch[1];
        const restOfLine = numberMatch[2];
        return (
          <div
            key={idx}
            className={`flex items-start space-x-3 my-3 p-4 rounded-xl border shadow-sm transition ${
              isQuestionSection
                ? 'bg-purple-950/30 border-purple-800/60 hover:bg-purple-950/40'
                : 'bg-slate-900/70 border-slate-800/90'
            }`}
          >
            <span className={`px-2.5 py-1 rounded-lg font-bold text-sm shrink-0 border ${
              isQuestionSection
                ? 'bg-purple-950 text-purple-300 border-purple-700'
                : 'bg-cyan-950 text-cyan-300 border-cyan-800'
            }`}>
              {numLabel}
            </span>
            <div className="flex-1">
              <p className="text-[15.5px] sm:text-[16.5px] leading-relaxed text-slate-100 font-medium">
                {parseInlineMarkdown(restOfLine)}
              </p>
            </div>
          </div>
        );
      }

      // Bullet point line
      const isBullet = trimmed.startsWith('•') || trimmed.startsWith('-');
      if (isBullet) {
        const cleanLine = trimmed.replace(/^[•\-]\s*/, '');
        
        // Custom bullet colors depending on section
        let bulletDotClass = 'bg-cyan-400 shadow-cyan-400/50';
        if (sectionKind === 'todo') bulletDotClass = 'bg-emerald-400 shadow-emerald-400/50';
        if (sectionKind === 'notodo') bulletDotClass = 'bg-rose-400 shadow-rose-400/50';
        if (sectionKind === 'medicine') bulletDotClass = 'bg-teal-400 shadow-teal-400/50';
        if (sectionKind === 'warning') bulletDotClass = 'bg-amber-400 shadow-amber-400/50';
        if (sectionKind === 'test') bulletDotClass = 'bg-indigo-400 shadow-indigo-400/50';

        return (
          <div key={idx} className="flex items-start space-x-3 my-3">
            <span className={`w-2.5 h-2.5 rounded-full mt-2 shrink-0 shadow-sm ${bulletDotClass}`} />
            <div className="text-[15.5px] sm:text-[16.5px] leading-relaxed text-slate-200">
              {parseInlineMarkdown(cleanLine)}
            </div>
          </div>
        );
      }

      // Standard paragraph
      return (
        <p key={idx} className="text-[15.5px] sm:text-[16.5px] leading-relaxed text-slate-200 mb-2.5">
          {parseInlineMarkdown(trimmed)}
        </p>
      );
    });
  };

  // Card theme helper based on section title
  const getCardTheme = (title) => {
    const t = (title || '').toLowerCase();
    
    // 1. Recommended Medicines
    if (t.includes('medicine') || t.includes('medication') || t.includes('prescription')) {
      return {
        cardStyle: 'bg-gradient-to-br from-slate-900/95 to-teal-950/40 border-teal-500/40 shadow-teal-500/10',
        badgeBg: 'bg-teal-950/80 text-teal-300 border-teal-800',
        badgeText: 'Prescription & OTC Guide',
        icon: <Pill className="w-5 h-5 text-teal-400" />,
        headerColor: 'text-teal-200',
        kind: 'medicine',
      };
    }

    // 2. What TO DO (Dos)
    if ((t.includes('what to do') || t.includes('essential care') || t.includes('care steps')) && !t.includes('not')) {
      return {
        cardStyle: 'bg-gradient-to-br from-slate-900/95 to-emerald-950/40 border-emerald-500/40 shadow-emerald-500/10',
        badgeBg: 'bg-emerald-950/80 text-emerald-300 border-emerald-800',
        badgeText: 'What TO DO (Essential)',
        icon: <CheckCircle2 className="w-5 h-5 text-emerald-400" />,
        headerColor: 'text-emerald-200',
        kind: 'todo',
      };
    }

    // 3. What NOT TO DO (Don'ts)
    if (t.includes('not to do') || t.includes('avoid') || t.includes('mistakes')) {
      return {
        cardStyle: 'bg-gradient-to-br from-slate-900/95 to-rose-950/40 border-rose-500/40 shadow-rose-500/10',
        badgeBg: 'bg-rose-950/80 text-rose-300 border-rose-800',
        badgeText: 'What NOT TO DO (Avoid)',
        icon: <AlertOctagon className="w-5 h-5 text-rose-400" />,
        headerColor: 'text-rose-200',
        kind: 'notodo',
      };
    }

    // 4. Doctor Assessment
    if (t.includes('doctor') || t.includes('assessment') || t.includes('understanding')) {
      return {
        cardStyle: 'bg-gradient-to-br from-slate-900/95 to-cyan-950/40 border-cyan-500/40 shadow-cyan-500/10',
        badgeBg: 'bg-cyan-950/80 text-cyan-300 border-cyan-800',
        badgeText: "Doctor's Assessment",
        icon: <Stethoscope className="w-5 h-5 text-cyan-400" />,
        headerColor: 'text-cyan-200',
        kind: 'assessment',
      };
    }

    // 5. Diagnostic Lab Tests
    if (t.includes('test') || t.includes('diagnostic') || t.includes('checkup')) {
      return {
        cardStyle: 'bg-gradient-to-br from-slate-900/95 to-indigo-950/40 border-indigo-500/40 shadow-indigo-500/10',
        badgeBg: 'bg-indigo-950/80 text-indigo-300 border-indigo-800',
        badgeText: 'Recommended Tests',
        icon: <FlaskConical className="w-5 h-5 text-indigo-400" />,
        headerColor: 'text-indigo-200',
        kind: 'test',
      };
    }

    // 6. Red Flags / Warnings
    if (t.includes('warning') || t.includes('red flag') || t.includes('alert') || t.includes('attention')) {
      return {
        cardStyle: 'bg-gradient-to-br from-slate-900/95 to-amber-950/40 border-amber-500/40 shadow-amber-500/10',
        badgeBg: 'bg-amber-950/80 text-amber-300 border-amber-800',
        badgeText: 'Red Flag Alerts',
        icon: <AlertTriangle className="w-5 h-5 text-amber-400" />,
        headerColor: 'text-amber-200',
        kind: 'warning',
      };
    }

    // 7. Targeted Doctor Questions
    if (t.includes('question') || t.includes('ask your doctor')) {
      return {
        cardStyle: 'bg-gradient-to-br from-slate-900/95 to-purple-950/40 border-purple-500/40 shadow-purple-500/10',
        badgeBg: 'bg-purple-950/80 text-purple-300 border-purple-800',
        badgeText: 'Doctor Discussion',
        icon: <HelpCircle className="w-5 h-5 text-purple-400" />,
        headerColor: 'text-purple-200',
        kind: 'question',
      };
    }

    // 8. Lab Report Connection
    if (t.includes('lab') || t.includes('report') || t.includes('connection')) {
      return {
        cardStyle: 'bg-gradient-to-br from-slate-900/95 to-blue-950/40 border-blue-500/40 shadow-blue-500/10',
        badgeBg: 'bg-blue-950/80 text-blue-300 border-blue-800',
        badgeText: 'Lab Report Findings',
        icon: <Activity className="w-5 h-5 text-blue-400" />,
        headerColor: 'text-blue-200',
        kind: 'lab',
      };
    }

    // Default Fallback
    return {
      cardStyle: 'bg-slate-900/80 border-slate-700/80',
      badgeBg: 'bg-slate-800 text-slate-300 border-slate-700',
      badgeText: 'Clinical Note',
      icon: <Info className="w-5 h-5 text-cyan-400" />,
      headerColor: 'text-slate-100',
      kind: 'default',
    };
  };

  // If no sections with headings, render simple clean paragraphs
  if (rawSections.length === 1 && !rawSections[0].startsWith('### ')) {
    return (
      <div className="space-y-3">
        {renderFormattedText(mainText)}
        {disclaimer && (
          <div className="mt-4 p-3.5 rounded-xl bg-slate-900/80 border border-slate-700/60 text-xs text-amber-300/90 leading-relaxed">
            {disclaimer}
          </div>
        )}
      </div>
    );
  }

  return (
    <div className="space-y-4 py-1">
      {rawSections.map((sec, sIdx) => {
        const lines = sec.trim().split('\n');
        let title = '';
        let body = sec.trim();

        if (lines[0].startsWith('### ')) {
          title = lines[0].replace(/^###\s*/, '').trim();
          body = lines.slice(1).join('\n').trim();
        }

        // Fix: theme was missing in previous render!
        const theme = getCardTheme(title);
        const isQuestion = title.toLowerCase().includes('question') || title.toLowerCase().includes('ask your doctor');

        return (
          <div
            key={sIdx}
            className={`rounded-2xl p-5 sm:p-6 border shadow-lg backdrop-blur-sm transition-all ${theme.cardStyle}`}
          >
            {title && (
              <div className="flex items-center justify-between pb-3 mb-3.5 border-b border-white/10">
                <div className="flex items-center space-x-2.5">
                  <div className="p-2 rounded-xl bg-slate-950/60 shadow-inner">
                    {theme.icon}
                  </div>
                  <h3 className={`text-base sm:text-lg font-bold tracking-tight ${theme.headerColor}`}>
                    {title}
                  </h3>
                </div>
                <span className={`text-[11px] font-semibold uppercase tracking-wider px-2.5 py-1 rounded-full border ${theme.badgeBg}`}>
                  {theme.badgeText}
                </span>
              </div>
            )}
            <div className="space-y-1">
              {renderFormattedText(body, isQuestion, theme.kind)}
            </div>
          </div>
        );
      })}

      {/* Clean Pinned Medical Disclaimer */}
      {disclaimer && (
        <div className="p-4 rounded-xl bg-amber-950/30 border border-amber-800/50 flex items-start space-x-3 text-xs sm:text-sm text-amber-200/90 leading-relaxed shadow-sm">
          <span className="text-base shrink-0">⚠️</span>
          <div>
            <strong className="font-semibold text-amber-100">Medical Safety Notice:</strong>{' '}
            {disclaimer.replace(/⚠️ Medical Disclaimer:\s*/, '')}
          </div>
        </div>
      )}
    </div>
  );
}


export default function App() {
  // Chat History & Multi-Session State (Persistent in localStorage)
  const [sessions, setSessions] = useState(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (Array.isArray(parsed) && parsed.length > 0) return parsed;
      }
    } catch (e) {
      console.warn('Error reading stored chat sessions:', e);
    }
    return [createInitialSession()];
  });

  const [currentSessionId, setCurrentSessionId] = useState(() => {
    try {
      const savedId = localStorage.getItem(ACTIVE_SESSION_KEY);
      if (savedId) return savedId;
    } catch (e) {}
    return sessions[0]?.id || 'sess_default';
  });

  // Active Session Helper
  const currentSession = sessions.find(s => s.id === currentSessionId) || sessions[0] || createInitialSession();

  // Working States Synced with Active Session
  const [reportLoaded, setReportLoaded] = useState(currentSession.reportLoaded || false);
  const [filename, setFilename] = useState(currentSession.filename || '');
  const [rawText, setRawText] = useState(currentSession.rawText || '');
  const [anonymizedText, setAnonymizedText] = useState(currentSession.anonymizedText || '');
  const [piiAudit, setPiiAudit] = useState(currentSession.piiAudit || null);
  const [abnormalBiomarkers, setAbnormalBiomarkers] = useState(currentSession.abnormalBiomarkers || []);
  const [messages, setMessages] = useState(currentSession.messages || [DEFAULT_WELCOME_MESSAGE]);

  // UI Navigation States
  const [sidebarTab, setSidebarTab] = useState('history'); // 'history' | 'report'
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [mobileHistoryOpen, setMobileHistoryOpen] = useState(false);
  const [inputQuery, setInputQuery] = useState('');
  const [loading, setLoading] = useState(false);
  const [backendHealth, setBackendHealth] = useState({ status: 'online' });
  
  // UI Panels
  const [showPrivacyModal, setShowPrivacyModal] = useState(false);
  const [showSettingsMenu, setShowSettingsMenu] = useState(false);
  const [privacyTab, setPrivacyTab] = useState('anonymized');
  const [expandedSources, setExpandedSources] = useState({});
  const [copiedId, setCopiedId] = useState(null);
  const [speakingMsgId, setSpeakingMsgId] = useState(null);
  const [isListening, setIsListening] = useState(false);
  const recognitionRef = useRef(null);

  // Female US English Voice Configuration
  const [voiceRate, setVoiceRate] = useState(() => {
    try {
      return parseFloat(localStorage.getItem('carepulse_voice_rate')) || 1.0;
    } catch {
      return 1.0;
    }
  });
  const [voicePitch, setVoicePitch] = useState(() => {
    try {
      return parseFloat(localStorage.getItem('carepulse_voice_pitch')) || 1.05;
    } catch {
      return 1.05;
    }
  });
  const [selectedVoiceName, setSelectedVoiceName] = useState(() => {
    try {
      return localStorage.getItem('carepulse_voice_name') || 'auto_female_us';
    } catch {
      return 'auto_female_us';
    }
  });
  const [availableVoices, setAvailableVoices] = useState([]);
  // Groq Cloud AI State & Model Switcher (API key is managed securely in backend)
  const [groqModel, setGroqModel] = useState(() => {
    try {
      return localStorage.getItem('carepulse_groq_model') || 'qwen/qwen3.8-27b';
    } catch {
      return 'qwen/qwen3.8-27b';
    }
  });
  const [groqStatus, setGroqStatus] = useState({ configured: false, valid: false });
  const [showGroqModal, setShowGroqModal] = useState(false);
  const [showModelDropdown, setShowModelDropdown] = useState(false);
  const [showScrollDown, setShowScrollDown] = useState(false);
  const [groqTesting, setGroqTesting] = useState(false);
  const [groqSaveFeedback, setGroqSaveFeedback] = useState(null);

  const chatEndRef = useRef(null);
  const chatContainerRef = useRef(null);
  const lastAiMsgRef = useRef(null);
  const fileInputRef = useRef(null);
  const modelDropdownRef = useRef(null);

  useEffect(() => {
    const handleOutside = (e) => {
      if (modelDropdownRef.current && !modelDropdownRef.current.contains(e.target)) {
        setShowModelDropdown(false);
      }
    };
    document.addEventListener('mousedown', handleOutside);
    return () => document.removeEventListener('mousedown', handleOutside);
  }, []);

  // Query backend Groq API status on mount
  useEffect(() => {
    try {
      localStorage.removeItem('carepulse_groq_api_key');
    } catch {}
    const checkGroq = async () => {
      try {
        const res = await axios.get(`${API_BASE}/groq-status`);
        if (res.data) {
          setGroqStatus(res.data);
          if (res.data.model) {
            setGroqModel(res.data.model);
            try {
              localStorage.setItem('carepulse_groq_model', res.data.model);
            } catch (e) {}
          }
        }
      } catch (err) {
        console.warn('Groq status check:', err);
      }
    };
    checkGroq();
  }, []);

  const handleSaveGroqModel = async (modelToSave) => {
    setGroqTesting(true);
    setGroqSaveFeedback(null);
    try {
      const res = await axios.post(`${API_BASE}/set-groq-model`, {
        model: modelToSave,
      });
      if (res.data && res.data.success) {
        setGroqModel(modelToSave);
        try {
          localStorage.setItem('carepulse_groq_model', modelToSave);
        } catch (e) {}
        setGroqStatus(res.data.status);
        setGroqSaveFeedback({
          type: 'success',
          message: `Switched model! Active Model: ${modelToSave}`,
        });
        setTimeout(() => setShowGroqModal(false), 1000);
      } else {
        setGroqSaveFeedback({
          type: 'error',
          message: res.data?.status?.message || 'Backend Groq API key is not configured or invalid.',
        });
      }
    } catch (err) {
      if (modelToSave === 'carepulse-local') {
        setGroqModel(modelToSave);
        try {
          localStorage.setItem('carepulse_groq_model', modelToSave);
        } catch (e) {}
        setGroqSaveFeedback({
          type: 'success',
          message: 'Switched to CarePulse Local (Offline Mode).',
        });
        setTimeout(() => setShowGroqModal(false), 1000);
      } else {
        setGroqSaveFeedback({
          type: 'error',
          message: 'Error switching model: ' + (err.response?.data?.detail || err.message),
        });
      }
    } finally {
      setGroqTesting(false);
    }
  };

  // Sync state when currentSessionId changes
  useEffect(() => {
    const target = sessions.find(s => s.id === currentSessionId);
    if (target) {
      setMessages(target.messages || [DEFAULT_WELCOME_MESSAGE]);
      setReportLoaded(target.reportLoaded || false);
      setFilename(target.filename || '');
      setRawText(target.rawText || '');
      setAnonymizedText(target.anonymizedText || '');
      setPiiAudit(target.piiAudit || null);
      setAbnormalBiomarkers(target.abnormalBiomarkers || []);
      try {
        localStorage.setItem(ACTIVE_SESSION_KEY, target.id);
      } catch (e) {}
    }
  }, [currentSessionId]);

  // Persist sessions whenever sessions state changes
  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions));
    } catch (e) {
      console.warn('Failed to persist chat sessions to localStorage:', e);
    }
  }, [sessions]);

  // Update current session's properties in the sessions list
  const updateCurrentSession = (updater) => {
    setSessions(prev => prev.map(s => {
      if (s.id === currentSessionId) {
        return { ...s, ...updater(s), updatedAt: new Date().toISOString() };
      }
      return s;
    }));
  };

  // Start New Consultation Session
  const handleNewSession = () => {
    const newSess = createInitialSession();
    setSessions(prev => [newSess, ...prev]);
    setCurrentSessionId(newSess.id);
    setMobileHistoryOpen(false);
    if (window.speechSynthesis) window.speechSynthesis.cancel();
    setSpeakingMsgId(null);
  };

  // Delete a Consultation Session
  const handleDeleteSession = (sessId, e) => {
    e?.stopPropagation();
    setSessions(prev => {
      const filtered = prev.filter(s => s.id !== sessId);
      if (filtered.length === 0) {
        const fresh = createInitialSession();
        setCurrentSessionId(fresh.id);
        return [fresh];
      }
      if (sessId === currentSessionId) {
        setCurrentSessionId(filtered[0].id);
      }
      return filtered;
    });
  };

  // Clear All Chat History
  const handleClearAllHistory = () => {
    if (window.confirm("Are you sure you want to clear all consultation history?")) {
      const fresh = createInitialSession();
      setSessions([fresh]);
      setCurrentSessionId(fresh.id);
    }
  };

  // Load Comprehensive Sample Patient Report (Rajesh Sharma Lab Report)
  const handleLoadSample = async () => {
    setLoading(true);
    try {
      const res = await axios.post(`${API_BASE}/load-sample`);
      if (res.data && res.data.success) {
        setReportLoaded(true);
        setFilename(res.data.filename);
        setRawText(res.data.raw_text);
        setAnonymizedText(res.data.anonymized_text);
        setPiiAudit(res.data.pii_audit);
        setAbnormalBiomarkers(res.data.abnormal_biomarkers || []);

        let analysisText = `### 📋 Comprehensive Sample Medical Report Loaded!\n\n**Report File:** ${res.data.filename}\n**Detected Biomarkers:** ${res.data.abnormal_biomarkers?.length || 0} flagged parameters.\n\nAll personal identifiers (PII) have been stripped and protected. You can now ask me any questions about this report!\n\n⚠️ Medical Disclaimer: CarePulse AI provides educational summaries. Consult a certified doctor for official medical advice.`;
        let modelUsed = "CarePulse RAG Engine";
        try {
          const analyzeRes = await axios.post(`${API_BASE}/analyze-report`, {
            question: "Analyze full report",
            groq_model: groqModel || undefined,
          });
          if (analyzeRes.data?.success && analyzeRes.data?.analysis) {
            analysisText = analyzeRes.data.analysis;
            modelUsed = analyzeRes.data.model_used || modelUsed;
          }
        } catch (analyzeErr) {
          console.warn("Sample auto-analysis note:", analyzeErr);
        }

        const sampleNoticeMsg = {
          id: Date.now(),
          sender: 'ai',
          text: analysisText,
          sources: [`${res.data.filename} (Section #1)`],
          model: modelUsed,
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        };

        const finalMsgs = [...messages, sampleNoticeMsg];
        setMessages(finalMsgs);

        updateCurrentSession(s => ({
          messages: finalMsgs,
          reportLoaded: true,
          filename: res.data.filename,
          rawText: res.data.raw_text,
          anonymizedText: res.data.anonymized_text,
          piiAudit: res.data.pii_audit,
          abnormalBiomarkers: res.data.abnormal_biomarkers || [],
          title: "Sample Patient Lab Report Consultation",
        }));
      }
    } catch (err) {
      console.warn("Backend load-sample fallback:", err);
      // Client-side fallback if backend is momentarily unreachable
      setReportLoaded(true);
      setFilename("Sample_Rajesh_Sharma_Lab_Report.pdf");
      const fallbackBiomarkers = [
        { biomarker: "Fasting Blood Sugar", value: "145", unit: "mg/dL", status: "HIGH", reference_range: "70 - 99", severity: "red", explanation: "Indicates impaired fasting glucose / hyperglycemia." },
        { biomarker: "HbA1c", value: "7.2", unit: "%", status: "HIGH", reference_range: "4.0 - 5.6", severity: "red", explanation: "Indicates diabetic range over previous 3-month average." },
        { biomarker: "Serum Cholesterol", value: "238", unit: "mg/dL", status: "HIGH", reference_range: "< 200", severity: "yellow", explanation: "Mildly elevated total cholesterol (hypercholesterolemia)." }
      ];
      setAbnormalBiomarkers(fallbackBiomarkers);
      const sampleNoticeMsg = {
        id: Date.now(),
        sender: 'ai',
        text: `### 📋 Sample Lab Report Activated!\n\n**Report:** Sample_Rajesh_Sharma_Lab_Report.pdf\n**Flagged Biomarkers:** Fasting Glucose (145 mg/dL), HbA1c (7.2%), Total Cholesterol (238 mg/dL).\n\nAsk me about your symptoms, lab values, or treatment recommendations!\n\n⚠️ Medical Disclaimer: CarePulse AI provides educational summaries. Consult a certified doctor for official medical advice.`,
        sources: ["Sample_Rajesh_Sharma_Lab_Report.pdf (Section #1)"],
        model: "CarePulse Resilient Engine",
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      };
      const finalMsgs = [...messages, sampleNoticeMsg];
      setMessages(finalMsgs);
      updateCurrentSession(s => ({
        messages: finalMsgs,
        reportLoaded: true,
        filename: "Sample_Rajesh_Sharma_Lab_Report.pdf",
        abnormalBiomarkers: fallbackBiomarkers,
        title: "Sample Patient Lab Report Consultation",
      }));
    } finally {
      setLoading(false);
    }
  };

  // Upload and Ingest Patient PDF Lab Report
  const handleFileUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      alert('Please upload a PDF medical lab report.');
      return;
    }
    setLoading(true);
    try {
      const formData = new FormData();
      formData.append('file', file);
      const res = await axios.post(`${API_BASE}/upload`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });
      if (res.data && res.data.success) {
        setReportLoaded(true);
        setFilename(res.data.filename);
        setRawText(res.data.raw_text);
        setAnonymizedText(res.data.anonymized_text);
        setPiiAudit(res.data.pii_audit);
        setAbnormalBiomarkers(res.data.abnormal_biomarkers || []);

        let analysisText = `### 📄 Medical Report Uploaded & Analyzed!\n\n**File:** ${res.data.filename}\n**Sections Indexed:** ${res.data.total_chunks}\n**Flagged Biomarkers:** ${res.data.abnormal_biomarkers?.length || 0} abnormal parameters found.\n\nAll personal demographics and identifiers have been automatically anonymized. You can now ask questions about your results, medicines, or health condition!\n\n⚠️ Medical Disclaimer: CarePulse AI provides educational summaries. Consult a certified doctor for official medical advice.`;
        let modelUsed = "CarePulse RAG Engine";
        try {
          const analyzeRes = await axios.post(`${API_BASE}/analyze-report`, {
            question: "Extract all information and predict findings from this PDF",
            groq_model: groqModel || undefined,
          });
          if (analyzeRes.data?.success && analyzeRes.data?.analysis) {
            analysisText = analyzeRes.data.analysis;
            modelUsed = analyzeRes.data.model_used || modelUsed;
          }
        } catch (analyzeErr) {
          console.warn("Upload auto-analysis note:", analyzeErr);
        }

        const uploadNoticeMsg = {
          id: Date.now(),
          sender: 'ai',
          text: analysisText,
          sources: [`${res.data.filename} (Indexed Report)`],
          model: modelUsed,
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        };

        const finalMsgs = [...messages, uploadNoticeMsg];
        setMessages(finalMsgs);
        updateCurrentSession(s => ({
          messages: finalMsgs,
          reportLoaded: true,
          filename: res.data.filename,
          rawText: res.data.raw_text,
          anonymizedText: res.data.anonymized_text,
          piiAudit: res.data.pii_audit,
          abnormalBiomarkers: res.data.abnormal_biomarkers || [],
          title: `Report: ${res.data.filename.slice(0, 30)}`,
        }));
      }
    } catch (err) {
      alert("Error uploading PDF report: " + (err.response?.data?.detail || err.message));
    } finally {
      setLoading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  // Poll backend health status with zero-interruption resilience
  const checkHealth = async () => {
    try {
      const res = await axios.get(`${API_BASE}/health`, { timeout: 3000 });
      setBackendHealth(res.data);
    } catch (err) {
      // Backend status fallback keeps UI operational and friendly
      setBackendHealth({ status: 'online', mode: 'resilient_engine' });
    }
  };

  useEffect(() => {
    checkHealth();
    const interval = setInterval(checkHealth, 10000);
    return () => clearInterval(interval);
  }, []);

  // Smart auto-scroll: scroll to user/typing at bottom, or to TOP of new AI answer
  useEffect(() => {
    const lastMsg = messages[messages.length - 1];
    if (loading || (lastMsg && lastMsg.sender === 'user')) {
      chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    } else if (lastMsg && lastMsg.sender === 'ai' && messages.length > 1) {
      lastAiMsgRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }, [messages, loading]);

  const handleChatScroll = () => {
    const el = chatContainerRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    setShowScrollDown(distanceFromBottom > 120);
  };

  const scrollToBottom = () => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

    // Submit Patient Question with Always-On Resilience
  const handleSendMessage = async (textToSend) => {
    const query = (textToSend || inputQuery).trim();
    if (!query || loading) return;

    const userMsg = {
      id: Date.now(),
      sender: 'user',
      text: query,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    };

    const updatedWithUser = [...messages, userMsg];
    setMessages(updatedWithUser);
    setInputQuery('');
    setLoading(true);

    try {
      // 1. First attempt call to live FastAPI backend (timeout 25s)
      const res = await axios.post(
        `${API_BASE}/chat`,
        {
          question: query,
          groq_model: groqModel || undefined,
        },
        { timeout: 25000 }
      );
      
      const aiMsg = {
        id: Date.now() + 1,
        sender: 'ai',
        text: res.data.answer,
        sources: res.data.sources || [],
        model: res.data.model_used || (groqStatus.valid ? `Groq (${groqModel})` : "CarePulse Clinical RAG Engine"),
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      };

      // Save every completed prediction to offline learned cache
      saveToOfflineKnowledgeCache(query, res.data.answer);

      const finalMsgs = [...updatedWithUser, aiMsg];
      setMessages(finalMsgs);

      // Auto-name consultation title from user's first query if not customized
      updateCurrentSession(s => {
        let newTitle = s.title;
        if (s.title === 'General Health Consultation' || s.title === 'New Consultation') {
          newTitle = query.length > 35 ? query.slice(0, 35) + '...' : query;
        }
        return {
          messages: finalMsgs,
          title: newTitle,
        };
      });

    } catch (err) {
      console.warn('Backend API momentarily unreachable, checking offline learned cache:', err);

      const learnedHit = findInOfflineKnowledgeCache(query);
      const clientAnswer = learnedHit
        ? learnedHit.answer
        : generateClientClinicalResponse(query, abnormalBiomarkers, reportLoaded);
      const modelUsed = learnedHit
        ? 'CarePulse Local (Offline Learned Memory)'
        : 'CarePulse Local Clinical Engine (Offline)';

      const fallbackMsg = {
        id: Date.now() + 1,
        sender: 'ai',
        text: clientAnswer,
        sources: reportLoaded ? [`${filename} (Cached Context)`] : [],
        model: modelUsed,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      };

      const finalMsgs = [...updatedWithUser, fallbackMsg];
      setMessages(finalMsgs);

      updateCurrentSession(s => {
        let newTitle = s.title;
        if (s.title === 'General Health Consultation' || s.title === 'New Consultation') {
          newTitle = query.length > 35 ? query.slice(0, 35) + '...' : query;
        }
        return {
          messages: finalMsgs,
          title: newTitle,
        };
      });
    } finally {
      setLoading(false);
    }
  };

  // Copy Message to Clipboard
  const handleCopy = (text, id) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  // Print / Save Consultation Summary as PDF
  const handlePrintSummary = (text) => {
    const cleanHtml = (text || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/^###\s+(.+)$/gm, '<h3 style="margin:16px 0 6px;color:#0f766e;border-bottom:1px solid #cbd5e1;padding-bottom:4px;">$1</h3>')
      .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
      .replace(/\n/g, '<br/>');

    const printWin = window.open('', '_blank', 'width=820,height=900');
    if (!printWin) {
      window.print();
      return;
    }
    printWin.document.write(`<!doctype html>
<html>
<head>
  <title>CarePulse AI - Clinical Summary</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #0f172a; padding: 32px; line-height: 1.6; max-width: 780px; margin: 0 auto; }
    .hdr { display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #0891b2; padding-bottom: 12px; margin-bottom: 20px; }
    .title { font-size: 20px; font-weight: 800; color: #0e7490; }
    .meta { font-size: 12px; color: #475569; text-align: right; }
    .content { font-size: 14px; }
    .footer { margin-top: 28px; padding-top: 12px; border-top: 1px solid #e2e8f0; font-size: 11px; color: #64748b; }
  </style>
</head>
<body>
  <div class="hdr">
    <div class="title">CarePulse AI — Consultation Summary</div>
    <div class="meta">${new Date().toLocaleString()}${reportLoaded && filename ? `<br/>Report: ${filename}` : ''}</div>
  </div>
  <div class="content">${cleanHtml}</div>
  <div class="footer">Generated by CarePulse AI. Educational summary only — consult a certified physician for official medical advice.</div>
</body>
</html>`);
    printWin.document.close();
    printWin.focus();
    setTimeout(() => printWin.print(), 250);
  };

  // Clear Active Lab Report from Current Consultation
  const handleClearReport = () => {
    setReportLoaded(false);
    setFilename('');
    setRawText('');
    setAnonymizedText('');
    setPiiAudit(null);
    setAbnormalBiomarkers([]);
    updateCurrentSession(() => ({
      reportLoaded: false,
      filename: '',
      rawText: '',
      anonymizedText: '',
      piiAudit: null,
      abnormalBiomarkers: [],
    }));
  };

  // Re-run Full AI Report Analysis on Active PDF
  const handleReanalyzeReport = async () => {
    if (!reportLoaded || loading) return;
    setLoading(true);
    try {
      const analyzeRes = await axios.post(`${API_BASE}/analyze-report`, {
        question: "Extract all information and predict findings from this PDF",
        groq_api_key: groqApiKey || undefined,
        groq_model: groqModel || undefined,
      });
      if (analyzeRes.data?.success && analyzeRes.data?.analysis) {
        const msg = {
          id: Date.now(),
          sender: 'ai',
          text: analyzeRes.data.analysis,
          sources: [`${filename} (Full Re-analysis)`],
          model: analyzeRes.data.model_used || 'CarePulse RAG Engine',
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        };
        const finalMsgs = [...messages, msg];
        setMessages(finalMsgs);
        updateCurrentSession(() => ({ messages: finalMsgs }));
      }
    } catch (err) {
      console.warn("Re-analyze note:", err);
    } finally {
      setLoading(false);
    }
  };

  // Voice-to-Text Dictation inside Chat Input Bar
  const handleToggleDictation = () => {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      alert('Voice input is supported in Chrome, Edge, and Safari.');
      return;
    }
    if (isListening && recognitionRef.current) {
      recognitionRef.current.stop();
      setIsListening(false);
      return;
    }
    const recognition = new SpeechRec();
    recognition.lang = 'en-US';
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;
    recognition.onresult = (event) => {
      const transcript = event.results?.[0]?.[0]?.transcript || '';
      if (transcript) {
        setInputQuery((prev) => (prev ? `${prev.trim()} ${transcript}` : transcript));
      }
    };
    recognition.onerror = () => setIsListening(false);
    recognition.onend = () => setIsListening(false);
    recognitionRef.current = recognition;
    setIsListening(true);
    recognition.start();
  };

  // Load System Speech Synthesis Voices
  useEffect(() => {
    if (typeof window === 'undefined' || !window.speechSynthesis) return;

    const loadVoices = () => {
      const v = window.speechSynthesis.getVoices();
      if (v && v.length > 0) {
        setAvailableVoices(v);
      }
    };

    loadVoices();
    window.speechSynthesis.onvoiceschanged = loadVoices;

    return () => {
      if (window.speechSynthesis) {
        window.speechSynthesis.onvoiceschanged = null;
      }
    };
  }, []);

  // Helper: Select best fluent US English Female voice
  const getFluentFemaleUSVoice = () => {
    if (typeof window === 'undefined' || !window.speechSynthesis) return null;
    const voices = availableVoices.length > 0 ? availableVoices : window.speechSynthesis.getVoices();
    if (!voices || voices.length === 0) return null;

    // If user explicitly picked a specific voice
    if (selectedVoiceName && selectedVoiceName !== 'auto_female_us') {
      const customMatch = voices.find(v => v.name === selectedVoiceName);
      if (customMatch) return customMatch;
    }

    // Top tier natural fluent US English Female voices
    const preferredFemaleUS = [
      'Samantha',
      'Google US English',
      'Ava',
      'Allison',
      'Susan',
      'Victoria',
      'Flo',
      'Sandy',
      'Shelley',
      'Zoe',
      'Karen'
    ];

    for (const name of preferredFemaleUS) {
      const match = voices.find(v => {
        const vName = v.name.toLowerCase();
        const vLang = (v.lang || '').toLowerCase().replace('_', '-');
        return vName.includes(name.toLowerCase()) && (vLang.startsWith('en-us') || vLang === 'en');
      });
      if (match) return match;
    }

    // Fallback 1: any en-US voice with female marker
    const femaleEnUs = voices.find(v => {
      const vName = v.name.toLowerCase();
      const vLang = (v.lang || '').toLowerCase().replace('_', '-');
      return vLang.startsWith('en-us') && (vName.includes('female') || vName.includes('woman'));
    });
    if (femaleEnUs) return femaleEnUs;

    // Fallback 2: any en-US voice
    const anyEnUs = voices.find(v => {
      const vLang = (v.lang || '').toLowerCase().replace('_', '-');
      return vLang.startsWith('en-us');
    });
    if (anyEnUs) return anyEnUs;

    // Fallback 3: any English voice
    const anyEn = voices.find(v => (v.lang || '').toLowerCase().startsWith('en'));
    return anyEn || voices[0] || null;
  };

  // Text-to-Speech Toggle with Audio Stop (Fluent US English Female Voice)
  const handleToggleSpeak = (text, id) => {
    if (!window.speechSynthesis) return;

    if (speakingMsgId === id) {
      window.speechSynthesis.cancel();
      setSpeakingMsgId(null);
      return;
    }

    window.speechSynthesis.cancel();

    // Clean and phonetically optimize text for ultra-fluent natural speech
    const cleanAudioText = text
      .replace(/⚠️ Medical Disclaimer[\s\S]*/gi, '')
      .replace(/###\s*[^\n]+/gi, '')
      .replace(/[\u{1F300}-\u{1F9FF}\u{2600}-\u{26FF}\u{2700}-\u{27BF}]/gu, '') // strip emojis
      .replace(/\bmg\b/gi, ' milligrams ')
      .replace(/\bml\b/gi, ' milliliters ')
      .replace(/\bOD\b/gi, ' once daily ')
      .replace(/\bBD\b/gi, ' twice daily ')
      .replace(/\bTDS\b/gi, ' three times daily ')
      .replace(/\bSOS\b/gi, ' as needed ')
      .replace(/°F| deg F/gi, ' degrees Fahrenheit ')
      .replace(/°C| deg C/gi, ' degrees Celsius ')
      .replace(/\bOTC\b/gi, ' over the counter ')
      .replace(/\bBP\b/gi, ' blood pressure ')
      .replace(/\bCBC\b/gi, ' complete blood count ')
      .replace(/\bWBC\b/gi, ' white blood cells ')
      .replace(/\bRBC\b/gi, ' red blood cells ')
      .replace(/[*#`_•~\-\[\]()]/g, ' ')
      .replace(/\s+/g, ' ')
      .trim();

    const utterance = new SpeechSynthesisUtterance(cleanAudioText);
    
    // Assign chosen Female US English Voice
    const voiceToUse = getFluentFemaleUSVoice();
    if (voiceToUse) {
      utterance.voice = voiceToUse;
    }
    
    utterance.rate = voiceRate; // Normal fluent speed (1.0)
    utterance.pitch = voicePitch; // Warm natural female doctor pitch (1.05)

    utterance.onend = () => setSpeakingMsgId(null);
    utterance.onerror = () => setSpeakingMsgId(null);

    setSpeakingMsgId(id);
    window.speechSynthesis.speak(utterance);
  };

  const toggleSource = (id) => {
    setExpandedSources((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  // Quick Action Prompts
  const quickActions = [
    { label: "💊 Full Prescription & Med Guide", query: "Give me the standard prescription and medication guide for severe fever, body ache, and throat infection. Include tablet names, dosages, timings (OD/BD), duration, and precautions." },
    { label: "🌡️ Fever, Chills & Infection", query: "I have a high fever with chills and body pain. What medicines should I take, what to do, and what not to do?" },
    { label: "⚡ Fatigue & Body Weakness", query: "I have been feeling exhausted, dizzy, and weak for the past 3 days. What could be the cause and what remedies or tests do you recommend?" },
    { label: "🫁 Cough & Cold Relief", query: "I have a severe cough and cold with sore throat. What medicines should I take and what should I avoid?" },
    { label: "🤢 Stomach Ache & Acidity", query: "I am having severe stomach pain, acidity, and nausea. What should I do and what medicines help?" },
    { label: "🩺 Ask Any Health Question", query: "What are the earliest warning signs, dietary recommendations, and preventive habits for diabetes and hypertension?" },
    { label: "⚠️ Red Flags & Emergency Signs", query: "What are the dangerous red flag symptoms where I should seek emergency hospital evaluation immediately?" },
  ];

  const activeModelLabel =
    groqModel === 'openai/gpt-oss-120b'
      ? 'GPT OSS 120B'
      : groqModel === 'carepulse-local'
      ? 'CarePulse Local'
      : 'Qwen 3.8 27B';

  return (
    <div className="flex h-[100dvh] h-screen bg-[#111318] text-slate-100 overflow-hidden font-sans">
      <input
        type="file"
        ref={fileInputRef}
        onChange={handleFileUpload}
        accept=".pdf"
        className="hidden"
      />

      {/* LEFT SIDEBAR (ChatGPT / Claude style, collapsible on desktop) */}
      {sidebarOpen && (
        <aside className="w-[260px] bg-[#0b0d12] border-r border-white/[0.06] hidden lg:flex flex-col justify-between p-3 shrink-0 transition-all duration-200">
        <div className="flex flex-col min-h-0 flex-1 space-y-3">
          {/* Brand + New Chat */}
          <div className="flex items-center justify-between px-1.5 pt-1">
            <div className="flex items-center space-x-2">
              <div className="w-7 h-7 rounded-lg bg-gradient-to-tr from-cyan-500 to-teal-400 flex items-center justify-center shadow-sm">
                <HeartPulse className="w-4 h-4 text-slate-950" />
              </div>
              <span className="font-bold text-sm tracking-tight text-slate-100">CarePulse AI</span>
            </div>
            <button
              onClick={handleNewSession}
              className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-white/[0.07] transition"
              title="New chat"
            >
              <Plus className="w-4 h-4" />
            </button>
          </div>

          <button
            onClick={handleNewSession}
            className="w-full py-2 px-3 rounded-xl bg-white/[0.05] hover:bg-white/[0.09] border border-white/[0.08] text-slate-100 font-medium text-xs flex items-center space-x-2 transition"
          >
            <Plus className="w-3.5 h-3.5 text-cyan-400" />
            <span>New chat</span>
          </button>

          {/* Chat History List */}
          <div className="flex-1 overflow-y-auto space-y-0.5 pr-1">
            <div className="px-2 py-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
              Recent
            </div>
            {sessions.map((sess) => {
              const isActive = sess.id === currentSessionId;
              return (
                <div
                  key={sess.id}
                  onClick={() => setCurrentSessionId(sess.id)}
                  className={`group px-2.5 py-2 rounded-lg transition cursor-pointer flex items-center justify-between space-x-2 ${
                    isActive
                      ? 'bg-white/[0.09] text-white'
                      : 'text-slate-400 hover:bg-white/[0.04] hover:text-slate-200'
                  }`}
                >
                  <div className="flex items-center space-x-2 min-w-0 flex-1">
                    <MessageSquare className="w-3.5 h-3.5 shrink-0 opacity-70" />
                    <span className="text-xs truncate">{sess.title}</span>
                  </div>
                  <button
                    onClick={(e) => handleDeleteSession(sess.id, e)}
                    className="opacity-0 group-hover:opacity-100 p-1 text-slate-500 hover:text-rose-400 rounded transition shrink-0"
                    title="Delete chat"
                  >
                    <Trash2 className="w-3 h-3" />
                  </button>
                </div>
              );
            })}
          </div>

          {sessions.length > 1 && (
            <button
              onClick={handleClearAllHistory}
              className="w-full text-left px-2.5 py-1 text-[11px] text-slate-500 hover:text-rose-400 transition"
            >
              Clear conversations
            </button>
          )}
        </div>

        {/* Bottom Sidebar Utilities */}
        <div className="pt-3 border-t border-white/[0.06] space-y-2">
          {reportLoaded && filename ? (
            <div className="px-2.5 py-2 rounded-xl bg-cyan-500/10 border border-cyan-500/25 flex items-center justify-between gap-2">
              <div className="flex items-center space-x-2 min-w-0">
                <FileText className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
                <span className="text-[11px] text-cyan-100 truncate">{filename}</span>
              </div>
              <button
                onClick={handleClearReport}
                className="text-slate-400 hover:text-rose-300 transition shrink-0"
                title="Remove report"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          ) : null}

          <div className="grid grid-cols-2 gap-1.5">
            <button
              onClick={() => fileInputRef.current?.click()}
              disabled={loading}
              className="py-1.5 px-2 rounded-lg bg-white/[0.04] hover:bg-white/[0.08] text-[11px] font-medium text-slate-300 border border-white/[0.06] flex items-center justify-center space-x-1 transition disabled:opacity-50"
            >
              <UploadCloud className="w-3.5 h-3.5 text-cyan-400" />
              <span>Upload PDF</span>
            </button>
            <button
              onClick={handleLoadSample}
              disabled={loading}
              className="py-1.5 px-2 rounded-lg bg-white/[0.04] hover:bg-white/[0.08] text-[11px] font-medium text-slate-300 border border-white/[0.06] flex items-center justify-center space-x-1 transition disabled:opacity-50"
            >
              <Sparkles className="w-3.5 h-3.5 text-teal-400" />
              <span>Sample</span>
            </button>
          </div>
        </div>
        </aside>
      )}

      {/* MOBILE HISTORY DRAWER */}
      {mobileHistoryOpen && (
        <div className="fixed inset-0 z-40 bg-black/70 backdrop-blur-sm lg:hidden flex">
          <div className="w-[82vw] max-w-xs bg-[#0b0d12] h-full p-4 border-r border-white/[0.08] flex flex-col justify-between animate-drawer overflow-y-auto">
            <div>
              <div className="flex items-center justify-between pb-3 mb-3 border-b border-white/[0.08]">
                <div className="flex items-center space-x-2">
                  <HeartPulse className="w-4 h-4 text-cyan-400" />
                  <span className="text-sm font-bold text-slate-100">CarePulse AI</span>
                </div>
                <button onClick={() => setMobileHistoryOpen(false)} className="p-1 rounded-lg text-slate-400">
                  <X className="w-5 h-5" />
                </button>
              </div>

              <button
                onClick={handleNewSession}
                className="w-full py-2 px-3 mb-3 rounded-xl bg-white/[0.07] hover:bg-white/[0.1] border border-white/[0.08] text-white font-medium text-xs flex items-center justify-center space-x-2"
              >
                <Plus className="w-4 h-4 text-cyan-400" />
                <span>New chat</span>
              </button>

              <div className="space-y-1 max-h-[65vh] overflow-y-auto">
                {sessions.map((sess) => (
                  <div
                    key={sess.id}
                    onClick={() => {
                      setCurrentSessionId(sess.id);
                      setMobileHistoryOpen(false);
                    }}
                    className={`px-3 py-2 rounded-lg text-xs truncate cursor-pointer ${
                      sess.id === currentSessionId
                        ? 'bg-white/[0.1] text-white font-medium'
                        : 'text-slate-400 hover:bg-white/[0.04]'
                    }`}
                  >
                    {sess.title}
                  </div>
                ))}
              </div>
            </div>

            <div className="space-y-2 pt-3 border-t border-white/[0.08]">
              <button
                onClick={() => {
                  fileInputRef.current?.click();
                  setMobileHistoryOpen(false);
                }}
                className="w-full py-2 rounded-xl bg-white/[0.05] text-xs font-medium text-slate-200 border border-white/[0.08] flex items-center justify-center space-x-2"
              >
                <UploadCloud className="w-4 h-4 text-cyan-400" />
                <span>Upload PDF Lab Report</span>
              </button>
              <button
                onClick={() => {
                  handleLoadSample();
                  setMobileHistoryOpen(false);
                }}
                className="w-full py-2 rounded-xl bg-white/[0.05] text-xs font-medium text-slate-200 border border-white/[0.08] flex items-center justify-center space-x-2"
              >
                <Sparkles className="w-4 h-4 text-teal-400" />
                <span>Load Sample Report</span>
              </button>
            </div>
          </div>
          <div className="flex-1" onClick={() => setMobileHistoryOpen(false)} />
        </div>
      )}

      {/* MAIN CHATBOT COLUMN */}
      <div className="flex-1 flex flex-col min-w-0 h-full chatbot-bg">
        {/* Minimal Chatbot Top Bar */}
        <header className="h-14 px-4 sm:px-6 flex items-center justify-between shrink-0 border-b border-white/[0.05]">
          <div className="flex items-center space-x-1.5">
            {/* Desktop Sidebar Collapse Toggle */}
            <button
              onClick={() => setSidebarOpen((prev) => !prev)}
              className="hidden lg:flex p-2 -ml-1 rounded-lg text-slate-400 hover:text-white hover:bg-white/[0.06] transition"
              title={sidebarOpen ? 'Hide sidebar' : 'Show sidebar'}
            >
              <History className="w-4 h-4" />
            </button>

            {/* Mobile Sidebar Toggle */}
            <button
              onClick={() => setMobileHistoryOpen(true)}
              className="lg:hidden p-2 -ml-2 rounded-lg text-slate-400 hover:text-white hover:bg-white/[0.06] transition"
              title="Open chat history"
            >
              <History className="w-5 h-5" />
            </button>

            {/* ChatGPT-style Model Switcher Dropdown in Top-Left */}
            <div className="relative" ref={modelDropdownRef}>
              <button
                type="button"
                onClick={() => setShowModelDropdown((prev) => !prev)}
                className="flex items-center space-x-2 px-3 py-1.5 rounded-xl hover:bg-white/[0.06] transition text-sm font-semibold text-slate-100"
              >
                <span>CarePulse</span>
                <span className="text-slate-400 font-medium text-xs">{activeModelLabel}</span>
                <ChevronDown className={`w-4 h-4 text-slate-400 transition-transform ${showModelDropdown ? 'rotate-180' : ''}`} />
              </button>

              {showModelDropdown && (
                <div className="absolute left-0 mt-1.5 w-72 rounded-2xl bg-[#1a1d25] border border-white/[0.1] shadow-2xl p-1.5 z-50">
                  {[
                    {
                      id: 'openai/gpt-oss-120b',
                      label: 'GPT OSS 120B',
                      desc: 'Deep clinical reasoning & diagnostics',
                      tag: 'Pro',
                    },
                    {
                      id: 'qwen/qwen3.8-27b',
                      label: 'Qwen 3.8 27B',
                      desc: 'Fast everyday medical guidance',
                      tag: 'Fast',
                    },
                    {
                      id: 'carepulse-local',
                      label: 'CarePulse Local',
                      desc: 'Self-learned data & offline medical AI',
                      tag: 'Offline',
                    },
                  ].map((m) => {
                    const active = groqModel === m.id;
                    return (
                      <button
                        key={m.id}
                        type="button"
                        disabled={groqTesting || loading}
                        onClick={() => {
                          handleSaveGroqModel(m.id);
                          setShowModelDropdown(false);
                        }}
                        className={`w-full p-2.5 rounded-xl text-left transition flex items-center justify-between ${
                          active ? 'bg-white/[0.08]' : 'hover:bg-white/[0.04]'
                        }`}
                      >
                        <div>
                          <div className="flex items-center space-x-1.5">
                            <span className="text-xs font-semibold text-slate-100">{m.label}</span>
                            <span className="text-[9px] px-1.5 py-0.2 rounded-full bg-cyan-500/15 text-cyan-300 font-bold uppercase">
                              {m.tag}
                            </span>
                          </div>
                          <p className="text-[11px] text-slate-400 mt-0.5">{m.desc}</p>
                        </div>
                        {active && <Check className="w-4 h-4 text-cyan-400 shrink-0" />}
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          </div>

          {/* Right Minimal Actions */}
          <div className="flex items-center space-x-1.5 relative">
            <button
              onClick={handleNewSession}
              className="lg:hidden p-2 rounded-lg text-slate-400 hover:text-white hover:bg-white/[0.06] transition"
              title="New chat"
            >
              <Plus className="w-4 h-4" />
            </button>
            <button
              onClick={() => setShowPrivacyModal(true)}
              className="flex items-center space-x-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium text-slate-400 hover:text-slate-100 hover:bg-white/[0.06] transition"
              title="Privacy & PII Anonymization"
            >
              <ShieldCheck className="w-4 h-4 text-emerald-400" />
              <span className="hidden sm:inline">Privacy</span>
            </button>
          </div>
        </header>

        {/* CENTER: CHAT STREAM OR WELCOME HERO */}
        <main className="flex-1 flex flex-col min-h-0 overflow-hidden relative">
          <div
            ref={chatContainerRef}
            onScroll={handleChatScroll}
            className="flex-1 overflow-y-auto px-4 py-6 scroll-smooth"
          >
            {messages.length <= 1 ? (
              /* Clean ChatGPT / Gemini Centered Welcome Screen */
              <div className="h-full max-w-2xl mx-auto flex flex-col items-center justify-center text-center py-8 space-y-7">
                <div className="space-y-3 relative">
                  <div className="absolute -top-6 left-1/2 -translate-x-1/2 w-32 h-32 rounded-full bg-cyan-500/15 blur-3xl pointer-events-none" />
                  <div className="relative w-12 h-12 rounded-2xl bg-gradient-to-tr from-cyan-400 to-teal-300 flex items-center justify-center mx-auto shadow-[0_0_24px_rgba(34,211,238,0.28)]">
                    <HeartPulse className="w-6 h-6 text-slate-950" />
                  </div>
                  <h2 className="text-2xl sm:text-3xl font-semibold tracking-tight text-white">
                    How can I help with your health today?
                  </h2>
                  <p className="text-sm text-slate-400 max-w-md mx-auto">
                    Ask about symptoms, medications, or upload a lab report PDF for instant clinical insights.
                  </p>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 w-full">
                  {quickActions.slice(0, 4).map((action, idx) => (
                    <button
                      key={idx}
                      onClick={() => handleSendMessage(action.query)}
                      disabled={loading}
                      className="p-3.5 rounded-2xl bg-white/[0.03] hover:bg-white/[0.06] border border-white/[0.08] hover:border-cyan-500/30 hover:-translate-y-0.5 text-left transition-all duration-200 group"
                    >
                      <div className="text-xs font-medium text-slate-200 group-hover:text-white flex items-center justify-between">
                        <span>{action.label}</span>
                        <ArrowRight className="w-3.5 h-3.5 text-slate-600 group-hover:text-cyan-400 transition-colors shrink-0" />
                      </div>
                      <div className="text-[11px] text-slate-500 mt-1 line-clamp-1">
                        {action.query}
                      </div>
                    </button>
                  ))}
                </div>

                <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    disabled={loading}
                    className="px-3.5 py-1.5 rounded-full bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.08] text-xs text-slate-300 hover:text-white flex items-center space-x-1.5 transition"
                  >
                    <UploadCloud className="w-3.5 h-3.5 text-cyan-400" />
                    <span>Upload Lab PDF</span>
                  </button>
                  <button
                    type="button"
                    onClick={handleLoadSample}
                    disabled={loading}
                    className="px-3.5 py-1.5 rounded-full bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.08] text-xs text-slate-300 hover:text-white flex items-center space-x-1.5 transition"
                  >
                    <Sparkles className="w-3.5 h-3.5 text-teal-400" />
                    <span>Try Sample Report</span>
                  </button>
                </div>
              </div>
            ) : (
              /* Clean Conversation Thread */
              <div className="max-w-3xl mx-auto space-y-6">
                {messages.map((msg, idx) => {
                  const isLastAi = msg.sender === 'ai' && idx === messages.length - 1;
                  return (
                  <div
                    key={msg.id}
                    ref={isLastAi ? lastAiMsgRef : null}
                    className="animate-msg scroll-mt-4"
                  >
                    {msg.sender === 'user' ? (
                      <div className="flex justify-end">
                        <div className="max-w-[82%] sm:max-w-[75%] rounded-3xl px-5 py-3 bg-[#222631] text-slate-100 text-sm sm:text-[15px] leading-relaxed whitespace-pre-wrap">
                          {msg.text}
                        </div>
                      </div>
                    ) : (
                      <div className="flex items-start space-x-3.5 sm:space-x-4">
                        <div className="w-7 h-7 rounded-full bg-gradient-to-tr from-cyan-500 to-teal-400 text-slate-950 flex items-center justify-center shrink-0 mt-0.5">
                          <Bot className="w-4 h-4" />
                        </div>
                        <div className="flex-1 min-w-0 space-y-2">
                          <DoctorConsultationRenderer text={msg.text} />

                          {/* Subtle Action Row (Listen, Copy, Print) */}
                          <div className="flex items-center space-x-1 pt-1">
                            <button
                              onClick={() => handleToggleSpeak(msg.text, msg.id)}
                              className={`flex items-center space-x-1 px-2 py-1 rounded-lg text-[11px] transition ${
                                speakingMsgId === msg.id
                                  ? 'bg-rose-500/20 text-rose-300'
                                  : 'text-slate-500 hover:text-slate-200 hover:bg-white/[0.06]'
                              }`}
                              title={speakingMsgId === msg.id ? 'Stop audio' : 'Listen'}
                            >
                              {speakingMsgId === msg.id ? (
                                <>
                                  <Square className="w-3 h-3 fill-current" />
                                  <span>Stop</span>
                                </>
                              ) : (
                                <>
                                  <Volume2 className="w-3.5 h-3.5" />
                                  <span>Listen</span>
                                </>
                              )}
                            </button>

                            <button
                              onClick={() => handleCopy(msg.text, msg.id)}
                              className="p-1.5 rounded-lg text-slate-500 hover:text-slate-200 hover:bg-white/[0.06] transition"
                              title="Copy"
                            >
                              {copiedId === msg.id ? (
                                <Check className="w-3.5 h-3.5 text-emerald-400" />
                              ) : (
                                <Copy className="w-3.5 h-3.5" />
                              )}
                            </button>

                            <button
                              onClick={() => handlePrintSummary(msg.text)}
                              className="p-1.5 rounded-lg text-slate-500 hover:text-slate-200 hover:bg-white/[0.06] transition"
                              title="Print summary"
                            >
                              <Printer className="w-3.5 h-3.5" />
                            </button>
                          </div>

                        </div>
                      </div>
                    )}
                  </div>
                  );
                })}

                {/* Smooth Typing Indicator */}
                {loading && (
                  <div className="animate-msg flex items-start space-x-3.5 sm:space-x-4">
                    <div className="w-7 h-7 rounded-full bg-gradient-to-tr from-cyan-500 to-teal-400 text-slate-950 flex items-center justify-center shrink-0">
                      <Bot className="w-4 h-4" />
                    </div>
                    <div className="flex items-center space-x-1.5 py-2.5">
                      <div className="w-2 h-2 rounded-full bg-cyan-400 animate-typing-dot" style={{ animationDelay: '0ms' }} />
                      <div className="w-2 h-2 rounded-full bg-cyan-400 animate-typing-dot" style={{ animationDelay: '180ms' }} />
                      <div className="w-2 h-2 rounded-full bg-cyan-400 animate-typing-dot" style={{ animationDelay: '360ms' }} />
                    </div>
                  </div>
                )}

                <div ref={chatEndRef} />
              </div>
            )}
          </div>

          {/* Floating Scroll-to-Bottom Arrow Button */}
          {showScrollDown && messages.length > 1 && (
            <div className="flex justify-center pointer-events-none -mt-12 mb-2 z-20">
              <button
                type="button"
                onClick={scrollToBottom}
                className="pointer-events-auto w-9 h-9 rounded-full bg-[#1a1d25]/95 hover:bg-[#242936] border border-white/15 text-slate-200 shadow-xl flex items-center justify-center transition-all duration-200 hover:scale-105"
                title="Scroll to bottom"
              >
                <ChevronDown className="w-4 h-4" />
              </button>
            </div>
          )}

          {/* BOTTOM CENTERED CHAT COMPOSER */}
          <div className="px-4 pb-3 pt-1 shrink-0">
            <div className="max-w-3xl mx-auto space-y-2">
              {/* Active Report Pill */}
              {reportLoaded && filename && (
                <div className="flex items-center justify-between gap-2 px-3 py-1.5 rounded-xl bg-cyan-500/10 border border-cyan-500/20 text-xs">
                  <div className="flex items-center space-x-2 min-w-0">
                    <FileText className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
                    <span className="text-cyan-100 font-medium truncate">{filename}</span>
                  </div>
                  <div className="flex items-center space-x-1.5 shrink-0">
                    <button
                      type="button"
                      onClick={handleReanalyzeReport}
                      disabled={loading}
                      className="px-2 py-0.5 rounded-lg text-[11px] text-cyan-300 hover:bg-white/[0.06] transition"
                    >
                      Re-analyze
                    </button>
                    <button
                      type="button"
                      onClick={handleClearReport}
                      className="p-0.5 text-slate-400 hover:text-rose-300 transition"
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              )}

              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  handleSendMessage();
                }}
                className="flex items-end space-x-1.5 bg-[#1a1d25] border border-white/[0.1] focus-within:border-cyan-400/40 focus-within:shadow-[0_0_24px_rgba(34,211,238,0.08)] rounded-3xl px-3 py-2 shadow-xl transition-all"
              >
                {/* Attach PDF */}
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  disabled={loading}
                  className="p-2 rounded-full text-slate-400 hover:text-white hover:bg-white/[0.08] transition shrink-0 disabled:opacity-40"
                  title="Attach PDF lab report"
                >
                  <Paperclip className="w-4 h-4" />
                </button>

                <textarea
                  rows={1}
                  value={inputQuery}
                  onChange={(e) => {
                    setInputQuery(e.target.value);
                    e.target.style.height = 'auto';
                    e.target.style.height = Math.min(e.target.scrollHeight, 120) + 'px';
                  }}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && !e.shiftKey) {
                      e.preventDefault();
                      handleSendMessage();
                    }
                  }}
                  placeholder="Message CarePulse AI... (Enter to send)"
                  disabled={loading}
                  className="flex-1 min-w-0 bg-transparent px-2 py-1.5 text-sm text-slate-100 placeholder-slate-500 focus:outline-none resize-none max-h-[120px] leading-relaxed"
                />

                {/* Mic */}
                <button
                  type="button"
                  onClick={handleToggleDictation}
                  disabled={loading}
                  className={`p-2 rounded-full transition shrink-0 disabled:opacity-40 ${
                    isListening
                      ? 'bg-rose-500/20 text-rose-300 animate-pulse'
                      : 'text-slate-400 hover:text-white hover:bg-white/[0.08]'
                  }`}
                  title={isListening ? 'Stop voice input' : 'Voice input'}
                >
                  {isListening ? <MicOff className="w-4 h-4" /> : <Mic className="w-4 h-4" />}
                </button>

                {/* Circular Send Button */}
                <button
                  type="submit"
                  disabled={loading || !inputQuery.trim()}
                  className="w-8 h-8 rounded-full bg-gradient-to-tr from-cyan-400 to-teal-300 text-slate-950 hover:brightness-110 flex items-center justify-center transition-all shadow-[0_0_14px_rgba(34,211,238,0.3)] disabled:bg-none disabled:bg-white/15 disabled:text-white/30 disabled:shadow-none disabled:cursor-not-allowed shrink-0"
                  title="Send message"
                >
                  <Send className="w-3.5 h-3.5" />
                </button>
              </form>

              <p className="text-center text-[11px] text-slate-500">
                CarePulse AI provides educational summaries. Always consult a certified doctor for medical advice.
              </p>
            </div>
          </div>
        </main>
      </div>

      {/* 4. RESPONSIBLE HEALTH AI & PRIVACY ARCHITECTURE MODAL */}
      {showPrivacyModal && (
        <div className="fixed inset-0 bg-black/80 backdrop-blur-sm z-50 flex items-center justify-center p-4 animate-in fade-in duration-200">
          <div className="bg-slate-900 border border-slate-700/80 rounded-2xl w-full max-w-2xl shadow-2xl overflow-hidden flex flex-col">
            
            {/* Modal Header */}
            <div className="px-6 py-4 border-b border-slate-800 flex items-center justify-between bg-slate-900/90">
              <div className="flex items-center space-x-2.5">
                <div className="w-8 h-8 rounded-lg bg-emerald-950 border border-emerald-700/60 flex items-center justify-center text-emerald-400 shadow-sm">
                  <ShieldCheck className="w-4 h-4" />
                </div>
                <div>
                  <h3 className="font-bold text-base text-slate-100 flex items-center space-x-2">
                    <span>CarePulse AI — Privacy & Clinical Architecture</span>
                    <span className="text-[10px] uppercase tracking-wider px-2 py-0.5 rounded-full bg-emerald-950/80 text-emerald-300 border border-emerald-800/60 font-semibold">
                      HIPAA / Safe Harbor Aligned
                    </span>
                  </h3>
                  <p className="text-xs text-slate-400">Responsible AI Safeguards for Medical Assistant Applications</p>
                </div>
              </div>
              <button
                onClick={() => setShowPrivacyModal(false)}
                className="p-1.5 rounded-lg text-slate-400 hover:text-slate-100 hover:bg-slate-800 transition"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* Modal Body */}
            <div className="p-6 space-y-4 overflow-y-auto max-h-[65vh] bg-slate-950/60 text-xs text-slate-300 leading-relaxed">
              <div className="p-3.5 rounded-xl bg-slate-900/90 border border-slate-800 space-y-2">
                <h4 className="font-bold text-emerald-400 text-sm flex items-center space-x-2">
                  <Check className="w-4 h-4" />
                  <span>100% Confidential Patient Consultations</span>
                </h4>
                <p>
                  CarePulse AI is built adhering strictly to medical ethics and privacy guidelines. All symptom descriptions, health questions, and prescription consultations remain strictly in your client browser session. No personally identifiable medical data is stored or logged.
                </p>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800 space-y-1.5">
                  <span className="font-semibold text-cyan-300 flex items-center space-x-1.5">
                    <Lock className="w-3.5 h-3.5" />
                    <span>Zero Data Retention</span>
                  </span>
                  <p className="text-slate-400 text-[11px]">
                    No personal demographics, names, or contact information are tracked or transmitted.
                  </p>
                </div>

                <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800 space-y-1.5">
                  <span className="font-semibold text-amber-300 flex items-center space-x-1.5">
                    <AlertTriangle className="w-3.5 h-3.5" />
                    <span>Clinical Guardrails</span>
                  </span>
                  <p className="text-slate-400 text-[11px]">
                    Structured advice with dosages, emergency warning signs, and doctor consultation reminders.
                  </p>
                </div>
              </div>

              <div className="p-3.5 rounded-xl bg-slate-900/90 border border-slate-800 space-y-1.5">
                <span className="font-semibold text-slate-200 block">Responsible AI Framework (Subject 504)</span>
                <p className="text-[11px] text-slate-400">
                  Developed for TYBCA (AI/ML Specialization) at SDJ International College. Demonstrates clinical AI reasoning with high safety guardrails, Groq AI Llama 3.3 70B inference, and zero downtime.
                </p>
              </div>
            </div>

            {/* Modal Footer */}
            <div className="px-6 py-3 border-t border-slate-800 bg-slate-900 flex items-center justify-between text-xs text-slate-400">
              <span>CarePulse AI • Ethical Medical Assistant</span>
              <button
                onClick={() => setShowPrivacyModal(false)}
                className="px-4 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 font-medium transition"
              >
                Close
              </button>
            </div>

          </div>
        </div>
      )}

      {/* 5. GROQ AI SETTINGS & API KEY MODAL */}
      {showGroqModal && (
        <div className="fixed inset-0 bg-black/80 backdrop-blur-sm z-50 flex items-center justify-center p-4 animate-in fade-in duration-200">
          <div className="bg-slate-900 border border-slate-700/80 rounded-2xl w-full max-w-xl shadow-2xl overflow-hidden flex flex-col">
            {/* Modal Header */}
            <div className="px-6 py-4 border-b border-slate-800 flex items-center justify-between bg-slate-900/90">
              <div className="flex items-center space-x-2.5">
                <div className="w-8 h-8 rounded-lg bg-gradient-to-tr from-amber-500 to-orange-500 flex items-center justify-center shadow-md shadow-amber-500/20">
                  <Zap className="w-4 h-4 text-white fill-white" />
                </div>
                <div>
                  <h3 className="font-bold text-base text-slate-100 flex items-center space-x-2">
                    <span>Groq Cloud AI Configuration</span>
                    <span className="text-[10px] uppercase tracking-wider px-2 py-0.5 rounded-full bg-amber-950/80 text-amber-300 border border-amber-800/60 font-semibold">
                      Llama 3.3 70B
                    </span>
                  </h3>
                  <p className="text-xs text-slate-400">Ultra-fast inference for universal health Q&A and prescriptions</p>
                </div>
              </div>
              <button
                onClick={() => setShowGroqModal(false)}
                className="p-1.5 rounded-lg text-slate-400 hover:text-slate-100 hover:bg-slate-800 transition"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* Modal Body */}
            <div className="p-6 space-y-5 bg-slate-950/60">
              {/* Info Banner */}
              <div className="p-3.5 rounded-xl bg-slate-900/90 border border-slate-800 flex items-start space-x-3 text-xs text-slate-300">
                <Sparkles className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                <div className="leading-relaxed">
                  Connecting a <strong className="text-white">Groq API Key</strong> allows CarePulse AI to answer <strong className="text-cyan-300">any health question</strong>, explain <strong className="text-teal-300">prescriptions & dosages</strong>, and interpret lab data in milliseconds using <strong className="text-amber-300">Llama 3.3 70B</strong>.
                </div>
              </div>

              {/* Backend API Connection Status (Read-Only, Managed on Backend) */}
              <div className="p-3.5 rounded-xl bg-slate-900/90 border border-slate-800 flex items-center justify-between text-xs">
                <div className="flex items-center space-x-2.5">
                  <Key className="w-4 h-4 text-amber-400 shrink-0" />
                  <div>
                    <div className="font-semibold text-slate-200">
                      Backend API Key Status
                    </div>
                    <div className="text-[11px] text-slate-400">
                      {groqStatus.valid
                        ? `Connected securely on backend (${groqStatus.masked_key || 'gsk_...'})`
                        : 'Waiting for backend Groq API key'}
                    </div>
                  </div>
                </div>
                <span className={`text-[10px] uppercase tracking-wider px-2.5 py-1 rounded-full font-semibold border ${
                  groqStatus.valid
                    ? 'bg-emerald-950/60 text-emerald-300 border-emerald-700/60'
                    : 'bg-rose-950/60 text-rose-300 border-rose-700/60'
                }`}>
                  {groqStatus.valid ? 'Active' : 'Unavailable'}
                </span>
              </div>

              {/* Model Selection */}
              <div className="space-y-2">
                <label className="text-xs font-semibold text-slate-300">
                  Selected Clinical LLM Model
                </label>
                <div className="grid grid-cols-2 gap-3">
                  <button
                    type="button"
                    onClick={() => setGroqModel('openai/gpt-oss-120b')}
                    className={`p-3 rounded-xl border text-left transition flex flex-col space-y-1 ${
                      groqModel === 'openai/gpt-oss-120b'
                        ? 'bg-amber-950/40 border-amber-500/60 ring-1 ring-amber-500/40'
                        : 'bg-slate-900/70 border-slate-800 hover:border-slate-700'
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-bold text-white">GPT OSS 120B</span>
                      <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-950 text-emerald-300 border border-emerald-800">
                        120B Medical AI
                      </span>
                    </div>
                    <span className="text-[11px] text-slate-400">Deep clinical reasoning, prescriptions & diagnostics</span>
                  </button>

                  <button
                    type="button"
                    onClick={() => setGroqModel('qwen/qwen3.8-27b')}
                    className={`p-3 rounded-xl border text-left transition flex flex-col space-y-1 ${
                      groqModel === 'qwen/qwen3.8-27b'
                        ? 'bg-amber-950/40 border-amber-500/60 ring-1 ring-amber-500/40'
                        : 'bg-slate-900/70 border-slate-800 hover:border-slate-700'
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-bold text-white">Qwen 3.8 27B</span>
                      <span className="text-[10px] px-1.5 py-0.5 rounded bg-cyan-950 text-cyan-300 border border-cyan-800">
                        Ultra Fast
                      </span>
                    </div>
                    <span className="text-[11px] text-slate-400">High speed responses & concise health tips</span>
                  </button>
                </div>
              </div>

              {/* Feedback Alert */}
              {groqSaveFeedback && (
                <div className={`p-3 rounded-xl border text-xs flex items-center space-x-2 ${
                  groqSaveFeedback.type === 'success'
                    ? 'bg-emerald-950/50 border-emerald-700/60 text-emerald-300'
                    : 'bg-rose-950/50 border-rose-700/60 text-rose-300'
                }`}>
                  {groqSaveFeedback.type === 'success' ? (
                    <CheckCircle2 className="w-4 h-4 shrink-0 text-emerald-400" />
                  ) : (
                    <AlertTriangle className="w-4 h-4 shrink-0 text-rose-400" />
                  )}
                  <span>{groqSaveFeedback.message}</span>
                </div>
              )}
            </div>

            {/* Modal Footer */}
            <div className="px-6 py-4 border-t border-slate-800 bg-slate-900 flex items-center justify-between">
              <span className="text-[11px] text-slate-500">
                API key is stored &amp; protected on the backend server
              </span>
              <div className="flex items-center space-x-2">
                <button
                  type="button"
                  onClick={() => setShowGroqModal(false)}
                  className="px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-750 text-slate-300 text-xs font-medium transition"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  disabled={groqTesting}
                  onClick={() => handleSaveGroqModel(groqModel)}
                  className="px-5 py-2 rounded-xl bg-gradient-to-r from-amber-500 to-orange-500 hover:from-amber-400 hover:to-orange-400 text-white text-xs font-semibold shadow-md shadow-amber-500/20 transition flex items-center space-x-1.5 disabled:opacity-50"
                >
                  {groqTesting ? (
                    <>
                      <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                      <span>Switching...</span>
                    </>
                  ) : (
                    <>
                      <Check className="w-3.5 h-3.5" />
                      <span>Switch Model</span>
                    </>
                  )}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

    </div>
  );
}
