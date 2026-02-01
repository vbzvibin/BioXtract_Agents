# --- VERY IMPORTANT: Environment Troubleshooting ---
# This script uses the official OpenAI library to connect to the standard OpenAI API.
#
# 1. Create a New, Clean Environment:
# - python -m venv venv
#
# 2. Activate the New Environment:
# - Windows: .\venv\Scripts\activate
# - macOS/Linux: source venv/bin/activate
#
# 3. Install Simplified Packages:
# - pip install streamlit pandas openai openpyxl python-dotenv
#
# 4. Create a .env file with your OpenAI API key.
#
# --- .env file contents ---
# # For Standard OpenAI (GPT-4o, etc.)
# OPENAI_API_KEY="sk-..."
# --- End of .env file ---
#
# 5. Run the App:
# - streamlit run your_script_name.py
# ----------------------------------------------------

import streamlit as st
import pandas as pd
import json
import re
import os
import re
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI # Use the standard OpenAI library

from medical_agents import run_biomedical_agents

# Load environment variables from .env file
load_dotenv()

def mask_phi(text):
    """
    Strictly defined PHI De-identification for 7 specific categories:
    1. Full Name
    2. Address (Street, City, ZIP)
    3. Phone Numbers
    4. Email
    5. Date of Birth (DOB)
    6. SSN
    7. Aadhaar/Passport/DL
    """
    if not text: return ""

    def asterisk_mask(match):
        return '*' * len(match.group(0))

    # 1. Names (Full Name)
    text = re.sub(r'(?i)(Name|Patient|Individual|User):\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)', 
                  lambda m: f"{m.group(1)}: {'*' * len(m.group(2).strip())}", text)
    
    # Catch unlabelled names (Heuristic: Two/Three capitalized words)
    medical_prefixes = {"Acute", "Chronic", "Diabetes", "Hypertension", "Alzheimer", "Alzheimers", 
                        "Stroke", "Kidney", "Inpatient", "Hospitalized", "Discharge", "Admission",
                        "Family", "Social", "Medical", "Physical", "Clinical", "Laboratory", "Basal"}
    
    def unlabelled_name_mask(match):
        name_candidate = match.group(0)
        first_word = name_candidate.split()[0]
        if first_word in medical_prefixes:
            return name_candidate
        return '*' * len(name_candidate)

    text = re.sub(r'\b[A-Z][a-z]+\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b', unlabelled_name_mask, text)
    
    # 2. Address (Street, City, ZIP)
    text = re.sub(r'\b\d{5}(?:-\d{4})?\b', asterisk_mask, text) # ZIP
    text = re.sub(r'\d+\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:Street|St|Road|Rd|Avenue|Ave|Lane|Ln|Drive|Dr|Court|Ct|Circle|Cir)', 
                  asterisk_mask, text, flags=re.IGNORECASE) # Street
    
    # 3. Phone numbers
    phone_pattern = r'\+?\d[\d -]{8,12}\d'
    text = re.sub(phone_pattern, asterisk_mask, text)
    
    # 4. Email address
    email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    text = re.sub(email_pattern, asterisk_mask, text)
    
    # 5. Date of Birth (DOB) - Mask ONLY if labeled as DOB/Date of Birth
    text = re.sub(r'(?i)(DOB|Date of Birth):\s*(\b(?:\d{1,2}[-/](?:[A-Za-z]{3}|\d{1,2})[-/]\d{2,4}|\d{4}[-/]\d{1,2}[-/]\d{1,2})\b)',
                  lambda m: f"{m.group(1)}: {'*' * len(m.group(2))}", text)
    
    # 6. Social Security number (SSN)
    text = re.sub(r'\b\d{3}-\d{2}-\d{4}\b', asterisk_mask, text)
    
    # 7. Aadhaar / Passport / Driver’s license numbers
    # Aadhaar (12 digits)
    text = re.sub(r'\b\d{4}\s\d{4}\s\d{4}\b', asterisk_mask, text)
    # Passport (Generic Pattern: Letter + 7 digits or similar)
    text = re.sub(r'\b[A-Z]\d{7,8}\b', asterisk_mask, text)
    # Generic license label catch
    text = re.sub(r'(?i)(License|Passport|Aadhaar):\s*([\w-]+)',
                  lambda m: f"{m.group(1)}: {'*' * len(m.group(2))}", text)

    return text

def mask_chars(s):
    """Replaces each character with an asterisk, maintaining length."""
    if s is None: return ""
    s_str = str(s)
    return '*' * len(s_str)

        # --- FIX: MOVED PROMPTS INSIDE __init__ ---

# Multi-agent system handles extraction and coding.


def process_and_flatten_results(result_json, record_id, full_text):
    """
    Transforms the nested JSON into a flat list of entities suitable for a DataFrame.
    """
    flat_list = []
    patient_info = result_json.get("Patient_Information", {})
    patient_name = patient_info.get("Name")
    patient_age = patient_info.get("Age")
    patient_gender = patient_info.get("Gender")

    timeline = result_json.get("Clinical_Timeline", {})
    admission_date = timeline.get("Admission_Date")
    discharge_date = timeline.get("Discharge_Date")

    base_info = {
        "Record_ID": record_id,
        "Full_Text": full_text,
        "Patient_Name": patient_name,
        "Patient_Age": patient_age,
        "Patient_Gender": patient_gender
    }

    # Add single-value fields first
    if result_json.get("Chief_Complaint"):
        flat_list.append({
            **base_info,
            "Category": "Chief Complaint",
            "Term": result_json["Chief_Complaint"],
            "Details": ''
        })

    # Process categories
    entity_categories = [
        "Administrative", "Clinical_Findings", "Medications", "Procedures_and_Imaging",
        "Lab_Results_and_Vitals", "Allergies", "Social_History", "Family_History",
        "Medical_Devices", "Healthcare_Context", "Clinical_Decision_Support"
    ]

    for category in entity_categories:
        if category in result_json and isinstance(result_json[category], list):
            for entity in result_json[category]:
                if isinstance(entity, dict):
                    entity_row = {**base_info}
                    entity_row["Category"] = category.replace('_', ' ')
                    
                    # Core Clinical Data - Renamed to 'Term' per image
                    entity_row["Term"] = entity.get("Term", entity.get("alert", "N/A"))
                    
                    # Extract individual codes into separate columns as seen in image
                    for code_key in ["SNOMED_CT_Code", "ICD10_Code", "RxNorm_Code", "LOINC_Code", "CPT_Code", "CUI_Code"]:
                        entity_row[code_key] = entity.get(code_key, "")

                    # Extract Severity and Certainty
                    entity_row["Severity"] = entity.get("Severity", "")
                    entity_row["Certainty"] = entity.get("Certainty", "")

                    # Extract Modifiers / Details
                    modifiers = entity.get('Modifiers', {})
                    if not modifiers and category == "Clinical_Decision_Support":
                         entity_row["Details"] = f"Priority: {entity.get('priority', 'Medium')} | {entity.get('rationale', '')}"
                    elif isinstance(modifiers, dict):
                        # Store modifiers in a readable string in the Details column
                        mod_parts = [f"{k}: {v}" for k, v in modifiers.items() if v]
                        entity_row["Details"] = ", ".join(mod_parts)
                    else:
                        entity_row["Details"] = ""
                    
                    # Capture the specific date of this occurrence
                    entity_row["Occurrence_Date"] = entity.get("Occurrence_Date", "")
                    
                    flat_list.append(entity_row)
    # Handle presence check results from the multi-agent system
    presence_checks = result_json.get("Presence_Check", [])
    for check in presence_checks:
        presence_row = {**base_info}
        status = "PRESENT" if check.get("present") else "ABSENT"
        presence_row["Category"] = "Verification"
        presence_row["Term"] = f"{check.get('term')} ({status})"
        presence_row["Details"] = f"{check.get('reason', 'N/A')} | Severity: {check.get('severity', 'Low')}"
        flat_list.append(presence_row)

    return flat_list


def main():
    st.set_page_config(page_title="BioXtract | Advanced Clinical Intelligence", layout="wide", initial_sidebar_state="expanded")

    # Custom CSS for a Premium, Futuristic Look
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Outfit:wght@500;700&display=swap');
    
    :root {
        --primary: #6366f1;
        --secondary: #a855f7;
        --bg: #0f172a;
        --card: rgba(30, 41, 59, 0.7);
        --text: #f8fafc;
    }

    .stApp {
        background-color: var(--bg);
        color: var(--text);
        font-family: 'Inter', sans-serif;
    }

    .main-title {
        font-family: 'Outfit', sans-serif;
        font-size: 3.5rem;
        font-weight: 700;
        text-align: center;
        background: linear-gradient(135deg, #818cf8 0%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }

    .sub-title {
        text-align: center;
        color: #94a3b8;
        font-size: 1.2rem;
        margin-bottom: 3rem;
    }

    /* Card-like containers using glassmorphism */
    div.stButton > button {
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
        color: white;
        border: none;
        padding: 0.6rem 2rem;
        border-radius: 12px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4);
    }
    
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.6);
        border: none;
        color: white;
    }

    .stTextArea textarea {
        background-color: #1e293b !important;
        border: 1px solid #334155 !important;
        color: #f8fafc !important;
        border-radius: 12px !important;
    }

    .stTextInput input {
        background-color: #1e293b !important;
        border: 1px solid #334155 !important;
        color: #f8fafc !important;
        border-radius: 12px !important;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #020617 !important;
        border-right: 1px solid #1e293b;
    }

    .cds-card {
        background: rgba(30, 41, 59, 0.5);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        backdrop-filter: blur(10px);
    }

    .priority-low { border-left: 5px solid #3b82f6; }

    /* ChatGPT style Narrative */
    .chat-bubble {
        background-color: #0f172a;
        color: #e2e8f0;
        padding: 24px;
        border-radius: 12px;
        border: 1px solid #1e293b;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
        line-height: 1.625;
        font-size: 1.05rem;
    }
    .chat-bubble h1, .chat-bubble h2, .chat-bubble h3 {
        color: #6366f1;
        margin-top: 1.5rem;
        margin-bottom: 0.75rem;
    }
    .chat-bubble p {
        margin-bottom: 1rem;
    }
    .chat-bubble li {
        margin-bottom: 0.5rem;
    }

    </style>
    
    <div class="main-title">BioXtract</div>
    <div class="sub-title">Advanced Multi-Agent Clinical Extraction & Decision Support</div>
    """, unsafe_allow_html=True)

    if 'all_entities' not in st.session_state:
        st.session_state.all_entities = []
    if 'record_counter' not in st.session_state:
        st.session_state.record_counter = 1
    if 'source_texts' not in st.session_state:
        st.session_state.source_texts = {}
    if 'cds_recommendations' not in st.session_state:
        st.session_state.cds_recommendations = None
    if 'last_agent_result' not in st.session_state:
        st.session_state.last_agent_result = None
    if 'current_text' not in st.session_state:
        st.session_state.current_text = ""
    if 'phi_masked_results' not in st.session_state:
        st.session_state.phi_masked_results = False

    with st.sidebar:
        st.header("⚙️ Configuration")
        st.info("This app uses the OpenAI API (gpt-4o). Ensure your `OPENAI_API_KEY` is in your `.env` file.")
        
        # --- REMOVED: Model choice radio button is no longer needed ---
        # model_choice = st.radio(...)

        st.markdown("---")

        st.header("Batch Processing")
        uploaded_file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx"])

        if uploaded_file:
            try:
                df_upload = pd.read_csv(uploaded_file) if uploaded_file.name.endswith('.csv') else pd.read_excel(uploaded_file)
                text_column = st.selectbox("Which column contains the medical text?", df_upload.columns)

                if st.button("Process Uploaded File", type="primary"):
                    total_rows = len(df_upload)
                    progress_bar = st.progress(0, text="Initializing batch processing...")
                    try:
                        for index, row in df_upload.iterrows():
                            # --- Use Multi-Agent System ---
                            progress_text = f"Agentic Processing record {index + 1} of {total_rows}..."
                            progress_bar.progress((index + 1) / total_rows, text=progress_text)

                            input_text_batch = str(row[text_column])
                            if not input_text_batch.strip(): continue

                            result = run_biomedical_agents(input_text_batch)

                            if result:
                                record_id = st.session_state.record_counter
                                flat_entities = process_and_flatten_results(result, record_id, input_text_batch)
                                st.session_state.all_entities.extend(flat_entities)
                                st.session_state.source_texts[record_id] = input_text_batch
                                st.session_state.record_counter += 1
                            else:
                                st.warning(f"Agents failed to process record at index {index}. Skipping.")

                        progress_bar.empty()
                        st.success("✅ Batch processing complete!")
                        st.rerun()

                    except ValueError as e:
                        st.error(f"Configuration Error: {e}")
                        if 'progress_bar' in locals():
                            progress_bar.empty()

                    except Exception as e:
                        st.error(f"An error occurred during processing: {e}")
                        if 'progress_bar' in locals():
                            progress_bar.empty()
            
            except Exception as e:
                st.error(f"An error occurred while reading the file: {e}")

        st.markdown("---")
        st.info("Use this button to clear all processed data.")
        if st.button("Clear All Data"):
            st.session_state.all_entities = []
            st.session_state.record_counter = 1
            st.session_state.source_texts = {}
            st.session_state.cds_recommendations = None
            st.session_state.last_agent_result = None
            st.rerun()

    # Main Area: Analysis Input
    with st.container():
        st.markdown('<div class="cds-card">', unsafe_allow_html=True)
        st.subheader("🏥 Clinical Data Input")
        
        sample_text = """John M. Carter is a male patient (DOB 14-Feb-1953, MRN 458923), married, retired electrical engineer, primary language English, with a documented allergy to penicillin causing rash, who has been followed longitudinally at this hospital system since 2020. The patient has a known medical history of Type 2 diabetes mellitus, hypertension, hyperlipidemia, Alzheimer’s disease, chronic kidney disease stage 2, and prior ischemic stroke. He is a former smoker with a 20 pack-year history who quit approximately 15 years ago, drinks alcohol occasionally, denies illicit drug use, and lives with his spouse, requiring assistance with activities of daily living due to cognitive decline.

The first encounter during this period occurred on 17-Aug-2020, when the patient presented to the internal medicine clinic for routine follow-up of diabetes and hypertension. On arrival, vital signs were recorded and showed temperature 36.6°C, blood pressure 154/92 mmHg, heart rate 78 beats per minute, respiratory rate 16 breaths per minute, oxygen saturation 98% on room air, and weight 82 kg. The patient was alert but mildly forgetful, oriented to person and place but intermittently confused about dates. Cardiovascular examination revealed regular rate and rhythm without murmurs. Lung examination was clear bilaterally. Abdomen was soft and non-tender. Neurological examination showed no focal deficits. Laboratory investigations demonstrated fasting blood glucose of 182 mg/dL, HbA1c of 8.1%, creatinine 1.3 mg/dL, blood urea nitrogen 28 mg/dL, sodium 136 mmol/L, potassium 4.4 mmol/L, hemoglobin 12.8 g/dL, and LDL cholesterol 138 mg/dL. Medications were reviewed and reconciled. Metformin was continued at 1000 mg twice daily, amlodipine was continued at 10 mg daily, atorvastatin was continued at 40 mg nightly, aspirin 81 mg daily was continued for secondary stroke prevention, and donepezil was continued at 10 mg daily. The patient was counseled on medication adherence, diet, and blood pressure monitoring, and advised to return for routine follow-up.

The second documented encounter occurred on 09-Nov-2022, when the patient presented to the neurology clinic accompanied by his spouse for worsening memory impairment and functional decline. Vital signs at this visit showed temperature 36.8°C, blood pressure 148/88 mmHg, heart rate 74 beats per minute, respiratory rate 16 breaths per minute, and oxygen saturation 97% on room air. On examination, the patient appeared cooperative but required frequent redirection. Neurological examination revealed impaired short-term memory, slowed speech, and difficulty with executive tasks. Motor strength was 5/5 in all extremities, and gait was slow but stable. MMSE score was documented as 18/30, consistent with progression to moderate-stage Alzheimer’s disease. MRI of the brain was reviewed and demonstrated progressive cortical atrophy with chronic microvascular ischemic changes, without acute infarct or hemorrhage. Laboratory results showed HbA1c of 8.6%, creatinine 1.4 mg/dL, and normal electrolytes. Medications were reviewed, and memantine 10 mg twice daily was initiated in addition to ongoing donepezil therapy. Diabetes medications, including metformin and insulin glargine, were continued without change. The spouse was counseled extensively regarding disease progression, safety, and the need for increased supervision at home.

The third encounter occurred on 23-Jun-2024, when the patient presented to the emergency department with fever and increased confusion for one day. On arrival, vital signs showed temperature 38.1°C, blood pressure 162/96 mmHg, heart rate 94 beats per minute, respiratory rate 20 breaths per minute, oxygen saturation 96% on room air, and random blood glucose of 244 mg/dL. Physical examination revealed an elderly male who was drowsy but arousable, oriented only to self. Cardiovascular examination was regular, lungs were clear to auscultation, abdomen was soft, and there were no focal neurological deficits. Laboratory studies showed white blood cell count 12,800/µL, hemoglobin 12.4 g/dL, sodium 135 mmol/L, potassium 4.5 mmol/L, creatinine 1.4 mg/dL, blood urea nitrogen 30 mg/dL, and elevated C-reactive protein. Urinalysis was negative for infection. Chest X-ray demonstrated mild bilateral basal atelectasis without consolidation. CT scan of the brain showed chronic ischemic changes and cortical atrophy with no acute pathology. The patient was treated with intravenous fluids and acetaminophen, with improvement in temperature and mental status. Medications were reviewed and continued as per home regimen, including metformin, insulin glargine, amlodipine, atorvastatin, donepezil, and memantine. He was discharged after 48 hours of observation with instructions for close outpatient follow-up.

The fourth and most recent encounter occurred on 12-Jan-2026, when the patient was brought to the emergency department with sudden onset severe left frontal headache, right-sided weakness, slurred speech, and acute confusion lasting approximately two hours. There was no associated trauma, seizure activity, or loss of consciousness. On arrival, vital signs showed temperature 38.3°C, blood pressure 178/102 mmHg, heart rate 96 beats per minute, respiratory rate 20 breaths per minute, oxygen saturation 95% on room air, and random blood glucose of 286 mg/dL. The patient was drowsy and disoriented, with a Glasgow Coma Scale score of 12. Neurological examination revealed right-sided hemiparesis with power 3/5, slurred speech, equal and reactive pupils, and a positive Babinski sign on the right. Cardiovascular and respiratory examinations were otherwise unremarkable. Laboratory investigations demonstrated hemoglobin 12.1 g/dL, white blood cell count 14,200/µL, platelet count 210,000/µL, sodium 134 mmol/L, potassium 4.6 mmol/L, blood urea nitrogen 32 mg/dL, creatinine 1.4 mg/dL, HbA1c 8.9%, and elevated inflammatory markers. Non-contrast CT scan of the brain revealed an acute left basal ganglia intracerebral hemorrhage with surrounding edema and approximately 4 mm midline shift. MRI of the brain confirmed the intracerebral hemorrhage along with chronic ischemic changes and cortical atrophy consistent with Alzheimer’s disease. Chest X-ray demonstrated mild bibasal atelectasis, and ECG showed normal sinus rhythm with left ventricular hypertrophy. The patient was admitted to the Neuro-ICU, managed conservatively per neurosurgery recommendations, with strict blood pressure control using intravenous labetalol, insulin therapy for hyperglycemia, levetiracetam for seizure prophylaxis, and acetaminophen for fever. Temperature trended down over subsequent days, and neurological status remained fluctuating. He was discharged on 20-Jan-2026 to an inpatient rehabilitation facility in guarded condition with continuation of chronic medications and plans for physical and speech therapy."""
        
        # Initialize session state for text if not already set
        if not st.session_state.current_text:
            st.session_state.current_text = sample_text

        # PHI Masking Button at the top
        col_title, col_phi = st.columns([4, 1])
        with col_phi:
            if st.button("🛡️ PHI Masking", use_container_width=True, help="Automatically converts names, IDs, dates, and locations to '***'"):
                st.session_state.current_text = mask_phi(st.session_state.current_text)
                st.rerun()
        
        col1, col2 = st.columns([3, 1])
        with col1:
            input_text = st.text_area("Paste the medical text here:", value=st.session_state.current_text, height=220, key="medical_input")
            st.session_state.current_text = input_text
        with col2:
            disease_symptom_input = st.text_input(
                "Presence Check (optional)",
                placeholder="e.g. ICH/Alzheimer",
                help="Terms to specifically verify."
            )
            st.markdown("<br>", unsafe_allow_html=True)
            analyze_btn = st.button("🚀 Start Agentic Analysis", use_container_width=True, type="primary")
        st.markdown('</div>', unsafe_allow_html=True)

    if analyze_btn:
        if not input_text.strip():
            st.warning("⚠️ Please enter some medical text to process.")
        else:
            # --- Use Multi-Agent System ---
            with st.status("🧠 **Multi-Agent Orchestration (GPT-4o)**", expanded=True) as status:
                try:
                    st.write("🔍 **Extractor Agent:** Identifying clinical entities...")
                    # Parse terms to check
                    terms_to_check = []
                    if disease_symptom_input.strip():
                        terms_to_check = [term.strip() for term in disease_symptom_input.split('/') if term.strip()]

                    # Call the multi-agent system
                    result = run_biomedical_agents(input_text, terms_to_check)

                    if result:
                        st.write("💊 **Medical Librarian:** Matching standard codes (RxNorm, ICD-10)...")
                        st.write("⚡ **CDS Specialist:** Running professional risk analysis...")
                        
                        record_id = st.session_state.record_counter
                        st.session_state.cds_recommendations = result.get("Clinical_Decision_Support", [])
                        st.session_state.last_agent_result = result
                        flat_entities = process_and_flatten_results(result, record_id, input_text)

                        # Finally, add all collected entities to the session state
                        st.session_state.all_entities.extend(flat_entities)
                        st.session_state.source_texts[record_id] = input_text
                        st.session_state.record_counter += 1
                        
                        status.update(label="✅ Analysis Complete!", state="complete", expanded=False)
                        st.success(f"Successfully processed Record ID {record_id}.")
                    else:
                        status.update(label="❌ Analysis Failed", state="error")
                        st.error("Agents returned an empty result.")
                except Exception as e:
                    status.update(label="❌ System Error", state="error")
                    st.error(f"Agentic Error: {e}")

    st.markdown("---")

    # --- Section for the Advanced Table ---
    if st.session_state.all_entities:
        col_res_header, col_mask_toggle = st.columns([4, 1])
        with col_res_header:
            st.subheader("📊 Advanced Clinical Portfolio")
        with col_mask_toggle:
            st.session_state.phi_masked_results = st.toggle("🛡️ Mask PHI in Results", value=st.session_state.phi_masked_results)

        df = pd.DataFrame(st.session_state.all_entities).fillna('')

        # --- NEW: Longitudinal Visit Filter ---
        if "Occurrence_Date" in df.columns:
            # Get unique dates and handle empty cases
            available_dates = [d for d in df["Occurrence_Date"].unique() if d and d != ""]
            if available_dates:
                st.write("🔍 **Filter by Visit Date**")
                selected_dates = st.multiselect(
                    "Select one or more visits to view:",
                    options=sorted(available_dates, reverse=True),
                    default=sorted(available_dates, reverse=True)[:2], # Default to last two visits
                    help="Filter clinical findings by the specific date of occurrence."
                )
                if selected_dates:
                    # Keep selected visits AND any records without a date (Social Hx, Family Hx, CDS often have no date)
                    df = df[
                        df["Occurrence_Date"].isin(selected_dates) | 
                        (df["Occurrence_Date"] == "") | 
                        (df["Occurrence_Date"].isna())
                    ]

        if st.session_state.phi_masked_results:
            # Mask columns that are PURELY PHI with full asterisk blocking
            # Occurrence_Date removed from here as per user request
            pure_phi_cols = ["Patient_Name", "Patient_Age"]
            for col in pure_phi_cols:
                if col in df.columns:
                    df[col] = df[col].apply(mask_chars)
            
            # Mask columns that contain clinical context + PHI with precise regex masking
            context_phi_cols = ["Details", "Full_Text"]
            for col in context_phi_cols:
                if col in df.columns:
                    df[col] = df[col].apply(mask_phi)

        # --- Set Final Column Order (Admission/Discharge removed) ---
        final_column_order = [
            "Record_ID", "Patient_Name", "Patient_Age", "Patient_Gender", 
            "Occurrence_Date", "Category", "Term", "Severity", "Certainty", "Details", 
            "SNOMED_CT_Code", "ICD10_Code", "RxNorm_Code", "LOINC_Code", "CPT_Code", "CUI_Code"
        ]

        # Filter the final list to only include columns that actually exist in the DataFrame
        existing_cols = df.columns.tolist()
        ordered_cols = [col for col in final_column_order if col in existing_cols]

        # Add any unexpected/extra columns that might have been generated, except Full_Text
        extra_cols = [col for col in existing_cols if col not in ordered_cols and col != 'Full_Text']
        ordered_cols.extend(extra_cols)

        # Ensure Full_Text is always the last column if it exists
        if 'Full_Text' in ordered_cols:
            ordered_cols.remove('Full_Text')
            ordered_cols.append('Full_Text')

        df_display = df[ordered_cols]
        st.dataframe(df_display, use_container_width=True, hide_index=True)

        csv = df_display.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Consolidated Table as CSV",
            data=csv,
            file_name="consolidated_clinical_entities.csv",
            mime="text/csv",
        )

        with st.expander("View Source Texts for Processed Records"):
            for rec_id, text in st.session_state.source_texts.items():
                st.markdown(f"**Record ID {rec_id}**")
                st.text(text)
    else:
        st.info("The master table is empty. Analyze a medical record or upload a file to add data.")

    # --- NEW: ChatGPT-style Narrative Summary View (Displayed AFTER Table) ---
    if st.session_state.last_agent_result:
        summary_data = st.session_state.last_agent_result.get("Summary", {})
        if summary_data:
            st.markdown('<div style="margin-top: 3rem;"></div>', unsafe_allow_html=True)
            st.subheader("📝 Clinical Intelligence Narrative")
            
            narrative = summary_data.get('Narrative', 'N/A')
            
            # Apply masking to narrative if enabled
            if st.session_state.phi_masked_results:
                narrative = mask_phi(narrative)
            
            # Render as clean markdown inside a styled container for ChatGPT look
            st.markdown(f"""
            <div class="chat-bubble">
            """, unsafe_allow_html=True)
            st.markdown(narrative)
            st.markdown(f"""
            </div>
            """, unsafe_allow_html=True)
            st.markdown("---")

if __name__ == "__main__":
    main()