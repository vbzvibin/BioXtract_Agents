# --- VERY IMPORTANT: Environment Troubleshooting ---
# This script uses the official OpenAI library. If you have issues, create a clean environment.
#
# 1. Create a New, Clean Environment:
#      - python -m venv venv
#
# 2. Activate the New Environment:
#      - Windows: .\venv\Scripts\activate
#      - macOS/Linux: source venv/bin/activate
#
# 3. Install Simplified Packages:
#      - pip install streamlit pandas openai openpyxl
#
# 4. Run the App:
#      - streamlit run your_script_name.py
# ----------------------------------------------------

import streamlit as st
import pandas as pd
import openai
import json
import re
from datetime import datetime

# --- BioMedicalNER Class Definition (Existing) ---
class BioMedicalNER:
    """
    A class for advanced clinical NLP extraction, including multiple standard codes (RxNorm, LOINC, CPT)
    and structured modifiers, using the OpenAI API.
    """
    def __init__(self, api_key):
        try:
            self.client = openai.OpenAI(api_key=api_key)
        except Exception as e:
            raise ValueError(f"Failed to initialize OpenAI client. Check your API key. Error: {e}")

        self.prompt_template_str = """
        You are a world-class clinical informatics AI. Your task is to perform a deep analysis of the medical record below and extract structured, coded information into a precise JSON format.

        **Medical Record:**
        "{text}"

        **CRITICAL INSTRUCTIONS:**
        1.  **Completeness**: Extract **all** clinically relevant entities.
        2.  **Codes**: Provide all relevant standard codes (SNOMED_CT, ICD10, RxNorm, LOINC, CPT). Use `null` if a code is not applicable.
        3.  **Modifiers**: This MUST be a JSON object (key-value pairs) containing specific attributes of the entity.
        4.  **Dates**: All dates MUST be a single string in "YYYY-MM-DD" format.
        5.  **Date Calculation**: For any dates or events mentioned relatively (e.g., "in 3 months", "last year", "2 weeks prior"), you MUST calculate the absolute date in "YYYY-MM-DD" format.
            -   Use the **Admission_Date** from the text as the primary reference point.
            -   If an Admission Date is not available, use today's date as the reference: **{today_date}**.
        6.  **Empty Categories**: If no entities are found for a category, return an empty list `[]` or `null` for single fields.

        **JSON Output Schema:**
        {{
          "Patient_Demographics": {{ "Name": "...", "Age": "...", "Gender": "...", "DOB": "..." }},
          "Admission_Date": "YYYY-MM-DD",
          "Discharge_Date": "YYYY-MM-DD",
          "Chief_Complaint": "...",
          "Clinical_Findings": [
            {{
              "Term": "...", "SNOMED_CT_Code": "...", "ICD10_Code": "...",
              "Modifiers": {{ "negation": false, "temporality": "chronic", "severity": "mild", "laterality": "left", "body_location": "..." }}
            }}
          ],
          "Medications": [
            {{
              "Term": "...", "RxNorm_Code": "...",
              "Modifiers": {{ "dosage": "500 mg", "frequency": "twice daily", "route": "oral", "status": "active" }}
            }}
          ],
          "Procedures": [
            {{
              "Term": "...", "SNOMED_CT_Code": "...", "CPT_Code": "...",
              "Modifiers": {{ "date": "YYYY-MM-DD" /* Must be calculated if relative */, "status": "completed" }}
            }}
          ],
          "Diagnostic_Tests": [
            {{
              "Term": "...", "LOINC_Code": "...",
              "Modifiers": {{ "type": "Lab Test", "value": "8.2", "unit": "%", "interpretation": "high", "modality": "X-ray", "findings": "clear", "date": "YYYY-MM-DD" /* Must be calculated if relative */ }}
            }}
          ],
          "Vital_Signs": [
            {{
              "Term": "Blood Pressure", "LOINC_Code": "85354-9",
              "Modifiers": {{ "value": "120/80", "unit": "mmHg" }}
            }}
          ],
          "Allergies": [
            {{
              "Term": "...", "SNOMED_CT_Code": "...",
              "Modifiers": {{ "reaction": "rash" }}
            }}
          ],
          "Family_History": [
            {{
              "Term": "...", "SNOMED_CT_Code": "...",
              "Modifiers": {{ "relation": "father", "condition": "hypertension" }}
            }}
          ],
          "Social_History": [
            {{
              "Term": "Smoking",
              "Modifiers": {{ "topic": "smoking", "status": "non-smoker" }}
            }}
          ],
          "Medical_Devices": [
            {{
              "Term": "...", "SNOMED_CT_Code": "...",
              "Modifiers": {{ "status": "implanted", "date": "YYYY-MM-DD" /* Must be calculated if relative */ }}
            }}
          ],
          "Administrative": [
            {{
              "Term": "BlueCross",
              "Modifiers": {{ "type": "Insurance", "role": "Physician", "facility": "General Hospital", "contact_info": "555-123-4567" }}
            }}
          ],
          "Summary": {{ "Assessment": "...", "Plan": "..." }}
        }}

        Provide the final output as a single, valid JSON object.
        """

    def parse(self, text: str) -> dict:
        today_date = datetime.now().strftime("%Y-%m-%d")
        full_prompt = self.prompt_template_str.format(text=text, today_date=today_date)
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": "You are a specialized medical information extraction AI. You must follow the user's JSON schema and instructions precisely."},
                    {"role": "user", "content": full_prompt}
                ],
                temperature=0.0,
                response_format={"type": "json_object"}
            )
            return json.loads(response.choices[0].message.content)
        except openai.APIError as e:
            st.error(f"An OpenAI API error occurred during extraction: {e}")
            return {}
        except Exception as e:
            st.error(f"An unexpected error occurred during extraction: {e}")
            return {}

# --- ClinicalDecisionSupport Class Definition (Existing) ---
class ClinicalDecisionSupport:
    """
    Analyzes structured clinical data (JSON) to provide intelligent alerts and recommendations.
    """
    def __init__(self, api_key):
        try:
            self.client = openai.OpenAI(api_key=api_key)
        except Exception as e:
            raise ValueError(f"Failed to initialize OpenAI client. Check API key. Error: {e}")

        self.prompt_template_str = """
        You are an expert Clinical Decision Support (CDS) AI assistant for healthcare professionals.
        Your task is to analyze the provided structured clinical data (in JSON format) and generate a list of actionable alerts and recommendations.

        **Input Clinical Data (JSON):**
        {structured_data}

        **CRITICAL ANALYSIS INSTRUCTIONS:**
        1.  **Review Holistically**: Analyze all sections of the JSON (findings, meds, labs, allergies, etc.) to form a complete clinical picture.
        2.  **Identify Risks & Gaps**: Focus on identifying potential risks, care gaps, and deviations from standard clinical guidelines.
        3.  **Actionable Recommendations**: Each recommendation must be concise, clear, and clinically relevant.
        4.  **Prioritize**: Assign a priority level ('High', 'Medium', 'Low') to each finding.
            -   **High**: Urgent, potentially life-threatening issues (e.g., critical lab value, major drug-allergy interaction).
            -   **Medium**: Important but not immediately life-threatening (e.g., guideline deviation, need for follow-up).
            -   **Low**: General advice or minor optimizations.
        5.  **Justify Everything**: The 'rationale' MUST explain *why* the alert is being generated, citing specific data and values from the input JSON.

        **Areas of Focus:**
        -   **Drug-Allergy Interactions**: Check if any prescribed medication conflicts with documented allergies.
        -   **Drug-Condition Contraindications**: Identify if a medication is potentially harmful given a patient's clinical findings (e.g., a nephrotoxic drug for a patient with kidney disease).
        -   **Critical Lab Values**: Flag any lab results that are significantly outside the normal range and require immediate attention.
        -   **Guideline Adherence**: Based on findings like 'hypertension' or 'diabetes', suggest if the current plan aligns with established guidelines (e.g., JNC8, ADA).
        -   **Preventative Care / Care Gaps**: Identify missing routine screenings or follow-ups based on the patient's age, gender, and conditions (e.g., suggest A1c monitoring for a diabetic patient).
        -   **Monitoring Suggestions**: Recommend follow-up labs or tests based on current findings or medications.

        **JSON Output Schema (MUST follow this format exactly):**
        {{
          "recommendations": [
            {{
              "priority": "High", // "High", "Medium", or "Low"
              "category": "Drug-Allergy Interaction", // e.g., "Critical Lab Value", "Guideline Adherence"
              "alert": "Brief, clear alert message.",
              "rationale": "Detailed explanation citing specific patient data from the input JSON."
            }}
          ]
        }}
        """

    def generate_recommendations(self, structured_data: dict) -> list:
        data_str = json.dumps(structured_data, indent=2)
        full_prompt = self.prompt_template_str.format(structured_data=data_str)

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": "You are an expert Clinical Decision Support AI. You must follow the user's JSON schema and instructions precisely."},
                    {"role": "user", "content": full_prompt}
                ],
                temperature=0.1,
                response_format={"type": "json_object"}
            )
            result = json.loads(response.choices[0].message.content)
            return result.get("recommendations", [])
        except openai.APIError as e:
            st.error(f"An OpenAI API error occurred during CDS analysis: {e}")
            return []
        except Exception as e:
            st.error(f"An unexpected error occurred during CDS analysis: {e}")
            return []

# --- Flattening Function (Existing) ---
def process_and_flatten_results(result_json, record_id, full_text):
    flat_list = []
    demographics = result_json.get("Patient_Demographics", {})
    base_info = {
        "Record_ID": record_id, "Full_Text": full_text,
        "Patient_Name": demographics.get("Name"), "Patient_Age": demographics.get("Age"),
        "Patient_Gender": demographics.get("Gender")
    }
    for key in ["Admission_Date", "Discharge_Date", "Chief_Complaint"]:
        if result_json.get(key):
            flat_list.append({**base_info, "Category": key.replace('_', ' '), "Term": result_json[key]})
    
    entity_categories = [
        "Clinical_Findings", "Medications", "Procedures", "Diagnostic_Tests", "Vital_Signs",
        "Allergies", "Family_History", "Social_History", "Medical_Devices", "Administrative"
    ]
    for category in entity_categories:
        if category in result_json and isinstance(result_json[category], list):
            for entity in result_json[category]:
                if isinstance(entity, dict):
                    entity_row = {**base_info}
                    entity_row["Category"] = category.replace('_', ' ')
                    modifiers = entity.pop('Modifiers', {})
                    entity_row.update(entity)
                    if isinstance(modifiers, dict):
                        cleaned_modifiers = {re.sub(r'[^A-Za-z0-9_]+', '', k): v for k, v in modifiers.items()}
                        entity_row.update(cleaned_modifiers)
                    flat_list.append(entity_row)
    return flat_list

# --- Streamlit Application UI ---
def main():
    st.set_page_config(page_title="BioXtract CDS", layout="wide")
    
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@400;700&display=swap');
    body { font-family: 'Roboto', sans-serif; }
    .title-style {
        text-align: center; font-size: 2.8rem; font-weight: 700;
        background: -webkit-linear-gradient(45deg, #0072ff, #00c6ff);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; padding: 1rem;
    }
    .results-header {
        font-size: 1.5rem; color: #2c3e50; border-bottom: 2px solid #0072ff;
        padding-bottom: 5px; margin-top: 2rem;
    }
    </style>
    <h1 class='title-style'>BioXtract with Clinical Decision Support</h1>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    if 'all_entities' not in st.session_state:
        st.session_state.all_entities = []
    if 'record_counter' not in st.session_state:
        st.session_state.record_counter = 1
    if 'source_texts' not in st.session_state:
        st.session_state.source_texts = {}
    if 'last_result_json' not in st.session_state:
        st.session_state.last_result_json = None
    if 'cds_recommendations' not in st.session_state:
        st.session_state.cds_recommendations = None

    with st.sidebar:
        st.header("Configuration")
        api_key = st.text_input("Enter your OpenAI API Key:", type="password")
        st.markdown("[Get an OpenAI API key](https://platform.openai.com/account/api-keys)")
        st.markdown("---")

        st.header("Batch Processing")
        uploaded_file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx"])
        if uploaded_file:
            # (Batch processing logic can be added here)
            st.info("Note: Clinical Decision Support (CDS) is run on single records, not during batch processing.")

        st.markdown("---")
        st.info("Use this button to clear all processed data.")
        if st.button("Clear All Data"):
            st.session_state.all_entities = []
            st.session_state.record_counter = 1
            st.session_state.source_texts = {}
            st.session_state.last_result_json = None
            st.session_state.cds_recommendations = None
            st.rerun()
    
    st.subheader("Step 1: Enter a Single Medical Record")
    sample_text = """Patient: John Appleseed, 65-year-old male. Email: j.appleseed@email.com. Admitted: 2025-08-15. Discharged: 2025-08-20. Under care of Dr. Evelyn Reed at Mercy General Hospital. He complains of fatigue and fever of 101 °F (38.3 °C). He has a history of chronic hypertension for approximately 10 years and had a cardiac pacemaker implanted in 2021. Current medications include Lisinopril 10 mg orally once daily. He is allergic to Penicillin, which causes a rash. His father had hypertension. He is a non-smoker.
On admission, his vitals were blood pressure less than 140/90 mmHg, heart rate >= 82 bpm, respiratory rate 18 breaths per minute, temperature 101 °F (38.3 °C), oxygen saturation 96% on room air, weight 78 kg, height 175 cm, and body mass index 25.5 kg/m².
Laboratory investigations showed an HbA1c of 7.5%, fasting glucose of greater than 132 mg/dL (7.3 mmol/L), serum creatinine 1.1 mg/dL (97 µmol/L) with estimated GFR of 78 mL/min/1.73 m², hemoglobin 13.8 g/dL, white blood cell count 7,800/µL, sodium 138 mmol/L, potassium 4.3 mmol/L, calcium 9.1 mg/dL, total cholesterol 210 mg/dL, LDL cholesterol 135 mg/dL, HDL cholesterol 42 mg/dL, and triglycerides 180 mg/dL. A chest X-ray performed on 2025-08-17 was clear with no acute findings.
Payment is covered under BlueCross Insurance. For follow-up, please call 555-123-4567.
Plan: Adjust antihypertensive medication as appropriate, monitor blood pressure and glucose control, arrange cardiology follow-up for pacemaker evaluation, and repeat HbA1c, lipid profile, and renal function panel in 3 months."""
    input_text = st.text_area("Paste the medical text here:", value=sample_text, height=250)

    if st.button("Analyze & Add to Table", type="primary"):
        st.session_state.cds_recommendations = None
        st.session_state.last_result_json = None

        if not api_key:
            st.error("⚠️ Please enter your OpenAI API Key in the sidebar.")
        elif not input_text.strip():
            st.warning("⚠️ Please enter some medical text to process.")
        else:
            with st.spinner("🤖 Performing deep clinical analysis..."):
                ner_extractor = BioMedicalNER(api_key=api_key)
                result = ner_extractor.parse(input_text)

            if result:
                st.session_state.last_result_json = result
                record_id = st.session_state.record_counter
                flat_entities = process_and_flatten_results(result, record_id, input_text)
                st.session_state.all_entities.extend(flat_entities)
                st.session_state.source_texts[record_id] = input_text
                st.session_state.record_counter += 1
                st.success(f"✅ Analysis complete. Added {len(flat_entities)} entities for Record ID {record_id}.")
            else:
                st.error("Failed to extract information. Please check the input text or API key.")

    # --- MODIFIED: CDS Section with Table Integration ---
    if st.session_state.last_result_json:
        st.markdown("---")
        st.subheader("Step 2: Run Clinical Decision Support")
        if st.button("🔍 Generate CDS Insights & Add to Table", help="Analyzes the structured data and adds insights to the table below."):
            with st.spinner("🧠 Analyzing for drug interactions, care gaps, and critical findings..."):
                cds_analyzer = ClinicalDecisionSupport(api_key=api_key)
                recommendations = cds_analyzer.generate_recommendations(st.session_state.last_result_json)
                st.session_state.cds_recommendations = recommendations

                if recommendations:
                    current_record_id = st.session_state.record_counter - 1
                    
                    # Remove previous CDS entries for this record to prevent duplicates on re-runs
                    st.session_state.all_entities = [
                        entity for entity in st.session_state.all_entities
                        if not (entity.get("Record_ID") == current_record_id and entity.get("Category") == "Clinical Decision Support")
                    ]

                    # Prepare base info for the new CDS rows
                    demographics = st.session_state.last_result_json.get("Patient_Demographics", {})
                    base_info = {
                        "Record_ID": current_record_id,
                        "Patient_Name": demographics.get("Name"),
                        "Patient_Age": demographics.get("Age"),
                        "Patient_Gender": demographics.get("Gender"),
                        "Full_Text": st.session_state.source_texts.get(current_record_id, "")
                    }

                    # Format CDS recommendations into table rows
                    cds_entities_for_table = []
                    for rec in recommendations:
                        cds_row = {
                            **base_info,
                            "Category": "Clinical Decision Support",
                            "Term": rec.get("alert"),
                            "priority": rec.get("priority"),
                            "Alert_Category": rec.get("category"),
                            "rationale": rec.get("rationale")
                        }
                        cds_entities_for_table.append(cds_row)

                    # Add the new CDS rows to the master list
                    st.session_state.all_entities.extend(cds_entities_for_table)
                    st.success(f"✅ Added {len(cds_entities_for_table)} CDS insights to the consolidated table below.")
    
    if st.session_state.cds_recommendations is not None:
        st.markdown("<h3 class='results-header'>Clinical Decision Support Recommendations</h3>", unsafe_allow_html=True)
        if not st.session_state.cds_recommendations:
            st.info("✅ No specific high-priority alerts or recommendations were identified.")
        else:
            for rec in st.session_state.cds_recommendations:
                priority = rec.get('priority', 'Medium')
                if priority == 'High':
                    st.error(f"🚨 {rec.get('alert', 'N/A')}", icon="🚨")
                elif priority == 'Medium':
                    st.warning(f"⚠️ {rec.get('alert', 'N/A')}", icon="⚠️")
                else:
                    st.info(f"ℹ️ {rec.get('alert', 'N/A')}", icon="ℹ️")
                
                with st.expander("View Details and Rationale"):
                    st.markdown(f"**Category:** {rec.get('category', 'N/A')}")
                    st.markdown(f"**Rationale:** {rec.get('rationale', 'No rationale provided.')}")
    
    st.markdown("---")
    st.subheader("Consolidated Clinical Entities Table")
    if st.session_state.all_entities:
        df = pd.DataFrame(st.session_state.all_entities).fillna('')
        
        # MODIFIED: Updated column order to include CDS fields
        preferred_column_order = [
            "Record_ID", "Patient_Name", "Category", "Term", "priority", "Alert_Category", 
            "rationale", "value", "unit", "dosage", "frequency", "interpretation", "status", 
            "severity", "negation", "temporality", "date", "SNOMED_CT_Code", "ICD10_Code", 
            "RxNorm_Code", "LOINC_Code", "CPT_Code", "Full_Text"
        ]
        
        existing_cols = df.columns.tolist()
        final_order = [col for col in preferred_column_order if col in existing_cols]
        extra_cols = [col for col in existing_cols if col not in final_order]
        final_order.extend(extra_cols)
        df_display = df[final_order]

        # Ensure all columns are treated as strings to avoid data editor errors
        for col in df_display.columns:
            if col != 'Record_ID':
                df_display.loc[:, col] = df_display[col].astype(str)
                
        st.dataframe(df_display, use_container_width=True, height=600)
        
        csv = df_display.to_csv(index=False).encode('utf-8')
        st.download_button(label="📥 Download Consolidated Table as CSV", data=csv,
                           file_name="consolidated_clinical_entities.csv", mime="text/csv")
    else:
        st.info("The master table is empty. Analyze a record to add data.")

if __name__ == "__main__":
    main()