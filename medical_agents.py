import os
import json
import operator
from datetime import datetime
from typing import List, Dict, TypedDict, Annotated, Sequence
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from biomed_tools import BioMedicalTools

# Load environment variables
load_dotenv()

# Define the state for our multi-agent graph with reducers for parallel safety
class AgentState(TypedDict):
    input_text: str
    terms_to_check: List[str]
    entities: List[Dict] 
    presence_results: Annotated[List[Dict], operator.add]
    final_output: Dict
    status: str
    visit_dates: List[str]

class BioMedicalAgents:
    def __init__(self, high_speed_model="gpt-4o-mini", high_intelligence_model="gpt-4o"):
        # Fast model for extraction and coding tasks
        self.llm_fast = ChatOpenAI(model=high_speed_model, temperature=0.1, openai_api_key=os.getenv("OPENAI_API_KEY"))
        # Smart model for critical CDS and Summarization
        self.llm_smart = ChatOpenAI(model=high_intelligence_model, temperature=0.1, openai_api_key=os.getenv("OPENAI_API_KEY"))
        self.tools = BioMedicalTools()

    def extractor_agent(self, state: AgentState) -> AgentState:
        """
        Agent responsible for extracting comprehensive clinical entities.
        """
        current_date_str = datetime.now().strftime('%Y-%m-%d')
        prompt = f"""
        You are a clinical NER specialist. Extract structured information from the medical record.
        Record: {state['input_text']}
        Date: {current_date_str}

        EXTRACT ALL:
        1. Patient Profile (Name, Age, Gender, DOB, Patient ID)
        2. Administrative (Facility, Department, Attending Physician, Encounter Type)
        3. Clinical Findings (Symptoms, Diagnoses, Assessments)
        4. Medications (Name, Dosage, Frequency, Status)
        5. Procedures & Imaging
        6. Lab Results & Vitals (Include values, units, and interpretations)
        7. Allergies
        8. Social History (Smoking, Alcohol, Living Situation, Occupation)
        9. Family History (Condition + Relation)
        10. Clinical Decision Support (Any explicit alerts or risks mentioned)

        JSON Schema:
        {{
            "Patient_Information": {{ "Name": "...", "Age": "...", "Gender": "...", "DOB": "...", "Patient_ID": "..." }},
            "Visit_Dates": ["YYYY-MM-DD", ...],
            "items": [
                {{ 
                    "Term": "...", 
                    "Category": "...", 
                    "Occurrence_Date": "YYYY-MM-DD", 
                    "Severity": "Normal/Mild/Moderate/Severe/Critical",
                    "Certainty": "Confirmed/Suspected/Ruled Out/History of",
                    "Negation": false, 
                    "Modifiers": {{...}} 
                }}
            ]
        }}
        """
        
        response = self.llm_fast.invoke([
            SystemMessage(content="You are a clinical NER specialist. Output valid JSON only."),
            HumanMessage(content=prompt)
        ])
        
        content = response.content.replace("```json", "").replace("```", "").strip()
        try:
            raw_data = json.loads(content)
            entities = raw_data.get("items", [])
            patient_info = raw_data.get("Patient_Information", {})
        except Exception as e:
            print(f"Error parsing extraction: {e}")
            entities = []
            patient_info = {}
            
        return {
            "entities": entities, 
            "visit_dates": raw_data.get("Visit_Dates", []),
            "final_output": {"Patient_Information": patient_info}
        }

    def coding_agent(self, state: AgentState) -> dict:
        """
        Agent responsible for looking up codes for each extracted entity.
        Optimized with Parallel Threading for high speed.
        """
        print("--- PARALLEL CODING AGENT ---")
        
        # We need to clear the old entities and replace them with enriched ones
        # Since we use operator.add, we can't just return the new list or it will double up.
        # But wait, if we use parallel flow, coder and presence run in parallel. 
        # Coder should ideally enrich.
        
        def process_single_entity(entity):
            term = entity.get("Term")
            category = entity.get("Category")
            codes = self.tools.search_all_codes(term, category)
            # Merge all codes found into the entity
            enriched = {**entity}
            for code_key in ["SNOMED_CT_Code", "ICD10_Code", "RxNorm_Code", "LOINC_Code", "CPT_Code", "CUI_Code"]:
                if code_key in codes:
                    enriched[code_key] = codes[code_key]
            return enriched

        with ThreadPoolExecutor(max_workers=10) as executor:
            enriched_entities = list(executor.map(process_single_entity, state['entities']))
            
        # To avoid doubling with operator.add, we return a special update 
        # OR we don't use operator.add for entities if we want to replace.
        # Let's revert entities to non-annotated for "replace" behavior if that's easier.
        return {"entities": enriched_entities}

    def presence_check_agent(self, state: AgentState) -> dict:
        """
        Agent responsible for verifying the presence of specific requested terms.
        """
        if not state['terms_to_check']:
            return {"presence_results": []}
            
        print("--- PRESENCE CHECK AGENT ---")
        term_list_str = "\n".join([f"- {term}" for term in state['terms_to_check']])
        prompt = f"""
        Analyze the medical record and determine if these terms are present.
        Record: {state['input_text']}
        Terms: {term_list_str}
        
        Return JSON object with key "presence_results" as a list of:
        {{"term": "...", "present": true/false, "reason": "...", "severity": "High/Medium/Low/null"}}
        """
        
        response = self.llm_fast.invoke(prompt)
        content = response.content.replace("```json", "").replace("```", "").strip()
        try:
            res = json.loads(content)
            presence_results = res.get("presence_results", [])
        except:
            presence_results = []
            
        return {"presence_results": presence_results}

    def cds_agent(self, state: AgentState) -> AgentState:
        """
        Specialized agent for generating intelligent alerts and recommendations.
        Logic ported from app_cds.py.
        """
        print("--- CDS AGENT ---")
        # Prepare comprehensive clinical context for CDS
        # Parsing entities into a readable list for the LLM
        context_data = {
            "Patient": state['final_output'].get("Patient_Information", {}),
            "Extracted_Entities": state['entities'],
            "Visit_Dates": state.get("visit_dates", [])
        }
        data_str = json.dumps(context_data, indent=2)
        
        prompt = f"""
        You are an expert Clinical Decision Support (CDS) AI assistant.
        Analyze the clinical data and generate actionable alerts.

        **Input Clinical Data:**
        {data_str}

        **CRITICAL ANALYSIS INSTRUCTIONS:**
        1. Review all sections (Findings, Meds, Labs, Allergies, etc.) for a complete clinical picture.
        2. Identify:
           - Drug-Allergy Interactions
           - Drug-Condition Contraindications
           - Critical Lab Values
           - Guideline Adherence (e.g., ADA for Diabetes, JNC8 for Hypertension)
           - Preventative Care / Care Gaps
           - Monitoring Suggestions
        3. Assign priority ('High', 'Medium', 'Low').
        4. Provide a clear rationale citing specific data points.

        **JSON Output Schema:**
        {{
          "recommendations": [
            {{
              "priority": "High",
              "category": "Drug-Allergy Interaction",
              "alert": "Brief, clear alert message.",
              "rationale": "Detailed explanation citing specific patient data."
            }}
          ]
        }}
        """
        
        response = self.llm_smart.invoke([
            SystemMessage(content="You are an expert Clinical Decision Support AI."),
            HumanMessage(content=prompt)
        ])
        
        content = response.content.replace("```json", "").replace("```", "").strip()
        try:
            res = json.loads(content)
            recommendations = res.get("recommendations", [])
        except:
            recommendations = []
            
        # Update the final_output with these professional recommendations
        updated_output = {**state['final_output'], "CDS_Recommendations": recommendations}
            
        return {"final_output": updated_output}

    def summary_agent(self, state: AgentState) -> AgentState:
        """
        Agent responsible for final synthesis and formatting for the UI.
        """
        print("--- SUMMARY AGENT ---")
        
        # Reconstruct the original app's expected JSON structure
        final_json = {
            "Patient_Information": state['final_output'].get("Patient_Information", {}),
            "Clinical_Findings": [],
            "Medications": [],
            "Procedures_and_Imaging": [],
            "Lab_Results_and_Vitals": [],
            "Allergies": [],
            "Social_History": [],
            "Family_History": [],
            "Medical_Devices": [],
            "Healthcare_Context": [],
            "Administrative": [],
            "Clinical_Decision_Support": state['final_output'].get("CDS_Recommendations", []),
            "Presence_Check": state.get("presence_results", []),
            "Visit_Dates": state.get("visit_dates", []),
            "Summary": {}
        }
        
        # Map extracted entities back to categories
        category_map = {
            "Symptom": "Clinical_Findings",
            "Diagnosis": "Clinical_Findings",
            "Assessment": "Clinical_Findings",
            "Medication": "Medications",
            "Procedure": "Procedures_and_Imaging",
            "Imaging": "Procedures_and_Imaging",
            "Lab": "Lab_Results_and_Vitals",
            "Vital": "Lab_Results_and_Vitals",
            "Allergy": "Allergies",
            "Social": "Social_History",
            "Family": "Family_History",
            "Device": "Medical_Devices",
            "Administrative": "Administrative",
            "Facility": "Administrative",
            "Physician": "Administrative"
        }
        
        for entity in state['entities']:
            cat = entity.get("Category", "")
            target_key = "Clinical_Findings" # Default
            for k, v in category_map.items():
                if k.lower() in cat.lower():
                    target_key = v
                    break
            
            final_json[target_key].append(entity)
            
        # Add a professional narrative summary organized by chronology
        summary_prompt = f"""
        Provide a world-class Clinical Narrative Summary of this medical record.
        IMPORTANT: Organize the summary CHRONOLOGICALLY if multiple visit dates are present.
        
        Break it down into:
        1. Patient Profile Summary
        2. Longitudinal Clinical Course (Organize by Visit Dates)
        3. Strategic Management Plan

        Keep it concise, professional, and impactful.
        Data: {json.dumps(state['entities'][:20])}
        Visit Dates: {json.dumps(state.get('visit_dates', []))}
        """
        summary_res = self.llm_smart.invoke(summary_prompt)
        
        # Merge CDS into the narrative summary for a single professional view
        cds_insights = state['final_output'].get("CDS_Recommendations", [])
        cds_summary = "\n- ".join([f"{r.get('alert')}" for r in cds_insights]) if cds_insights else "No acute clinical alerts identified."
        
        assessment_narrative = f"{summary_res.content}\n\n**Key Clinical Alerts:**\n- {cds_summary}"
        
        final_json["Summary"] = {
            "Narrative": assessment_narrative,
            "Plan": "Integrated into narrative."
        }
        
        return {"final_output": final_json}

    def build_graph(self):
        workflow = StateGraph(AgentState)
        
        workflow.add_node("extractor", self.extractor_agent)
        workflow.add_node("coder", self.coding_agent)
        workflow.add_node("presence_checker", self.presence_check_agent)
        workflow.add_node("cds_analyzer", self.cds_agent)
        workflow.add_node("summary", self.summary_agent)
        
        workflow.set_entry_point("extractor")
        
        # Parallel execution: Extractor -> (Coder & Presence) -> CDS
        workflow.add_edge("extractor", "coder")
        workflow.add_edge("extractor", "presence_checker")
        
        workflow.add_edge("coder", "cds_analyzer")
        workflow.add_edge("presence_checker", "cds_analyzer")
        
        workflow.add_edge("cds_analyzer", "summary")
        workflow.add_edge("summary", END)
        
        return workflow.compile()


def run_biomedical_agents(text: str, terms_to_check: List[str] = None):
    agents = BioMedicalAgents()
    app = agents.build_graph()
    
    initial_state = {
        "input_text": text,
        "terms_to_check": terms_to_check or [],
        "entities": [],
        "presence_results": [],
        "final_output": {},
        "status": "starting"
    }
    
    final_state = app.invoke(initial_state)
    return final_state['final_output']
