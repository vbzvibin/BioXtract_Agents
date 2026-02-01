import pandas as pd
import json

def process_and_flatten_results_sim(result_json):
    flat_list = []
    base_info = {"Record_ID": "TEST-001"}
    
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
                    
                    # Logic from app.py
                    entity_row["Term"] = entity.get("Term", entity.get("alert", "N/A"))
                    
                    # Codes
                    for code_key in ["SNOMED_CT_Code", "ICD10_Code", "RxNorm_Code", "LOINC_Code", "CPT_Code", "CUI_Code"]:
                        entity_row[code_key] = entity.get(code_key, "")

                    # Details
                    modifiers = entity.get('Modifiers', {})
                    if not modifiers and category == "Clinical_Decision_Support":
                         entity_row["Details"] = f"Priority: {entity.get('priority', 'Medium')} | {entity.get('rationale', '')}"
                    elif isinstance(modifiers, dict):
                        mod_parts = [f"{k}: {v}" for k, v in modifiers.items() if v]
                        entity_row["Details"] = ", ".join(mod_parts)
                    else:
                        entity_row["Details"] = ""
                    
                    # Date
                    entity_row["Occurrence_Date"] = entity.get("Occurrence_Date", "")
                    
                    flat_list.append(entity_row)
                    
    return pd.DataFrame(flat_list)

def run_test():
    dummy_data = {
        "Social_History": [
            {"Term": "Former Smoker", "Category": "Social History", "Occurrence_Date": "2020-01-01", "Modifiers": {"Packs": "20"}}
        ],
        "Family_History": [
            {"Term": "Father: Diabetes", "Category": "Family History", "Occurrence_Date": "", "Modifiers": {}}
        ],
        "Clinical_Decision_Support": [
            {
                "priority": "High", 
                "category": "Drug-Interaction", 
                "alert": "Metformin risk", 
                "rationale": "Kidney issues"
            }
        ]
    }
    
    df = process_and_flatten_results_sim(dummy_data)
    print("Columns:", df.columns.tolist())
    print("\nRows:")
    print(df[["Category", "Term", "Details"]])

if __name__ == "__main__":
    run_test()
