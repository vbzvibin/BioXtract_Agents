from biomed_tools import BioMedicalTools
import json

def test_coding():
    tools = BioMedicalTools()
    terms = [
        ("Metformin", "Medication"),
        ("Type 2 Diabetes", "Clinical_Findings"),
        ("Left frontal headache", "Clinical_Findings"),
        ("CT brain", "Procedures_and_Imaging"),
        ("HbA1c", "Lab_Results_and_Vitals")
    ]
    
    for term, cat in terms:
        print(f"\n--- Testing: {term} ({cat}) ---")
        codes = tools.search_all_codes(term, cat)
        print(json.dumps(codes, indent=2))

if __name__ == "__main__":
    test_coding()
