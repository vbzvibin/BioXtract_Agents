import requests
import json

class BioMedicalTools:
    """
    Tools for retrieving medical codes from various APIs.
    Optimized for high speed and accuracy using NLM's primary services.
    """
    def __init__(self):
        self.session = requests.Session()
        # Set a common user-agent
        self.session.headers.update({
            "User-Agent": "BioXtract-Clinical-Bot/1.0"
        })
    
    def search_icd10(self, term):
        """
        Direct search for ICD-10-CM codes.
        Also attempts to fetch CUI (Concept Unique Identifier).
        """
        url = "https://clinicaltables.nlm.nih.gov/api/icd10cm/v3/search"
        params = {
            "terms": term,
            # Broad search across name and synonyms
            "df": "code,name,cui",
            "max": 1
        }
        try:
            response = self.session.get(url, params=params, timeout=5)
            data = response.json()
            if data and data[0] > 0:
                res = data[3][0]
                return {
                    "ICD10_Code": res[0],
                    "CUI_Code": res[2] if len(res) > 2 and res[2] else None,
                    "Source_ICD10": "NLM-CT"
                }
        except Exception as e:
            print(f"Error ICD10 for {term}: {e}")
        return None

    def search_rxnorm(self, term):
        """
        Search for medication RxNorm codes using RxNav.
        """
        url = "https://rxnav.nlm.nih.gov/REST/approximateTerm.json"
        params = {"term": term, "maxEntries": 1}
        try:
            response = self.session.get(url, params=params, timeout=5)
            data = response.json()
            candidates = data.get("approximateGroup", {}).get("candidate", [])
            if candidates:
                return {
                    "RxNorm_Code": candidates[0].get("rxcui"),
                    "Source_RxNorm": "RxNav"
                }
        except Exception as e:
            print(f"Error RxNorm for {term}: {e}")
        return None

    def search_snomed(self, term):
        """
        Search for SNOMED CT codes and UMLS CUI using NLM Conditions Table.
        """
        url = "https://clinicaltables.nlm.nih.gov/api/conditions/v3/search"
        params = {
            "terms": term,
            # Using default search fields (broadest)
            "df": "codes.SNOMED_CT,cui",
            "max": 1
        }
        try:
            response = self.session.get(url, params=params, timeout=5)
            data = response.json()
            if data and data[0] > 0:
                res = data[3][0]
                return {
                    "SNOMED_CT_Code": res[0][0] if res[0] else None,
                    "CUI_Code": res[1] if len(res) > 1 and res[1] else None
                }
        except Exception as e:
            print(f"Error SNOMED for {term}: {e}")
        return None

    def search_loinc(self, term):
        """
        Search for LOINC codes (Labs/Observations).
        """
        url = "https://clinicaltables.nlm.nih.gov/api/loinc_items/v3/search"
        params = {
            "terms": term,
            "df": "loinc_num,long_common_name,cui",
            "max": 1
        }
        try:
            response = self.session.get(url, params=params, timeout=5)
            data = response.json()
            if data and data[0] > 0:
                res = data[3][0]
                return {
                    "LOINC_Code": res[0],
                    "CUI_Code": res[2] if len(res) > 2 and res[2] else None
                }
        except Exception as e:
            print(f"Error LOINC for {term}: {e}")
        return None

    def search_cpt(self, term):
        """
        Search for CPT/HCPCS codes (Procedures).
        """
        url = "https://clinicaltables.nlm.nih.gov/api/hcpcs/v3/search"
        params = {
            "terms": term,
            "df": "code,long_description",
            "max": 1
        }
        try:
            response = self.session.get(url, params=params, timeout=5)
            data = response.json()
            if data and data[0] > 0:
                return {"CPT_Code": data[3][0][0]}
        except Exception as e:
            print(f"Error CPT for {term}: {e}")
        return None

    def search_all_codes(self, term, category=None):
        """
        Composite search across multiple terminologies based on category.
        """
        results = {}
        
        # Determine likely terminology domains
        cat_lower = category.lower() if category else ""
        is_med = "med" in cat_lower or "drug" in cat_lower
        is_lab = "lab" in cat_lower or "vital" in cat_lower
        is_proc = "proc" in cat_lower or "imag" in cat_lower or "device" in cat_lower
        
        # 1. Try Clinical Findings / Diagnosis (SNOMED + ICD10)
        # We always try this as it's the broadest
        sno = self.search_snomed(term)
        if sno: results.update({k: v for k, v in sno.items() if v})
        
        icd = self.search_icd10(term)
        if icd: results.update({k: v for k, v in icd.items() if v})
        
        # 2. Specialty searches
        if is_med:
            rx = self.search_rxnorm(term)
            if rx: results.update({k: v for k, v in rx.items() if v})
        
        if is_lab:
            loinc = self.search_loinc(term)
            if loinc: results.update({k: v for k, v in loinc.items() if v})
            
        if is_proc:
            cpt = self.search_cpt(term)
            if cpt: results.update({k: v for k, v in cpt.items() if v})
            
        return results
