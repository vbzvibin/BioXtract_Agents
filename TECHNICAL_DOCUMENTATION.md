# Technical Documentation: BioXtract Multi-Agent Clinical Engine

BioXtract is an advanced Medical Information Extraction and Clinical Decision Support system powered by a multi-agent orchestration layer built on `LangGraph`.

## 1. System Architecture

The application follows a modular architecture consisting of three primary layers:

- **Presentation Layer**: Streamlit UI with premium CSS, real-time status orchestration, and dynamic PHI masking.
- **Orchestration Layer (LangGraph)**: A state-aware multi-agent graph that manages the clinical reasoning flow.
- **Knowledge/Tool Layer**: External biomedical APIs (RxNav, ClinicalTables) and the LLM (OpenAI GPT-4o).

## 2. Agentic Workflow (LangGraph)

The clinical engine uses a `StateGraph` to ensure clinical data is extracted, validated, and analyzed in a structured sequence.

```mermaid
graph TD
    Start((Start)) --> Extractor[Extractor Agent]
    Extractor --> Coder[Coding Specialist Agent]
    Coder --> Presence[Presence Check Agent]
    Presence --> CDS[CDS Analyzer Agent]
    CDS --> Summary[Summary & Synthesis Agent]
    Summary --> End((End))

    subgraph "Knowledge Layer"
        Coder -- "NLM ClinicalTables" --> ICD10[ICD-10-CM]
        Coder -- "RxNav API" --> RxNorm[RxNorm]
    end
```

### Specialized Agent Roles

| Agent                         | Responsibility                                                                            | Output                                                   |
| :---------------------------- | :---------------------------------------------------------------------------------------- | :------------------------------------------------------- |
| **Extractor Agent**           | Performs deep Clinical NER to identify symptoms, meds, labs, and admin data.              | Structured list of candidate entities.                   |
| **Coding Specialist Agent**   | Uses `BioMedicalTools` to map candidate terms to validated medical codes.                 | Entities enriched with SNOMED, ICD-10, and RxNorm codes. |
| **Presence Check Agent**      | Specifically verifies user-requested terms (e.g., "Alzheimer") for presence and severity. | Boolean presence results with clinical reasoning.        |
| **CDS Analyzer Agent**        | Holistic risk assessment (Drug-Allergy, Lab abnormalities, Guideline Gaps).               | Priority-coded (High/Med/Low) professional alerts.       |
| **Summary & Synthesis Agent** | Generates a high-level clinical assessment and reformats data for the UI.                 | Final Consolidated JSON + Clinical Assessment & Plan.    |

## 3. Biomedical Tools & APIs

The `BioMedicalTools` class provides a robust interface for real-world medical data validation:

- **ICD-10-CM Mapping**: Uses NLM ClinicalTables Keyword Search API.
- **RxNorm Identification**: Uses RxNav Approximate Term Match for medication standardisation.
- **SNOMED-CT Lookup**: Integrated via ClinicalTables conditions mapping.

## 4. Key Technical Features

### Futuristic Portfolio Table

The results table has been simplified into 3 high-impact columns for maximum physician efficiency:

- **Clinical Identity**: Combines Category, Term, and Medical Codes (ICD-10/RxNorm) into a single high-density field.
- **Structured Portfolio**: Contextual details, values, and modifiers formatted for quick scanning.
- **Clinical Gravity**: Real-time risk assessment and priority levels (e.g., 🚨 High Risk vs Routine Monitoring).

### High-Velocity Performance Optimization

The system is engineered for sub-second agentic responses through:

- **Parallel Orchestration**: Independent agents (Coding & Presence Check) execute concurrently in the LangGraph.
- **Multi-Threaded Tooling**: The Coding Agent uses `ThreadPoolExecutor` to validate 10+ medical entities in parallel.
- **Hybrid LLM Strategy**: Uses `gpt-4o-mini` for high-speed extraction and `gpt-4o` for deep clinical reasoning.
- **Connection Pooling**: Uses `requests.Session` to reuse TCP connections for biomedical API lookups.

### Dynamic PHI Masking

The system provides two-stage de-identification:

1. **Input Masking**: Regex-based redaction of text before agentic processing.
2. **Output Masking**: Character-accurate (`*` per char) dynamic toggle that masks structured results in the portfolio table and narrative summary instantly.

## 5. Technology Stack

- **Language**: Python 3.9+
- **Agent Framework**: LangGraph (LangChain)
- **LLM**: OpenAI GPT-4o
- **Terminlogy Service**: NLM REST APIs
- **UI Framework**: Streamlit (Customized with CSS/Glassmorphism)
