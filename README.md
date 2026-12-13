# CareCoord AI — Early Intervention Scheduling & Care Coordination Assistant

**Live Demo:** [https://py112final-ksmgrtc6w7xsqbqekamboo.streamlit.app/]

## Business Overview
**CareCoord AI** is a Retrieval-Augmented Generation (RAG) web application designed for **Early Intervention (EI) Service Coordinators and Pediatric Therapists (OT, PT, SLP)**. Staff can query agency scheduling policies, Regional Center Early Start guidelines, de-identified client caseload preferences, and therapist availability in natural language—receiving grounded, citation-backed responses.

> **Privacy Note:** All client and therapist records included in `data/` are 100% synthetic and de-identified for demonstration purposes.

## Project Structure
```text
final/
├── app.py                              # Streamlit web UI, pink theme, and auto-loading startup
├── requirements.txt                    # Python dependencies (streamlit, google-genai, numpy)
├── README.md                           # Project documentation, setup, and live demo link
├── data/
│   ├── scheduling_policy.txt           # Cancellation, makeup session, and telehealth rules
│   ├── regional_center_guidelines.txt  # Early Start service unit, bilingual, and transition rules
│   ├── client_caseload.json            # Synthetic de-identified client UCI records
│   └── therapists.json                 # Synthetic therapist specialties, areas, and schedules
└── rag/
    ├── __init__.py                     # Package initializer
    ├── document_loader.py              # DocumentProcessor: .txt/.json extraction & chunking
    ├── knowledge_index.py              # KnowledgeIndex: gemini-embedding-001 & cosine similarity
    └── care_assistant.py               # CareAssistant: prompt template & gemini-3.5-flash-lite
```

## How to Build & Run Locally
1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd py112_final
   ```
2. **Install dependencies:**
   ```bash
   pip3 install -r requirements.txt
   ```
3. **Set your Google Gemini API key as an environment variable:**
   ```bash
   export GEMINI_API_KEY="your-gemini-api-key"
   ```
4. **Launch the Streamlit application:**
   ```bash
   python3 -m streamlit run app.py
   ```
   The app will open automatically at `http://localhost:8501` and pre-load all sample files from `data/`.

## Cloud Deployment (Streamlit Community Cloud)
1. Push this repository to GitHub (API keys are never committed to the repository).
2. Sign in to [share.streamlit.io](https://streamlit.io) and click **New app**.
3. Select repository `stefanieslc/py112_final`, branch `main`, and main file `app.py`.
4. Under **Advanced settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your-gemini-api-key"
   ```
5. Click **Deploy** to generate the public web URL.
