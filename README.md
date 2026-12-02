# AI Generated Personalised Learning Assistant with Automated Notes and Quiz Generation
**Course / Project Code:** 26P_3CSE326 (Major Project)  
**Tech Stack:** React (Vite) • Python • PyTorch (EdNet KT2/KT23) • Retrieval-Augmented Generation (RAG) • Local LMS Question Generation

---

## 1. Project Overview
Traditional e-learning platforms deliver static content and uniform quizzes regardless of a student's current mastery level. This project is an **AI-powered personalized learning assistant** that combines **Deep Knowledge Tracking (EdNet KT2/KT23)**, **Retrieval-Augmented Generation (RAG)**, and **automated question generation** to adapt study material, tutoring responses, and assessments to each student's real-time performance.

### Key Objectives
* **Knowledge State Tracking:** Predict student mastery and future response probability using PyTorch models trained on the EdNet dataset (`ednet_kt23`).
* **Context-Aware AI Tutoring:** Provide accurate, syllabus-grounded explanations through an interactive AI Tutor Chat powered by a custom RAG pipeline.
* **Automated Quiz & Note Generation:** Dynamically generate practice questions and structured revision notes based on weak topics identified in the user's score history.
* **Performance Analytics:** Track quiz attempts, accuracy trends, and topic-level mastery on a dedicated student dashboard.

---

## 2. System Architecture & Workflow
```text
+--------------------+       REST API / JSON       +-----------------------------------+
|  Frontend (React)  | <-------------------------> |         Backend (Python)          |
|  - AI Tutor Chat   |                             |  - RAG Context Engine (rag.py)    |
|  - Adaptive Quiz   |                             |  - Question Generator             |
|  - My Scores View  |                             |  - EdNet KT2/KT23 Inference Model |
+--------------------+                             +-----------------------------------+
                                                              |
                                               +-----------------+-----------------+
                                               |                               |
                                           +--------------------+              +--------------------+
                                           |  PyTorch Weights  |               |   Quiz & Score    |
                                           |   (model.pt)      |               |  Storage (JSON)   |
                                           +-------------------+              +--------------------`
```

---

## 3. Core Features
1. **Interactive AI Tutor Chat (`AITutorChat.jsx`):**
   * Answers conceptual doubts using Retrieval-Augmented Generation (`rag.py`) so responses stay aligned with course material rather than hallucinating.
2. **Adaptive Knowledge Tracking (`EdInet_model.py` & `train_ednet_kt2.py`):**
   * Evaluates student interaction sequences using trained EdNet KT2/KT23 neural network checkpoints (`model.pt`) to estimate topic proficiency.
3. **Automated Question Generation (`local_question_generator.py`):**
   * Synthesizes fresh multiple-choice and conceptual questions on demand for continuous self-assessment.
4. **Score & Mastery Analytics (`MyScores.jsx`):**
   * Logs quiz outcomes (`quiz_scores.json`) and visualizes accuracy, historical attempts, and areas needing revision.

---

## 4. Repository Structure
```text
Major-Project---26P_3CSE326/
├── backend/
    ├── models/
    │    ├── ednet_kt23_candidate/     # Candidate checkpoint & metadata.json
    │    ├── ednet_kt23_clean_20261113/# Cleaned training checkpoint & metadata.json
    │    └── ednet_kt23_full/          # Full EdInet KT23 trained weights (model.pt)
    ├── data/
    │    └── quiz_scores.json          # Persistent student assessment records
    ├── ednet_model.py                # Knowledge tracking model architecture & inference
    ├── train_ednet_kt2.py            # Training pipeline for EdNet KT2/KT23 models
    ├── local_question_generator.py   # Automated quiz & question generation logic
    ├── rag.py                        # Retrieval-Augmented Generation pipeline
    └── EDRET_KT2.md                  # Model architecture & dataset documentation
├── frontend/
    ├── src/
    │    ├── pages/
    │    │    ├── AITutorChat.jsx       # Conversational AI tutor interface
    │    │    └── MyScores.jsx          # Student performance & score analytics UI
    │    └── App.jsx                   # Main application routing & layout
    ├── vite.config.js                # Vite bundler & proxy configuration
    └── package.json                  # Frontend dependencies & scripts
*├── .gitignore                        # Excludes venv, node_modules, .env, and cache files
⦔── README.md                          # Project documentation
```

---

## 5. Installation & Setup Guide

### Prerequisites
* **Python 3.9+** (with `pip`)
* **Node.js 18+** (with `npm`)

### Step 1: Clone the Repository
```bash
git clone https://github.com/Tejas1027/Major-Project---26P_3CSE326.git
cd Major-Project---26P_3CSE326
```

### Step 2: Backend Setup
```bash
cd backend
python -m venv venv

# Activate virtual environment:
# Windows:
venv\Scripts\activate
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
```
Create a `.env` file inside `backend/` with your required API keys:
```env
GEMINI_API_KEY=your_api_key_here
```
Start the backend server:
```bash
python app.py
```

### Step 3: Frontend Setup
Open a new terminal window and run:
```bash
cd frontend
npm install
npm run dev
```
Open the local URL shown in the terminal (typically `http://localhost:5173`) in your browser.

---

## 6. Model Training & Evaluation Details
* **Dataset:** EdNet (Large-scale hierarchical educational interaction dataset).
* **Architecture:** Knowledge Tracking (KT2/KT23) sequence modeling implemented in PyTorch (`train_ednet_kt2.py`).
* **Checkpoints:** Stored under `backend/models/` alongside `metadata.json` files recording hyperparameters, feature dimensions, and validation metrics. Detailed technical notes are available in `backend/EDNET_KT2.md`.

---

## 7. Future Enhancements
* Spaced-repetition scheduling driven by EdNet forgetting-curve predictions.
* PDF / Lecture-slide upload directly from the UI to expand the RAG knowledge base dynamically.
* Multi-user authentication and role-based faculty analytics dashboard.

---

## 8. Contributors
* **Akshat Raj:** Backend Architecture, RAG Pipeline, EdNet Model Integration & Frontend Development
* **Tejas (`Tejas1027`):** Project Collaboration & Repository Management
