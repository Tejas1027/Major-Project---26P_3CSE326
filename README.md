Major-Project---26P_3CSE326/
├── backend/
│   ├── models/
│   │   ├── ednet_kt23_candidate/     # Candidate checkpoint & metadata.json
│   │   ├── ednet_kt23_clean_20261113/# Cleaned training checkpoint & metadata.json
│   │   └── ednet_kt23_full/          # Full EdNet KT23 trained weights (model.pt)
│   ├── data/
│   │   └── quiz_scores.json          # Persistent student assessment records
│   ├── ednet_model.py                # Knowledge tracing model architecture & inference
│   ├── train_ednet_kt2.py            # Training pipeline for EdNet KT2/KT23 models
│   ├── local_question_generator.py   # Automated quiz & question generation logic
│   ├── rag.py                        # Retrieval-Augmented Generation pipeline
│   └── EDNET_KT2.md                  # Model architecture & dataset documentation
├── frontend/
│   ├── src/
│   │   ├── pages/
│   │   │   ├── AITutorChat.jsx       # Conversational AI tutor interface
│   │   │   └── MyScores.jsx          # Student performance & score analytics UI
│   │   └── App.jsx                   # Main application routing & layout
│   ├── vite.config.js                # Vite bundler & proxy configuration
│   └── package.json                  # Frontend dependencies & scripts
├── .gitignore                        # Excludes venv, node_modules, .env, and cache files
└── README.md                         # Project documentation