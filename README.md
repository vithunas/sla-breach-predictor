# SLA Breach Predictor - ML Operations Dashboard

A premium, highly interactive machine learning web application built to predict **SLA (Service Level Agreement) breach risks** for IT support tickets in real-time. It features a high-performance **FastAPI backend**, an explainable **Random Forest classifier**, and a stunning **dark glassmorphic UI dashboard** styled with custom Vanilla CSS and interactive **Chart.js** visualizations.

---

## Key Features
*   🎯 **Real-time Inference**: Enter ticket attributes (Priority, Team, Historical Breach Rate, Open Hours) to instantly compute breach probabilities.
*   📊 **Visual ML Explainability**: Horizontal bar charts displaying relative feature weights and a styled interactive Confusion Matrix.
*   📈 **Validation Datatable**: Fully searchable/filterable list of model outputs vs. true historical outcomes.
*   ⚡ **Pipeline Automation Deck**: Triggers dataset regeneration and model retraining directly from the UI with console stdout logging.

---

## Getting Started: Run it in 5 Simple Steps

Follow these instructions to clone the project, install dependencies, train the model, and launch the web server on your local machine.

### Step 1: Clone the Repository
Open your terminal and run:
```bash
git clone https://github.com/devesh1905/sla-breach-predictor.git
cd sla-breach-predictor
```

### Step 2: Install Dependencies
Ensure you have Python 3.10+ installed, then install the required libraries:
```bash
pip install -r requirements.txt
```

### Step 3: Generate Mock Data
Generate the synthetic dataset of IT support tickets (`data/ticket_data.csv`):
```bash
python src/generate_data.py
```

### Step 4: Train the ML Model
Train the Random Forest classifier and export the model metrics JSON and Tableau CSVs:
```bash
python src/train.py
```

### Step 5: Launch the Server
Start the FastAPI server:
```bash
python src/main.py
```

---

## Access the Dashboard
Once the server is running, open your web browser and navigate to:
👉 **[http://localhost:8000](http://localhost:8000)**

---

## File Structure
```text
sla-breach-predictor/
│
├── data/                       # [Git Ignored] Generated mock datasets
├── models/                     # [Git Ignored] Trained joblib models & metrics
├── outputs/                    # [Git Ignored] Tableau/CSV visualization files
│
├── src/                        # Application source code
│   ├── static/                 # Frontend assets
│   │   ├── index.html          # Glassmorphic HTML landing page
│   │   ├── style.css           # Premium dark-theme stylesheet
│   │   └── app.js              # Interactive UI event handlers & charts
│   │
│   ├── generate_data.py        # Dataset generation pipeline
│   ├── train.py                # Model training & metrics export pipeline
│   ├── main.py                 # FastAPI application server
│   └── test_endpoints.py       # Automated integration test suite
│
├── .gitignore                  # Git rules to exclude cache and large datasets
└── requirements.txt            # Python dependencies (Pandas, Scikit-learn, FastAPI, etc.)
```

---

## Verification
You can run the automated endpoint integration tests to verify the entire system's functionality:
```bash
python src/test_endpoints.py
```
