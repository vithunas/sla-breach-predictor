# 🎯 SLA Breach Predictor - Premium Operational Dashboard

An end-to-end Machine Learning Operations (MLOps) pipeline and interactive dashboard designed to predict Service Level Agreement (SLA) breach risks for IT service tickets in real time. Powered by a **FastAPI backend** and a premium, responsive **glassmorphic frontend** (HTML5, Vanilla CSS, Vanilla JS, and Chart.js).

---

## 🚀 Key Features

*   **Interactive SLA Breach Simulator**: Enter custom ticket priorities, assigned support teams, historical breach rates, and open hours to compute breach probabilities instantly.
*   **Dynamic Visual Gauge**: An animated, color-shifting circular gauge that visually rates risk levels from **Low** (Safe Green) to **Critical** (Warning Crimson).
*   **Model Explainability & Insights**: Interactive **Chart.js** bar charts displaying Scikit-learn feature importances and a structured Confusion Matrix validator.
*   **Searchable Evaluation Datatable**: Instantly search and filter historical validation predictions by Ticket ID, Priority, or Assigned Team.
*   **Orchestration Deck**: A mini macOS-style terminal console allowing users to trigger mock data configurations (`generate_data.py`) and model retraining (`train.py`) directly from the UI.
*   **API Verification Suite**: Built-in automated integration test runner to validate all static files and endpoint schemas.

---

## 📁 Repository Structure

```text
├── src/
│   ├── static/                  # Glassmorphic Frontend Assets
│   │   ├── index.html           # Dashboard Layout
│   │   ├── style.css            # Styling System & Accents
│   │   └── app.js               # Reactive Elements & Chart.js Configs
│   ├── generate_data.py         # Synthetic Ticket Data Generator
│   ├── train.py                 # Random Forest Training & Evaluation Pipeline
│   ├── main.py                  # FastAPI Backend API Server
│   └── test_endpoints.py        # Automated Integration Tests
├── .gitignore                   # Excludes datasets, logs, and caches
├── README.md                    # Setup & Usage Documentation
└── requirements.txt             # Project Library Dependencies
```

---

## 🛠️ Step-by-Step Setup Guide

Follow these simple steps to install, train, and launch the application locally.

### Prerequisites
Make sure you have **Python 3.10+** and **Git** installed on your system.

### 1. Clone the Repository
Open your terminal or command prompt and run:
```bash
git clone https://github.com/devesh1905/sla-breach-predictor.git
cd sla-breach-predictor
```

### 2. Set Up a Virtual Environment (Recommended)
Create and activate an isolated environment to prevent package version conflicts:

*   **Windows (Command Prompt / PowerShell)**:
    ```bash
    python -m venv venv
    venv\Scripts\activate
    ```
*   **macOS / Linux**:
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

### 3. Install Dependencies
Install all required libraries (Pandas, Scikit-learn, Numpy, FastAPI, Uvicorn, Joblib) using pip:
```bash
pip install -r requirements.txt
```

### 4. Initialize Data & Train the Model
Before running the server, you need to generate the synthetic ticket dataset and train the machine learning classifier:
```bash
python src/train.py
```
*(This will automatically run `generate_data.py` to create `data/ticket_data.csv`, train a Random Forest model, save it under `models/random_forest_model.pkl`, and output performance stats!)*

### 5. Launch the Web Dashboard
Start the FastAPI server:
```bash
python src/main.py
```

### 6. Access the Dashboard
Open your favorite web browser and go to:
👉 **[http://localhost:8000](http://localhost:8000)**

---

## 🧪 Running Automated Tests
To verify that all backend routes, static files, and ML prediction payloads are operating correctly, run the integration test suite:
```bash
python src/test_endpoints.py
```
*(You will see all endpoints return `PASSED` successfully!)*
