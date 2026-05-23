// Application Logic - SLA Breach Predictor Dashboard

document.addEventListener("DOMContentLoaded", () => {
    // API State and Data Cache
    let predictionsCache = [];
    let featureChartInstance = null;

    // DOM Elements
    const elements = {
        // KPIs
        valAccuracy: document.getElementById("val-accuracy"),
        valPrecision: document.getElementById("val-precision"),
        valRecall: document.getElementById("val-recall"),
        
        // Form Inputs
        inputPriority: document.getElementById("input-priority"),
        inputTeam: document.getElementById("input-team"),
        inputBreachRate: document.getElementById("input-breach-rate"),
        valBreachRate: document.getElementById("val-breach-rate"),
        inputAge: document.getElementById("input-age"),
        valAge: document.getElementById("val-age"),
        predictorForm: document.getElementById("predictor-form"),
        btnPredict: document.getElementById("btn-predict"),
        
        // Single Prediction Results
        predictionResult: document.getElementById("prediction-result"),
        resultGaugeFill: document.getElementById("result-gauge-fill"),
        resultProb: document.getElementById("result-prob"),
        resultRiskLevel: document.getElementById("result-risk-level"),
        resultTitle: document.getElementById("result-title"),
        resultDesc: document.getElementById("result-desc"),
        resultDecision: document.getElementById("result-decision"),
        
        // Tabs
        tabBtns: document.querySelectorAll(".tab-btn"),
        tabContents: document.querySelectorAll(".tab-content"),
        
        // Pipeline Controls
        btnGenerateData: document.getElementById("btn-generate-data"),
        btnTrainModel: document.getElementById("btn-train-model"),
        btnRefreshData: document.getElementById("btn-refresh-data"),
        pipelineStatusText: document.getElementById("pipeline-status-text"),
        consoleLogs: document.getElementById("console-logs"),
        modelStatusDot: document.getElementById("model-status-dot"),
        modelStatusLabel: document.getElementById("model-status-label"),
        
        // Datatable
        searchPredictions: document.getElementById("search-predictions"),
        tableBody: document.getElementById("table-body"),
        
        // Toast Container
        toastContainer: document.getElementById("toast-container")
    };

    // --- Helper: Toast System ---
    function showToast(title, message) {
        const toast = document.createElement("div");
        toast.className = "toast";
        toast.innerHTML = `
            <div class="toast-header">
                <span>${title}</span>
                <span style="cursor:pointer; opacity:0.6" onclick="this.parentElement.parentElement.remove()">✕</span>
            </div>
            <div class="toast-body">${message}</div>
        `;
        elements.toastContainer.appendChild(toast);
        setTimeout(() => {
            toast.style.opacity = '0';
            setTimeout(() => toast.remove(), 300);
        }, 5000);
    }

    // --- Helper: Append log to mini console ---
    function logToConsole(text, append = true) {
        const timestamp = new Date().toLocaleTimeString();
        const formattedText = `[${timestamp}] ${text}\n`;
        if (append) {
            elements.consoleLogs.innerHTML += formattedText;
        } else {
            elements.consoleLogs.innerHTML = formattedText;
        }
        elements.consoleLogs.scrollTop = elements.consoleLogs.scrollHeight;
    }

    // --- Tab Switcher ---
    elements.tabBtns.forEach(btn => {
        btn.addEventListener("click", () => {
            elements.tabBtns.forEach(b => b.classList.remove("active"));
            elements.tabContents.forEach(c => c.classList.add("hidden"));
            
            btn.classList.add("active");
            const tabId = btn.getAttribute("data-tab");
            document.getElementById(tabId).classList.remove("hidden");
        });
    });

    // --- Range Input Slider Sync ---
    elements.inputBreachRate.addEventListener("input", (e) => {
        elements.valBreachRate.innerText = `${parseFloat(e.target.value).toFixed(1)}%`;
    });
    
    elements.inputAge.addEventListener("input", (e) => {
        elements.valAge.innerText = `${e.target.value} hrs`;
    });

    // --- API Calls: Fetch Model Metrics & Features ---
    async function fetchDashboardMetrics() {
        try {
            logToConsole("Loading model metrics from backend...");
            const response = await fetch("/api/metrics");
            const data = await response.json();
            
            if (data.pipeline_status === "not_trained") {
                logToConsole("WARNING: Machine learning pipeline has not been trained yet.");
                showToast("Pipeline Notice", "Please click 'Retrain Model Pipeline' to train and evaluate the model first.");
                elements.modelStatusDot.className = "indicator-dot status-training";
                elements.modelStatusLabel.innerText = "Model: Untrained";
                return;
            }

            elements.modelStatusDot.className = "indicator-dot status-active";
            elements.modelStatusLabel.innerText = "Model: Ready";

            // 1. Populate Metrics Cards
            const acc = (data.metrics.accuracy * 100).toFixed(1);
            const prec = (data.metrics.precision * 100).toFixed(1);
            const rec = (data.metrics.recall * 100).toFixed(1);
            
            elements.valAccuracy.innerText = `${acc}%`;
            elements.valPrecision.innerText = `${prec}%`;
            elements.valRecall.innerText = `${rec}%`;

            // 2. Populate Confusion Matrix Grid
            const cm = data.metrics.confusion_matrix;
            if (cm && cm.length === 2) {
                const tn = cm[0][0];
                const fp = cm[0][1];
                const fn = cm[1][0];
                const tp = cm[1][1];
                const total = tn + fp + fn + tp;
                
                document.getElementById("cm-tn").querySelector(".cm-value").innerText = tn;
                document.getElementById("cm-tn-pct").innerText = `${((tn / total) * 100).toFixed(1)}%`;
                
                document.getElementById("cm-fp").querySelector(".cm-value").innerText = fp;
                document.getElementById("cm-fp-pct").innerText = `${((fp / total) * 100).toFixed(1)}%`;
                
                document.getElementById("cm-fn").querySelector(".cm-value").innerText = fn;
                document.getElementById("cm-fn-pct").innerText = `${((fn / total) * 100).toFixed(1)}%`;
                
                document.getElementById("cm-tp").querySelector(".cm-value").innerText = tp;
                document.getElementById("cm-tp-pct").innerText = `${((tp / total) * 100).toFixed(1)}%`;
            }

            // 3. Render Feature Importance Bar Chart
            renderFeatureImportanceChart(data.feature_importances);
            logToConsole("Model metrics and feature weights loaded successfully.");

        } catch (error) {
            logToConsole(`ERROR fetching metrics: ${error.message}`);
            showToast("Server Connection Failed", "Unable to pull live model metrics.");
        }
    }

    // --- Render Feature Importance Chart (Chart.js) ---
    function renderFeatureImportanceChart(features) {
        if (!features || features.length === 0) return;

        // Sort descending
        features.sort((a, b) => b.Importance_Score - a.Importance_Score);

        const labels = features.map(f => f.Feature_Name);
        const scores = features.map(f => f.Importance_Score);

        const ctx = document.getElementById("chart-feature-importance").getContext("2d");
        
        if (featureChartInstance) {
            featureChartInstance.destroy();
        }

        // Generate gorgeous neon gradient for bars
        const gradient = ctx.createLinearGradient(0, 0, 400, 0);
        gradient.addColorStop(0, '#8b5cf6'); // Purple
        gradient.addColorStop(1, '#06b6d4'); // Cyan

        featureChartInstance = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Importance Score',
                    data: scores,
                    backgroundColor: gradient,
                    borderColor: 'rgba(255, 255, 255, 0.08)',
                    borderWidth: 1,
                    borderRadius: 5,
                    barThickness: 14
                }]
            },
            options: {
                indexAxis: 'y',
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        backgroundColor: '#0a0814',
                        titleFont: { family: 'Inter', size: 12, weight: 'bold' },
                        bodyFont: { family: 'Inter', size: 12 },
                        borderColor: 'rgba(255, 255, 255, 0.1)',
                        borderWidth: 1,
                        displayColors: false,
                        padding: 10,
                        callbacks: {
                            label: function(context) {
                                return ` Weight: ${(context.raw * 100).toFixed(2)}%`;
                            }
                        }
                    }
                },
                scales: {
                    x: {
                        grid: { color: 'rgba(255, 255, 255, 0.03)' },
                        ticks: {
                            color: '#94a3b8',
                            font: { family: 'Inter', size: 10 },
                            callback: function(val) { return `${(val * 100).toFixed(0)}%`; }
                        }
                    },
                    y: {
                        grid: { display: false },
                        ticks: {
                            color: '#e2e8f0',
                            font: { family: 'Inter', size: 11, weight: '500' }
                        }
                    }
                }
            }
        });
    }

    // --- API Calls: Fetch Validation Predictions ---
    async function fetchHistoricalPredictions() {
        try {
            const response = await fetch("/api/predictions?limit=100");
            if (!response.ok) {
                throw new Error("Predictions file missing or server error.");
            }
            predictionsCache = await response.json();
            renderPredictionsTable(predictionsCache);
        } catch (error) {
            logToConsole(`Note: No historical model predictions available to display yet.`);
            elements.tableBody.innerHTML = `
                <tr>
                    <td colspan="9" class="text-center py-4 text-muted">
                        No historical predictions found. Retrain the model to populate table.
                    </td>
                </tr>
            `;
        }
    }

    // --- Render Predictions Datatable ---
    function renderPredictionsTable(predictions) {
        if (!predictions || predictions.length === 0) {
            elements.tableBody.innerHTML = `
                <tr>
                    <td colspan="9" class="text-center py-4 text-muted">No predictions found.</td>
                </tr>
            `;
            return;
        }

        elements.tableBody.innerHTML = "";
        predictions.forEach(row => {
            const tr = document.createElement("tr");
            
            const isBreachActual = row.is_sla_breached === 1;
            const isBreachPredicted = row.Predicted_SLA_Breach === 1;
            const isCorrect = isBreachActual === isBreachPredicted;
            
            const probPercent = (row.Breach_Probability * 100).toFixed(1);
            
            tr.innerHTML = `
                <td style="font-family: var(--font-mono); font-weight:600;">${row.ticket_id}</td>
                <td>
                    <span class="risk-badge ${row.priority === 'Critical' ? 'risk-critical' : row.priority === 'High' ? 'risk-high' : row.priority === 'Medium' ? 'risk-medium' : 'risk-low'}">
                        ${row.priority}
                    </span>
                </td>
                <td>${row.team}</td>
                <td class="text-right" style="font-family: var(--font-mono);">${(row.history_breach_rate * 100).toFixed(1)}%</td>
                <td class="text-right" style="font-family: var(--font-mono);">${row.ticket_age_hours.toFixed(1)} hrs</td>
                <td class="text-center">
                    <span class="table-badge ${isBreachActual ? 'badge-breach' : 'badge-ontime'}">
                        ${isBreachActual ? 'BREACHED' : 'ON-TIME'}
                    </span>
                </td>
                <td class="text-right" style="font-family: var(--font-mono); font-weight:600; color: ${row.Breach_Probability > 0.6 ? '#ef4444' : '#94a3b8'}">
                    ${probPercent}%
                </td>
                <td class="text-center">
                    <span class="table-badge ${isBreachPredicted ? 'badge-breach' : 'badge-ontime'}">
                        ${isBreachPredicted ? 'BREACH' : 'ON-TIME'}
                    </span>
                </td>
                <td class="text-center">
                    <span class="table-badge ${isCorrect ? 'badge-match' : 'badge-miss'}">
                        ${isCorrect ? 'MATCH' : 'MISS'}
                    </span>
                </td>
            `;
            elements.tableBody.appendChild(tr);
        });
    }

    // --- Local Client Search Filtering ---
    elements.searchPredictions.addEventListener("input", (e) => {
        const query = e.target.value.toLowerCase().trim();
        if (!query) {
            renderPredictionsTable(predictionsCache);
            return;
        }

        const filtered = predictionsCache.filter(row => {
            return row.ticket_id.toLowerCase().includes(query) ||
                   row.priority.toLowerCase().includes(query) ||
                   row.team.toLowerCase().includes(query);
        });
        
        renderPredictionsTable(filtered);
    });

    // --- Interactive Form: SLA Predictor Submission ---
    elements.predictorForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        
        // Get form values
        const payload = {
            priority: elements.inputPriority.value,
            team: elements.inputTeam.value,
            history_breach_rate: parseFloat(elements.inputBreachRate.value) / 100,
            ticket_age_hours: parseFloat(elements.inputAge.value)
        };

        // UI Loading State
        elements.btnPredict.disabled = true;
        elements.btnPredict.querySelector(".btn-text").innerText = "ANALYZING SERVICE PERFORMANCE...";
        elements.btnPredict.querySelector(".btn-loader").classList.remove("hidden");
        
        try {
            const response = await fetch("/api/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });

            if (!response.ok) {
                const errData = await response.json();
                throw new Error(errData.detail || "Server inference error.");
            }

            const result = await response.json();
            
            // Show outcome card
            elements.predictionResult.classList.remove("hidden");
            
            // Update probability percentage
            const probPct = (result.breach_probability * 100).toFixed(1);
            elements.resultProb.innerText = `${probPct}%`;

            // Draw Risk Gauge Circle Offset (Circumference = 264)
            const offset = 264 * (1 - result.breach_probability);
            elements.resultGaugeFill.style.strokeDashoffset = offset;

            // Set dynamic styles depending on risk outcome
            elements.resultRiskLevel.className = "risk-badge";
            let strokeColor = "";
            let riskTitle = "";
            let riskDesc = "";
            let outcomeLabel = "";

            if (result.risk_level === "Low") {
                elements.resultRiskLevel.classList.add("risk-low");
                strokeColor = "#10b981"; // green
                riskTitle = "Low SLA Risk Profile";
                riskDesc = "Operating securely within standard margins. This ticket is projected to conclude comfortably within scheduled limits.";
                outcomeLabel = "Outcome: Safe On-Time";
            } else if (result.risk_level === "Medium") {
                elements.resultRiskLevel.classList.add("risk-medium");
                strokeColor = "#f59e0b"; // yellow
                riskTitle = "Nominal SLA Risk";
                riskDesc = "Sufficient resolution capacity exists. Continue active ticket processing with standard monitoring thresholds.";
                outcomeLabel = "Outcome: Likely On-Time";
            } else if (result.risk_level === "High") {
                elements.resultRiskLevel.classList.add("risk-high");
                strokeColor = "#f97316"; // orange
                riskTitle = "Elevated SLA Breach Risk";
                riskDesc = "Target response margins are constrained. Prioritization recommended to avoid queue SLA expiration.";
                outcomeLabel = "Outcome: Elevated Threat";
            } else {
                elements.resultRiskLevel.classList.add("risk-critical");
                strokeColor = "#ef4444"; // red
                riskTitle = "CRITICAL BREACH THREAT";
                riskDesc = "Model predicts SLA breach will occur immediately under current pacing. Escalation and active re-routing suggested.";
                outcomeLabel = "Outcome: Projected Breach";
            }

            elements.resultRiskLevel.innerText = `${result.risk_level} RISK`;
            elements.resultGaugeFill.style.stroke = strokeColor;
            elements.resultTitle.innerText = riskTitle;
            elements.resultDesc.innerText = riskDesc;
            elements.resultDecision.innerHTML = `<span class="meta-dot" style="background-color: ${strokeColor}"></span> ${outcomeLabel}`;

            showToast("Risk Assessment Ready", `Model predicts ${probPct}% chance of SLA breach.`);
            logToConsole(`Live Prediction Complete: ${result.risk_level} risk, prob: ${result.breach_probability}`);

        } catch (error) {
            logToConsole(`ERROR performing prediction: ${error.message}`);
            showToast("Prediction Failed", error.message);
        } finally {
            elements.btnPredict.disabled = false;
            elements.btnPredict.querySelector(".btn-text").innerText = "ANALYZE BREACH PROBABILITY";
            elements.btnPredict.querySelector(".btn-loader").classList.add("hidden");
        }
    });

    // --- Pipeline Trigger: Regenerate Mock Data ---
    elements.btnGenerateData.addEventListener("click", async () => {
        elements.btnGenerateData.disabled = true;
        elements.pipelineStatusText.innerText = "Generating Data...";
        elements.pipelineStatusText.className = "kpi-mini-value neon-cyan";
        logToConsole("Starting mock data generation process (generate_data.py)...");
        
        try {
            const response = await fetch("/api/generate", { method: "POST" });
            const data = await response.json();
            
            if (response.ok) {
                logToConsole("Mock Data Generation Complete. Logs:\n" + data.output);
                showToast("Dataset Generated", "5,500 mock ticket records written to data/ticket_data.csv successfully.");
            } else {
                throw new Error(data.detail || "Script failed.");
            }
        } catch (error) {
            logToConsole(`ERROR generating data: ${error.message}`);
            showToast("Data Generation Failed", error.message);
        } finally {
            elements.btnGenerateData.disabled = false;
            elements.pipelineStatusText.innerText = "Idle";
        }
    });

    // --- Pipeline Trigger: Retrain Model ---
    elements.btnTrainModel.addEventListener("click", async () => {
        elements.btnTrainModel.disabled = true;
        elements.pipelineStatusText.innerText = "Training Model...";
        elements.pipelineStatusText.className = "kpi-mini-value neon-cyan";
        elements.modelStatusDot.className = "indicator-dot status-training";
        elements.modelStatusLabel.innerText = "Model: Training...";
        logToConsole("Triggering Random Forest model retraining pipeline (train.py)...");
        
        try {
            const response = await fetch("/api/train", { method: "POST" });
            const data = await response.json();
            
            if (response.ok) {
                logToConsole("Model Retraining Pipeline Finished. Logs:\n" + data.output);
                showToast("Training Complete", "Random Forest pipeline successfully updated in memory.");
                
                // Refresh all frontend data
                await fetchDashboardMetrics();
                await fetchHistoricalPredictions();
            } else {
                throw new Error(data.detail || "Script failed.");
            }
        } catch (error) {
            logToConsole(`ERROR retraining model: ${error.message}`);
            showToast("Model Training Failed", error.message);
        } finally {
            elements.btnTrainModel.disabled = false;
            elements.pipelineStatusText.innerText = "Idle";
        }
    });

    // --- Global Refresh Button ---
    elements.btnRefreshData.addEventListener("click", async () => {
        elements.btnRefreshData.disabled = true;
        showToast("Refreshing Data", "Syncing dashboard with backend...");
        await fetchDashboardMetrics();
        await fetchHistoricalPredictions();
        setTimeout(() => {
            elements.btnRefreshData.disabled = false;
        }, 1000);
    });

    // --- Initialization on page load ---
    async function init() {
        logToConsole("Initializing Dashboard Assets...", false);
        await fetchDashboardMetrics();
        await fetchHistoricalPredictions();
    }

    init();
});
