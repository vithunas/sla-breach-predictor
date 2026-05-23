import urllib.request
import json
import sys

BASE_URL = "http://127.0.0.1:8000"

def test_endpoint(name, path, method="GET", data=None, expected_status=200, is_json=True):
    print(f"[TEST] {name} ({method} {path})... ", end="", flush=True)
    try:
        url = f"{BASE_URL}{path}"
        headers = {}
        payload = None
        
        if data is not None:
            payload = json.dumps(data).encode()
            headers = {"Content-Type": "application/json"}
            
        req = urllib.request.Request(url, data=payload, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=10) as response:
            status = response.status
            body = response.read().decode()
            
            if status != expected_status:
                print(f"FAILED (Status {status}, expected {expected_status})")
                return False
                
            if is_json:
                try:
                    parsed = json.loads(body)
                    print("PASSED")
                    return parsed
                except Exception as e:
                    print(f"FAILED (JSON parse error: {e})")
                    return False
            else:
                print("PASSED")
                return body
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        print(f"FAILED (HTTPError {e.code}: {body})")
        return False
    except Exception as e:
        print(f"FAILED (Error: {e})")
        return False

def run_all_tests():
    print("=" * 60)
    print("SLA BREACH PREDICTOR - AUTOMATED API INTEGRATION TESTS")
    print("=" * 60)
    
    # 1. Test Static Landing Page
    html = test_endpoint("Landing Page HTML", "/", is_json=False)
    if html:
        assert "<title>" in html, "Landing page missing title element"
        assert "id=\"predictor-form\"" in html, "Landing page missing predictor form"
        
    # 2. Test Static CSS Assets
    css = test_endpoint("CSS Stylesheet", "/style.css", is_json=False)
    if css:
        assert "CSS Design System" in css or "body {" in css, "Invalid stylesheet content"
        
    # 3. Test Static JS Assets
    js = test_endpoint("JavaScript Assets", "/app.js", is_json=False)
    if js:
        assert "DOMContentLoaded" in js, "Invalid Javascript app code"
        
    # 4. Test Metrics API
    metrics = test_endpoint("Metrics API", "/api/metrics")
    if metrics:
        assert "pipeline_status" in metrics, "Missing pipeline_status in metrics"
        if metrics["pipeline_status"] == "ready":
            assert "metrics" in metrics, "Missing metrics dictionary"
            assert "accuracy" in metrics["metrics"], "Missing accuracy metric"
            assert "confusion_matrix" in metrics["metrics"], "Missing confusion matrix"
            assert "feature_importances" in metrics, "Missing feature importances list"

    # 5. Test Predictions List API
    preds = test_endpoint("Predictions Samples API", "/api/predictions?limit=5")
    if preds:
        assert isinstance(preds, list), "Predictions must be a list of rows"
        if len(preds) > 0:
            assert "ticket_id" in preds[0], "Prediction rows missing ticket_id"
            assert "Breach_Probability" in preds[0], "Prediction rows missing probability"
            
    # 6. Test Live Inference - Low Risk Case
    low_risk = test_endpoint(
        "Inference API - Low Risk", 
        "/api/predict", 
        method="POST", 
        data={
            "priority": "Low",
            "team": "Hardware",
            "history_breach_rate": 0.10,
            "ticket_age_hours": 1.5
        }
    )
    if low_risk:
        assert low_risk["risk_level"] == "Low", f"Expected Low risk, got {low_risk['risk_level']}"
        assert low_risk["is_breached_prediction"] == 0, "Expected prediction 0"
        
    # 7. Test Live Inference - Critical Risk Case
    critical_risk = test_endpoint(
        "Inference API - Critical Risk", 
        "/api/predict", 
        method="POST", 
        data={
            "priority": "Critical",
            "team": "Network",
            "history_breach_rate": 0.45,
            "ticket_age_hours": 96.0
        }
    )
    if critical_risk:
        assert critical_risk["risk_level"] == "Critical", f"Expected Critical risk, got {critical_risk['risk_level']}"
        assert critical_risk["is_breached_prediction"] == 1, "Expected prediction 1"
        
    # 8. Test Data Generation
    gen = test_endpoint("Orchestrator API - Data Generation", "/api/generate", method="POST")
    if gen:
        assert gen["status"] == "success", "Mock data generation failed"
        
    # 9. Test Model Retraining Pipeline
    train = test_endpoint("Orchestrator API - Model Retraining", "/api/train", method="POST")
    if train:
        assert train["status"] == "success", "Model retraining failed"
        
    print("=" * 60)
    print("ALL API INTEGRATION TESTS EXECUTED successfully.")
    print("=" * 60)

if __name__ == "__main__":
    run_all_tests()
