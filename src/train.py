import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report

def load_data(filepath='data/ticket_data.csv'):
    """Loads the dataset from the specified CSV file path."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}. Please run generate_data.py first.")
    df = pd.read_csv(filepath)
    print(f"Dataset loaded successfully from {filepath}. Shape: {df.shape}")
    return df

def train_and_evaluate(df):
    """
    Preprocesses, splits the data, trains a RandomForestClassifier,
    evaluates its performance, and saves the trained pipeline.
    """
    # 1. Separate features and target
    # ticket_id is a unique identifier and should be excluded from training features
    X = df.drop(columns=['ticket_id', 'is_sla_breached'])
    y = df['is_sla_breached']
    
    # 2. Split dataset into training (80%) and testing (20%) sets
    # We set a random state to ensure consistency across splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Data split successfully:")
    print(f" - Train set shape: {X_train.shape}")
    print(f" - Test set shape: {X_test.shape}")
    
    # 3. Create preprocessing pipeline
    # We will one-hot encode categorical variables: priority and team.
    # Numerical features (history_breach_rate, ticket_age_hours) are passed through.
    categorical_features = ['priority', 'team']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(drop=None, sparse_output=False, handle_unknown='ignore'), categorical_features)
        ],
        remainder='passthrough'
    )
    
    # 4. Define the complete Pipeline including preprocessor and classifier
    # This prevents data leakage and makes saving the entire modeling pipeline seamless
    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(
            n_estimators=150, 
            random_state=42, 
            max_depth=12,
            min_samples_leaf=4,
            class_weight='balanced'
        ))
    ])
    
    # 5. Train the model pipeline
    print("Training RandomForestClassifier...")
    model_pipeline.fit(X_train, y_train)
    print("Model training complete.")
    
    # 6. Evaluate the model on the test data
    y_pred = model_pipeline.predict(X_test)
    y_prob = model_pipeline.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    print("\n" + "="*40)
    print("MODEL EVALUATION METRICS (TEST SET)")
    print("="*40)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("="*40)
    
    # 7. Save the trained pipeline to /models
    os.makedirs('models', exist_ok=True)
    model_path = os.path.join('models', 'random_forest_model.pkl')
    joblib.dump(model_pipeline, model_path)
    print(f"\nSaved trained pipeline to: {model_path}")
    
    # Save metrics to models/metrics.json
    metrics = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'confusion_matrix': cm.tolist()
    }
    metrics_path = os.path.join('models', 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"Saved evaluation metrics JSON to: {metrics_path}")
    
    return model_pipeline, X_test, y_test, y_pred, y_prob

def export_tableau_outputs(model_pipeline, df_original, X_test, y_test, y_pred, y_prob):
    """
    Generates and saves the Tableau visualization CSVs:
    1. tableau_predictions.csv: The original test rows with predictions.
    2. tableau_feature_importance.csv: Features and importance scores.
    """
    os.makedirs('outputs', exist_ok=True)
    
    # --- Output 1: tableau_predictions.csv ---
    # We map the test features and target back to the original test rows using index
    test_indices = X_test.index
    df_test_original = df_original.loc[test_indices].copy()
    
    # Append predictions and probabilities
    df_test_original['Predicted_SLA_Breach'] = y_pred
    df_test_original['Breach_Probability'] = np.round(y_prob, 4)
    
    predictions_path = os.path.join('outputs', 'tableau_predictions.csv')
    df_test_original.to_csv(predictions_path, index=False)
    print(f"Saved Tableau predictions to: {predictions_path}")
    
    # --- Output 2: tableau_feature_importance.csv ---
    # Extract the fitted preprocessor and classifier
    preprocessor = model_pipeline.named_steps['preprocessor']
    classifier = model_pipeline.named_steps['classifier']
    
    # Extract raw one-hot encoded feature names
    raw_feature_names = preprocessor.get_feature_names_out()
    
    # Clean up feature names to make them look elegant in Tableau
    clean_feature_names = []
    for name in raw_feature_names:
        if name.startswith('cat__'):
            # e.g., 'cat__priority_Critical' -> 'Priority: Critical'
            parts = name.replace('cat__', '').split('_')
            feature_group = parts[0].capitalize()
            feature_val = '_'.join(parts[1:])
            clean_feature_names.append(f"{feature_group}: {feature_val}")
        elif name.startswith('remainder__'):
            # e.g., 'remainder__history_breach_rate' -> 'History Breach Rate'
            clean_name = name.replace('remainder__', '').replace('_', ' ').title()
            clean_feature_names.append(clean_name)
        else:
            clean_feature_names.append(name.replace('_', ' ').title())
            
    # Extract importance scores
    importances = classifier.feature_importances_
    
    # Create the feature importance DataFrame
    df_importance = pd.DataFrame({
        'Feature_Name': clean_feature_names,
        'Importance_Score': np.round(importances, 4)
    }).sort_values(by='Importance_Score', ascending=False)
    
    importance_path = os.path.join('outputs', 'tableau_feature_importance.csv')
    df_importance.to_csv(importance_path, index=False)
    print(f"Saved Tableau feature importances to: {importance_path}")
    
    print("\nFeature Importances:")
    print(df_importance.to_string(index=False))

if __name__ == '__main__':
    df = load_data()
    model, X_test, y_test, y_pred, y_prob = train_and_evaluate(df)
    export_tableau_outputs(model, df, X_test, y_test, y_pred, y_prob)
