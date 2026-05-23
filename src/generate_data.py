import os
import numpy as np
import pandas as pd

def generate_mock_data(n_rows=5000, random_seed=42):
    """
    Generates synthetic IT service ticket data and saves it to a CSV file.
    
    Parameters:
    n_rows (int): The number of ticket rows to generate.
    random_seed (int): The random seed for reproducibility.
    """
    np.random.seed(random_seed)
    
    # 1. Generate unique ticket IDs
    ticket_ids = [f"TKT-{i:05d}" for i in range(1, n_rows + 1)]
    
    # 2. Define priority categories and their probabilities
    priorities = ['Low', 'Medium', 'High', 'Critical']
    priority_probs = [0.4, 0.35, 0.18, 0.07]
    priority_choices = np.random.choice(priorities, size=n_rows, p=priority_probs)
    
    # 3. Define team categories and their probabilities
    teams = ['Network', 'Application', 'Hardware', 'Cloud', 'Database']
    team_probs = [0.2, 0.3, 0.15, 0.2, 0.15]
    team_choices = np.random.choice(teams, size=n_rows, p=team_probs)
    
    # 4. Generate historical breach rate based on the team (with some variance)
    # Define a base historical breach rate for each team to make the data realistic
    team_base_rates = {
        'Network': 0.38,
        'Application': 0.28,
        'Hardware': 0.12,
        'Cloud': 0.32,
        'Database': 0.22
    }
    
    history_breach_rates = []
    for team in team_choices:
        base = team_base_rates[team]
        # Add random noise to the historical rate for each agent/team assignment
        noise = np.random.uniform(-0.05, 0.05)
        history_breach_rates.append(round(max(0.01, min(0.99, base + noise)), 3))
    
    # 5. Generate ticket age in hours (e.g., how long the ticket has been open)
    # Most tickets are resolved quickly, but some linger. Use a combination of uniform and exponential.
    ticket_ages = np.random.uniform(1.0, 120.0, size=n_rows)
    
    # 6. Calculate target variable: is_sla_breached
    # We will use a logistic regression logic to compute breach probability 'p'
    # features will have different weights
    # Priority weights
    priority_weights = {
        'Low': -2.5,
        'Medium': -0.8,
        'High': 1.2,
        'Critical': 3.0
    }
    
    # Calculate logit: log(p / (1 - p))
    logits = []
    for i in range(n_rows):
        prio = priority_choices[i]
        h_rate = history_breach_rates[i]
        age = ticket_ages[i]
        
        # Logit formula: intercept + prio_w + 4.5 * h_rate + 0.015 * age
        # A higher historical rate, critical priority, and longer age increase breach probability
        logit = -1.5 + priority_weights[prio] + 5.0 * h_rate + 0.015 * age
        logits.append(logit)
        
    logits = np.array(logits)
    
    # Sigmoid function to convert logits to probabilities
    probabilities = 1 / (1 + np.exp(-logits))
    
    # Determine the actual breach (0 or 1) based on calculated probabilities
    is_sla_breached = np.random.binomial(1, probabilities)
    
    # Create the Pandas DataFrame
    df = pd.DataFrame({
        'ticket_id': ticket_ids,
        'priority': priority_choices,
        'team': team_choices,
        'history_breach_rate': history_breach_rates,
        'ticket_age_hours': np.round(ticket_ages, 2),
        'is_sla_breached': is_sla_breached
    })
    
    # Save the dataset to the data/ directory
    os.makedirs('data', exist_ok=True)
    output_path = os.path.join('data', 'ticket_data.csv')
    df.to_csv(output_path, index=False)
    
    print(f"Successfully generated {n_rows} rows of IT service ticket data.")
    print(f"Data saved to: {output_path}")
    print("\nSample Data:")
    print(df.head())
    print("\nSLA Breach Distribution:")
    print(df['is_sla_breached'].value_counts(normalize=True))
    print("\nBreach Rate by Priority:")
    print(df.groupby('priority')['is_sla_breached'].mean())

if __name__ == '__main__':
    generate_mock_data(n_rows=5500)
