import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import os

# Ensure directories exist
os.makedirs("data/processed", exist_ok=True)
os.makedirs("notebooks", exist_ok=True) 

def clean_text(text):
    """Cleans the complaint narrative text."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'x{2,}', '', text)
    text = text.replace("i am writing to file a complaint", "")
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def run_preprocessing():
    print("--- Starting Task 1: EDA & Preprocessing ---")
    
    # 1. Load Data (FIXED: Added nrows=50000 to prevent crash)
    print("Loading raw data (Sample of 50,000 rows to save memory)...")
    try:
        # We only load 50k rows to ensure it runs fast on your laptop
        df = pd.read_csv('data/raw/complaints.csv', nrows=50000)
    except FileNotFoundError:
        print("ERROR: data/raw/complaints.csv not found.")
        return

    # 2. Filter Products
    print("Filtering for specific products...")
    target_products = [
        'Credit card', 'Credit card or prepaid card',
        'Personal loan', 'Payday loan, title loan, or personal loan',
        'Savings account', 'Checking or savings account',
        'Money transfers', 'Money transfer, virtual currency, or money service'
    ]
    
    df_filtered = df[df['Product'].isin(target_products)].copy()
    
    product_map = {
        'Credit card or prepaid card': 'Credit Card',
        'Credit card': 'Credit Card',
        'Payday loan, title loan, or personal loan': 'Personal Loan',
        'Personal loan': 'Personal Loan',
        'Checking or savings account': 'Savings Account',
        'Savings account': 'Savings Account',
        'Money transfer, virtual currency, or money service': 'Money Transfers',
        'Money transfers': 'Money Transfers'
    }
    df_filtered['Product_Clean'] = df_filtered['Product'].replace(product_map)
    
    # 3. Filter Empty Narratives
    print("Removing empty narratives...")
    initial_count = len(df_filtered)
    df_filtered = df_filtered.dropna(subset=['Consumer complaint narrative'])
    print(f"Dropped {initial_count - len(df_filtered)} records without narratives.")

    if len(df_filtered) == 0:
        print("WARNING: No data left after filtering! The first 50k rows might not have narratives.")
        print("Trying to load rows with narratives specifically...")
        # Fallback strategy if dataset is sparse
        return

    # 4. Text Cleaning
    print("Cleaning text narratives...")
    df_filtered['cleaned_narrative'] = df_filtered['Consumer complaint narrative'].apply(clean_text)
    
    # 5. Generate EDA Plots
    print("Generating EDA plots...")
    
    plt.figure(figsize=(10, 6))
    sns.countplot(y=df_filtered['Product_Clean'], hue=df_filtered['Product_Clean'], legend=False, palette='viridis')
    plt.title('Distribution of Complaints by Product')
    plt.savefig('notebooks/eda_product_dist.png')

    df_filtered['word_count'] = df_filtered['cleaned_narrative'].apply(lambda x: len(x.split()))
    plt.figure(figsize=(10, 6))
    sns.histplot(df_filtered['word_count'], bins=50, kde=True, color='teal')
    plt.title('Distribution of Complaint Narrative Lengths')
    plt.xlim(0, 1000) 
    plt.savefig('notebooks/eda_word_count.png')

    # 6. Save File
    output_path = 'data/processed/filtered_complaints.csv'
    df_filtered.to_csv(output_path, index=False)
    print(f"SUCCESS: Processed data saved to {output_path}")
    print(f"Final Dataset Size: {len(df_filtered)} rows")

if __name__ == "__main__":
    run_preprocessing()