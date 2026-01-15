import os
import time
import json
import pandas as pd
from openai import OpenAI
from sklearn.metrics import confusion_matrix

# --- CONFIG ---
#  Using Environment Variables for CI/CD compatibility
api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key or api_key == "enter your api key here":
    api_key = input("Enter your OpenRouter API Key: ").strip()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key
)

# Comparing a high-parameter model vs a lightweight efficient model
MODELS = {
    "Llama-3.3-70B": "meta-llama/llama-3.3-70b-instruct",
    "Gemma-2-27B": "google/gemma-3-27b-it"
}

# Current OpenRouter pricing (Input, Output) per 1M tokens
RATES = {
    "meta-llama/llama-3.3-70b-instruct": (0.70, 0.90),
    "google/gemma-3-27b-it": (0.27, 0.27)
}

def get_sentiment(model_id, text):
    """
    Standardized classification prompt. 
    Using low temperature for production-grade consistency.
    """
    prompt = f"Identify sentiment (Positive, Negative, Neutral) for: '{text}'\nReturn ONLY the label."
    
    start = time.time()
    try:
        res = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": prompt}],
            temperature=0, 
            max_tokens=10
        )
        latency = (time.time() - start) * 1000
        
        # Aggressive cleaning of LLM noise
        content = res.choices[0].message.content.strip()
        if not content:
            return "Error", latency, 0, 0
            
        ans = content.strip('.').split()[0].capitalize()
        
        return ans, latency, res.usage.prompt_tokens, res.usage.completion_tokens
    except Exception as e:
        print(f"DEBUG: API Error on {model_id} -> {e}")
        return "Error", 0, 0, 0

def run_benchmark():
    # Load dataset
    try:
        df = pd.read_csv("customer_feedback.csv")
    except FileNotFoundError:
        print("Error: customer_feedback.csv not found.")
        return

    results_map = {}
    detailed_logs = []

    for name, mid in MODELS.items():
        print(f"-> Processing benchmark for: {name}...")
        preds, lats = [], []
        t_in, t_out, t_cost = 0, 0, 0.0
        
        for idx, row in df.iterrows():
            pred, dt, n_in, n_out = get_sentiment(mid, row['feedback_text'])
            
            # Cost Calculation Logic
            in_p, out_p = RATES.get(mid, (0,0))
            cost = (n_in * in_p + n_out * out_p) / 1_000_000
            
            preds.append(pred)
            lats.append(dt)
            t_in += n_in
            t_out += n_out
            t_cost += cost
            
            # Storing for deep-dive CSV
            detailed_logs.append({
                "Model": name,
                "Text": row['feedback_text'][:50] + "...",
                "True": row['true_sentiment'],
                "Pred": pred,
                "Latency_ms": dt,
                "Success": 1 if pred == row['true_sentiment'] else 0
            })
            
            # Small throttle to avoid hitting rate limits on free-tier/low-tier keys
            time.sleep(0.2) 

        # Metric Aggregation
        correct = sum(1 for p, t in zip(preds, df['true_sentiment']) if p == t)
        accuracy = (correct / len(df)) * 100
        avg_lat = sum(lats) / len(df)
        
        # Confusion Matrix Generation
        labels = ["Positive", "Negative", "Neutral"]
        cm = confusion_matrix(df['true_sentiment'], preds, labels=labels)
        
        results_map[name] = {
            "Accuracy": f"{accuracy:.1f}%",
            "Avg Latency (ms)": round(avg_lat, 2),
            "Total Tokens": t_in + t_out,
            "Total Cost ($)": round(t_cost, 6),
            "Confusion Matrix": {labels[i]: {labels[j]: int(cm[i][j]) for j in range(3)} for i in range(3)}
        }

    # --- OUTPUT GENERATION ---
    
    # 1. Detailed CSV for Ops troubleshooting
    pd.DataFrame(detailed_logs).to_csv("benchmark_logs.csv", index=False)
    
    # 2. JSON for System Integration / Web Dashboards
    with open("benchmark_results.json", "w") as f:
        json.dump(results_map, f, indent=4)
    
    # 3. Operational Table for the Product Manager
    summary_df = pd.DataFrame(results_map).T
    print("\n" + "="*50)
    print("OPERATIONAL PERFORMANCE SUMMARY")
    print("="*50)
    print(summary_df[["Accuracy", "Avg Latency (ms)", "Total Cost ($)"]])
    print("="*50)
    print("Files 'benchmark_logs.csv' and 'benchmark_results.json' updated.")

if __name__ == "__main__":
    run_benchmark()