# LLM Sentiment Analysis Benchmark 🚀

A data-driven benchmark comparing the performance of **Llama 3.3 70B** and **Gemma 2 27B** on customer sentiment analysis tasks. This project quantifies the trade-offs between model accuracy, latency, and cost to inform production deployment decisions.

---

## 🌟 Project Overview (STAR Method)

### **Situation**
In a high-volume customer feedback environment, relying on manual review or basic keyword matching for sentiment analysis is inefficient and often inaccurate. We needed a scalable, automated solution to classify customer feedback as Positive, Negative, or Neutral.

### **Task**
The objective was to identify the most suitable Large Language Model (LLM) for this task. We needed to evaluate models based on three critical metrics:
1.  **Accuracy**: Can the model correctly identify sentiment?
2.  **Latency**: How fast does the model respond (crucial for real-time dashboards)?
3.  **Cost**: Is the solution economically viable at scale?

### **Action**
I developed a Python benchmarking suite (`benchmark_llms.py`) that:
*   Integrates with the **OpenRouter API** to access multiple models via a single interface.
*   Standardizes the prompt engineering ("few-shot" style logic) to ensure fair comparisons.
*   Iterates through a dataset of customer feedback (`customer_feedback.csv`).
*   Calculates real-time metrics for every API call, including token usage and latency.
*   Handling API rate limits and potential errors gracefully.

### **Result**
The benchmark revealed a clear winner for our use case. **Llama 3.3 70B** demonstrated superior understanding of nuance, achieving **92.0% accuracy**. In contrast, the smaller **Gemma 2 27B** struggled with a **44.0% accuracy**, often misclassifying neutral or mixed feedback. While Llama 3.3 is slightly more expensive, the massive gain in reliability makes it the required choice for production.

---

## 📊 Benchmark Results

| Model | Accuracy | Avg Latency (ms) | Total Cost ($) | Recommendation |
| :--- | :--- | :--- | :--- | :--- |
| **Llama-3.3-70B** | **92.0%** | **738.13** | **$0.000818** | ✅ **DEPLOY** |
| Gemma-2-27B | 44.0% | 800.84 | $0.000298 | ❌ AVOID |

> **Insight**: Contrary to expectations, the larger Llama model was actually *faster* (lower latency) on average than the Gemma model in this specific test run, likely due to better provider infrastructure or lower token generation overhead (it needed fewer corrections).

---

## 🔑 Getting an API Key

This project uses **OpenRouter** to access various LLMs.

1.  Go to [OpenRouter.ai](https://openrouter.ai/).
2.  Sign up or Log in with your Google account.
3.  Navigate to the **Keys** section in your dashboard.
4.  Click **"Create Key"**.
5.  Name your key (e.g., `Benchmark-Script`) and credit your account (OpenRouter is very cheap, $1-5 is plenty for thousands of tests).
6.  **Copy the key** immediately (it won't be shown again).

---

## 🛠️ Installation & Usage

### Prerequisites
*   Python 3.8+
*   `pip` (Python package installer)

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/llm-benchmark.git
cd llm-benchmark
```

### 2. Install Dependencies
```bash
pip install openai pandas scikit-learn
```

### 3. Run the Benchmark
You can run the script directly. It will ask for your API key if not set in your environment.

```bash
python benchmark_llms.py
```
*Enter your OpenRouter key when prompted in the terminal.*

### 4. View Results
*   **Console**: Summary table printed at the end.
*   **`benchmark_results.json`**: Full detailed metrics in JSON format.
*   **`benchmark_logs.csv`**: Row-by-row logs of every request, prediction, and latency.

---

## 📂 Project Structure

```
├── benchmark_llms.py       # Main script to run the benchmark
├── customer_feedback.csv   # Dataset containing feedback and true labels
├── benchmark_results.json  # Generated aggregate results
├── benchmark_logs.csv      # Generated detailed logs
└── README.md               # User documentation
```

---

## 🔮 Future Improvements
*   **Expand Dataset**: Test with 1000+ data points for higher statistical significance.
*   **Prompt Optimization**: specific chain-of-thought prompts to see if Gemma's accuracy can be improved.
*   **Concurrency**: Implement `asyncio` for faster parallel batch processing.