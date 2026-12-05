import pandas as pd

df = pd.read_csv("reports/ragas_metrics_5_1000.csv")

print(df[["answer_relevancy", "faithfulness", "llm_context_precision_without_reference"]])
print(df[["user_input", "response"]])