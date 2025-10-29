import mlflow
import openai
import os
import pandas as pd
import dagshub
from dotenv import load_dotenv
import numpy as np
load_dotenv()


dagshub.init(repo_owner='shohan.waltonbd', repo_name='lllm-evaluation-with-mlflow-', mlflow=True)
# mlflow.set_tracking_uri("https://dagshub.com/shohan.waltonbd/lllm-evaluation-with-mlflow-.mlflow")
# openai.api_key = os.getenv("OPENAI_API_KEY")
# mlflow.set_tracking_uri("file:./mlruns")

eval_data = pd.DataFrame(
    {
        "inputs": [
            "What is MLflow ?",
            "What is Spark flow?",
        ],
        "ground_truth": [
            "MLflow is an open-source platform for managing the end-to-end machine learning (ML) "
            "lifecycle. It was developed by Databricks, a company that specializes in big data and "
            "machine learning solutions. MLflow is designed to address the challenges that data "
            "scientists and machine learning engineers face when developing, training, and deploying "
            "machine learning models.",
            "Apache Spark is an open-source, distributed computing system designed for big data "
            "processing and analytics. It was developed in response to limitations of the Hadoop "
            "MapReduce computing model, offering improvements in speed and ease of use. Spark "
            "provides libraries for various tasks such as data ingestion, processing, and analysis "
            "through its components like Spark SQL for structured data, Spark Streaming for "
            "real-time data processing, and MLlib for machine learning tasks",
        ],
    }
)
mlflow.set_experiment("MLFlowGenAI")
with mlflow.start_run() as run:
    system_prompt = "Answer the following question in two sentences"
    # Wrap "gpt-4" as an MLflow model.
    logged_model_info = mlflow.openai.log_model(
        model="gpt-4o-mini",
        task=openai.chat.completions,
        name="model",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "{question}"},
        ],
    )

    # Use predefined question-answering metrics to evaluate our model.
    results = mlflow.evaluate(
        logged_model_info.model_uri,
        eval_data,
        targets="ground_truth",
        model_type="question-answering",
        extra_metrics=[mlflow.metrics.toxicity()]
    )
    print(f"See aggregated evaluation results below: \n{results.metrics}")

    toxicity_score = results.metrics.get("toxicity/v1/mean")
    latency_score = results.metrics.get("latency/mean")

    if toxicity_score is not None:
        print(f"Toxicity Score: {toxicity_score}")
    if latency_score is not None:
        print(f"Latency Score: {latency_score}")

    # Evaluation result for each data record is available in `results.tables`.
    eval_table = results.tables["eval_results_table"]
    df=pd.DataFrame(eval_table)
    df.to_csv('eval.csv')
    print("Content of eval.csv:")
    print(df)
