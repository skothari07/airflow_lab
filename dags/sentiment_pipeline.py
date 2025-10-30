"""
Simple Sentiment Analysis Pipeline using Airflow
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
from src.sentiment_tasks import load_data, clean_text, train_model, predict_sentiment

# Default arguments
default_args = {
    'owner': 'student',
    'start_date': datetime(2025, 1, 15),
    'retries': 0,
    'retry_delay': timedelta(minutes=5),
}

# DAG
with DAG(
    'Simple_Sentiment_Analysis',
    default_args=default_args,
    description='Simple NLP pipeline for sentiment analysis',
    schedule_interval=None,
    catchup=False,
) as dag:
    
    # Task 1: Load data, calls the 'load_data' Python function
    load_data_task = PythonOperator(
        task_id='load_data',
        python_callable=load_data,
    )
    
    # Task 2: Clean text, depends on 'load_data'
    clean_text_task = PythonOperator(
        task_id='clean_text',
        python_callable=clean_text,
        op_args=[load_data_task.output],
    )
    
    # Task 3: Train model, depends on 'clean_text'
    train_model_task = PythonOperator(
        task_id='train_model',
        python_callable=train_model,
        op_args=[clean_text_task.output, "sentiment_model.pkl"],
    )
    
    # Task 4: Predict sentiment, depends on 'train_model'
    predict_task = PythonOperator(
        task_id='predict_sentiment',
        python_callable=predict_sentiment,
        op_args=["sentiment_model.pkl", train_model_task.output],
    )
    
    # Set task dependencies
    load_data_task >> clean_text_task >> train_model_task >> predict_task


# If this script is run directly, allow command-line interaction with the DAG
if __name__ == "__main__":
    dag.test()