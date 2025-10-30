# Simple Sentiment Analysis

A minimal NLP pipeline using Apache Airflow to classify product reviews as positive or negative.

**Example:**

- Input: "This product is amazing!"
- Output: **POSITIVE**

## 📁 Project Structure

```
airflow_lab/
├── dags/
│   └── sentiment_pipeline.py     # Airflow DAG (4 tasks)
├── src/
│   └── sentiment_tasks.py        # NLP functions
├── data/
│   └── reviews.csv               # Training data
├── model/                        # Saved models (created at runtime)
├── logs/                         # Airflow logs
├── plugins/                      # Airflow plugins
├── docker-compose.yaml           # Docker setup
├── .env                          # Configuration
└── README.md                     # This file
```

## 🚀 Setup

### 1. Initialize Airflow

```bash
docker compose up airflow-init
```

### 2. Start Airflow

```bash
docker compose up -d
```

Check using:

```bash
docker compose ps
```

All services should show "healthy" or "running"

### 3. Access Airflow UI

Open browser: **http://localhost:8080**

**Login:**

- Username: `airflow`
- Password: `airflow`

### 4. Run the Pipeline

1. Find DAG: **`Simple_Sentiment_Analysis`**
2. Click the **Play** button ▶️
3. Watch tasks turn green!
4. Click on `predict_sentiment` task → **Log** to see results

### Task Details

**Task 1: load_data**

- Reads `reviews.csv`
- Labels: positive, negative

**Task 2: clean_text**

- Convert to lowercase
- Remove punctuation
- Example: "Amazing!" → "amazing"

**Task 3: train_model**

- Split data (80% train, 20% test)
- CountVectorizer (100 features)
- Train Naive Bayes classifier
- Save model to disk
- Returns accuracy metrics

**Task 4: predict_sentiment**

- Load saved model
- Classify 4 new reviews
- Print predictions
- Return results
