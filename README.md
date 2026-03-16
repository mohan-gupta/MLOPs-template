# 🚀 What This Template Covers

- Data versioning
- Feature store
- experiment tracking
- model serving
- containerization
- CI/CD
- Kubernetes deployment

A complete minimal production-style MLOps template for Iris classification including:
- Data versioning → DVC
- Feature store → Feast
- Experiment tracking → MLflow
- API serving → FastAPI
- Containerization → Docker
- CI/CD → GitHub Actions
- Deployment → Kubernetes

This is simplified but production-ready structure.

# 1️⃣ Project Structure

```code
mlops-iris-production/

data/
   iris.csv

feature_repo/
   feature_store.yaml
   feature_view.py

model/
   train.py

app/
   main.py

.github/workflows/
   ci.yaml

k8s/
   deployment.yaml
   service.yaml

requirements.txt
Dockerfile
dvc.yaml
```

# 2️⃣ Requirements

```requirements.txt```

```code
pandas
numpy
scikit-learn
mlflow
fastapi
uvicorn
feast
dvc
joblib
```

# 3️⃣ Dataset

```data/iris.csv```

Example:

```code
sepal_length,sepal_width,petal_length,petal_width,target
5.1,3.5,1.4,0.2,0
4.9,3.0,1.4,0.2,0
```

Track dataset:

```bash
git init
dvc init
dvc add data/iris.csv
git add .
git commit -m "track dataset"
```

# 4️⃣ Feast Feature Store

Initialize:

```bash
feast init feature_repo
```

```feature_repo/feature_view.py```

```python
from feast import Entity, FeatureView, Field
from feast.types import Float32
from feast.data_source import FileSource

iris = Entity(name="iris_id")

iris_source = FileSource(
    path="../data/iris.csv"
)

iris_features = FeatureView(
    name="iris_features",
    entities=["iris_id"],
    schema=[
        Field(name="sepal_length", dtype=Float32),
        Field(name="sepal_width", dtype=Float32),
        Field(name="petal_length", dtype=Float32),
        Field(name="petal_width", dtype=Float32),
    ],
    source=iris_source,
)
```

Apply:

```bash
feast apply
```

# 5️⃣ Training Pipeline

```model/train.py```

```python
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

df = pd.read_csv("data/iris.csv")

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2
)

with mlflow.start_run():

    model = RandomForestClassifier(n_estimators=100)

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)

    mlflow.log_metric("accuracy", acc)

    mlflow.sklearn.log_model(model, "model")

    joblib.dump(model, "model.pkl")

    print("accuracy:", acc)
```

Run:

```bash
python model/train.py
mlflow ui
```

# 6️⃣ FastAPI Inference Service

```app/main.py```

```python
from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()

model = joblib.load("model.pkl")

@app.get("/")
def home():
    return {"status": "iris classifier running"}

@app.post("/predict")
def predict(features: list):

    features = np.array(features).reshape(1, -1)

    prediction = model.predict(features)

    return {"prediction": int(prediction[0])}
```

Run locally:

```bash
uvicorn app.main:app --reload
```

# 7️⃣ Docker Container

```Dockerfile```

```dockerfile
FROM python:3.10

WORKDIR /app

COPY . .

RUN pip install -r requirements.txt

CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","8000"]
```

Build:

```bash
docker build -t iris-mlops .
```

Run:

```bash
docker run -p 8000:8000 iris-mlops
```

# 8️⃣ Kubernetes Deployment

```k8s/deployment.yaml```

```yaml
apiVersion: apps/v1
kind: Deployment

metadata:
  name: iris-model

spec:
  replicas: 3

  selector:
    matchLabels:
      app: iris

  template:
    metadata:
      labels:
        app: iris

    spec:
      containers:
        - name: iris-container
          image: iris-mlops:latest
          ports:
            - containerPort: 8000
```

```k8s/service.yaml```

```yaml
apiVersion: v1
kind: Service

metadata:
  name: iris-service

spec:
  type: LoadBalancer

  selector:
    app: iris

  ports:
    - port: 80
      targetPort: 8000
````

Deploy:

```bash
kubectl apply -f k8s/
```

# 9️⃣ CI/CD Pipeline

```.github/workflows/ci.yaml```

```yaml
name: ML Pipeline

on: [push]

jobs:
  build:

    runs-on: ubuntu-latest

    steps:

      - uses: actions/checkout@v3

      - name: Install dependencies
        run: pip install -r requirements.txt

      - name: Pull dataset
        run: dvc pull

      - name: Train model
        run: python model/train.py

      - name: Build docker image
        run: docker build -t iris-mlops .
```

# 🔟 End-to-End Production Workflow

```bash
Developer pushes code
        ↓
GitHub Actions CI/CD
        ↓
DVC pulls dataset
        ↓
Feast provides features
        ↓
Training pipeline
        ↓
MLflow logs experiment
        ↓
Docker image build
        ↓
Kubernetes deployment
        ↓
FastAPI inference API
```

# Automated Retraining Pipeline (Airflow)

Purpose:
- schedule model training
- automate retraining
- orchestrate ML workflow

Typical ML pipeline DAG:

```bash
Data validation
      ↓
Feature generation
      ↓
Model training
      ↓
Evaluation
      ↓
Register model
      ↓
Deploy
```

### Airflow Project Structure

```bash
airflow/
   dags/
      ml_pipeline.py
```

### Airflow DAG

```airflow/dags/ml_pipeline.py```

```python
from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime
import subprocess

def pull_data():
    subprocess.run(["dvc", "pull"])

def train_model():
    subprocess.run(["python", "model/train.py"])

def build_docker():
    subprocess.run(["docker", "build", "-t", "iris-mlops", "."])

def deploy_k8s():
    subprocess.run(["kubectl", "apply", "-f", "k8s/"])

with DAG(
    "iris_ml_pipeline",
    start_date=datetime(2024,1,1),
    schedule_interval="@daily",
    catchup=False
) as dag:

    step1 = PythonOperator(
        task_id="pull_data",
        python_callable=pull_data
    )

    step2 = PythonOperator(
        task_id="train_model",
        python_callable=train_model
    )

    step3 = PythonOperator(
        task_id="build_docker",
        python_callable=build_docker
    )

    step4 = PythonOperator(
        task_id="deploy_kubernetes",
        python_callable=deploy_k8s
    )

    step1 >> step2 >> step3 >> step4
```

This pipeline automatically:

```bash
This pipeline automatically:
```

Schedule:
```bash
DVC pull → Training → Docker build → Kubernetes deploy
```


# Monitoring & Drift Detection

Monitoring checks:
```bash
API latency
prediction distribution
data drift
model accuracy
```

### Add Prometheus Metrics to FastAPI

```app/main.py```

```python
from fastapi import FastAPI
from prometheus_client import Counter, Histogram, generate_latest
import joblib
import numpy as np

app = FastAPI()

model = joblib.load("model.pkl")

REQUEST_COUNT = Counter(
    "prediction_requests",
    "Total prediction requests"
)

PREDICTION_TIME = Histogram(
    "prediction_latency_seconds",
    "Prediction latency"
)

@app.post("/predict")
def predict(features: list):

    REQUEST_COUNT.inc()

    with PREDICTION_TIME.time():

        features = np.array(features).reshape(1, -1)

        prediction = model.predict(features)

    return {"prediction": int(prediction[0])}
```

Add metrics endpoint:

```python
@app.get("/metrics")
def metrics():
    return generate_latest()
```

## Prometheus Configuration

```prometheus.yml```

```yaml
global:
  scrape_interval: 15s

scrape_configs:

  - job_name: "iris-api"

    static_configs:
      - targets: ["iris-service:8000"]
```

Run Prometheus container:

```bash
docker run -p 9090:9090 prom/prometheus
```

## Grafana Dashboard

Run:

```bash
docker run -p 3000:3000 grafana/grafana
```

Add Prometheus as data source.

Visualize:

```bash
prediction_requests
prediction_latency_seconds
```

Dashboard example metrics:

```bash
Requests per second
Prediction latency
Error rate
```

# Data Drift Detection (Simple)

Example monitoring script:

```python
import pandas as pd
from scipy.stats import ks_2samp

train = pd.read_csv("data/iris.csv")
production = pd.read_csv("data/new_data.csv")

for col in train.columns[:-1]:

    stat, p_value = ks_2samp(train[col], production[col])

    if p_value < 0.05:
        print("Drift detected in:", col)
```

If drift detected:

```bash
trigger retraining pipeline
```

Airflow can automatically retrain.


# Model Registry + Approval Workflow

The goal is to control which model goes to production instead of deploying every trained model automatically.

Typical lifecycle using MLflow:

```bash
Experiment → Model Registry → Staging → Validation → Production
```

Model stages:
```bash
None
Staging
Production
Archived
```

## Architecture

```bash
Training Pipeline
        ↓
MLflow logs model
        ↓
Model Registry
        ↓
Manual / Automated Approval
        ↓
Deployment
```

## Register Model in Training Pipeline

Update ```model/train.py```

```python
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
import pandas as pd

df = pd.read_csv("data/iris.csv")

X = df.drop("target", axis=1)
y = df["target"]

with mlflow.start_run():

    model = RandomForestClassifier()
    model.fit(X, y)

    mlflow.sklearn.log_model(
        model,
        artifact_path="model",
        registered_model_name="iris_classifier"
    )
```
This registers the model into MLflow Model Registry.

## Model Approval Workflow

Example workflow:

```bash
Model trained
      ↓
Registered in MLflow
      ↓
Stage = Staging
      ↓
Validation tests
      ↓
Approved
      ↓
Stage = Production
```
You can change stage via UI or code.

## Automatic Promotion Script

```promote_model.py```

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

model_name = "iris_classifier"

latest = client.get_latest_versions(
    model_name,
    stages=["Staging"]
)

version = latest[0].version

client.transition_model_version_stage(
    name=model_name,
    version=version,
    stage="Production"
)
```

## Deploy Only Production Model

Update FastAPI loader.

```app/main.py```

```python
import mlflow.pyfunc

model = mlflow.pyfunc.load_model(
    model_uri="models:/iris_classifier/Production"
)
```

Now:
```bash
Only approved models serve predictions
```

This is standard practice in production ML systems.


## Example CI/CD Approval Pipeline

#### With GitHub Actions:

```bash
Training job
      ↓
Evaluation
      ↓
Accuracy threshold check
      ↓
If passed → move to Staging
      ↓
Manual approval
      ↓
Production deployment
```

Example check:

```python
if accuracy > 0.9:
    promote_model()
```

# Full Production MLOps Architecture

```bash
                     Developers
                         │
                         ▼
                    Git Repository
                         │
                         ▼
               CI/CD Pipeline (GitHub Actions)
                         │
                         ▼
                   Data Versioning
                     (DVC)
                         │
                         ▼
                Feature Engineering
                         │
                         ▼
                   Feature Store
                     (Feast)
                         │
                         ▼
                  Training Pipeline
                    (Airflow)
                         │
                         ▼
               Experiment Tracking
                     (MLflow)
                         │
                         ▼
                   Model Registry
                         │
            ┌────────────┴─────────────┐
            ▼                          ▼
      Staging Model              Production Model
            │                          │
            ▼                          ▼
     Validation Tests            Docker Image
                                        │
                                        ▼
                                  Kubernetes
                                        │
                                        ▼
                               Model Serving API
                                   (FastAPI)
                                        │
                                        ▼
                                Monitoring Stack
                         Prometheus + Grafana
                                        │
                                        ▼
                                  Drift Detection
                                        │
                                        ▼
                               Retraining Trigger
                                        │
                                        ▼
                                 Airflow Pipeline
```
