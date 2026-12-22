# Real-Time Fraud Detection Pipeline

## Project Summary

Meridian Financial deployed a real-time fraud detection system in Q3 2024 to combat a rising volume of fraudulent card-not-present transactions. The system processes approximately 4,000 transactions per second at peak load, with a 99th percentile latency of 45 milliseconds. It reduced fraudulent chargebacks by 62% in the first six months of operation.

## Architecture

The pipeline ingests transaction events from the core banking platform through Apache Kafka. A stream processing layer built with Apache Flink performs feature engineering in real-time, computing rolling aggregates such as transaction velocity per card, geographic distance between consecutive transactions, and merchant category deviation scores.

The scoring engine runs an ensemble of three models. The primary model is an XGBoost gradient-boosted tree trained on 18 months of labeled transaction data. A secondary model uses a PyTorch neural network that captures sequential transaction patterns through an LSTM layer. The third model is a rule-based system encoding domain expertise from the fraud investigation team. The ensemble uses a weighted voting mechanism, with model weights adjusted monthly based on precision-recall performance.

All three models are served through a custom inference server built on FastAPI, with model artifacts stored in MLflow and versioned in Amazon S3. The inference server maintains a feature store backed by Redis, which provides sub-millisecond access to precomputed customer profiles and transaction history aggregates.

## Training Infrastructure

Model training runs on a Kubernetes cluster with GPU nodes provisioned on Amazon Web Services. The training pipeline is orchestrated by Apache Airflow, which manages the full lifecycle: data extraction from the Snowflake data warehouse, feature computation, model training, evaluation against a holdout test set, and promotion to staging.

The team uses Weights and Biases for experiment tracking, logging hyperparameters, training curves, and evaluation metrics for every training run. Model evaluation includes standard metrics like AUROC and precision at fixed recall thresholds, plus custom business metrics such as estimated dollar loss prevented and false positive rate impact on customer experience.

## Monitoring and Retraining

The system monitors for data drift and model degradation using Evidently AI. Feature distributions are compared weekly against a reference window, and alerts fire if the Population Stability Index exceeds a threshold of 0.2 for any critical feature. When drift is detected, the Airflow pipeline triggers an automated retraining cycle.

A human-in-the-loop review process handles edge cases. Transactions scored between 0.4 and 0.7 confidence are routed to a manual review queue staffed by the fraud operations team. Their decisions feed back into the training data, creating a continuous improvement loop. The team also conducts monthly model reviews with stakeholders from risk management, customer experience, and compliance.

## Results

Since deployment, the system has maintained a precision of 0.89 and recall of 0.76 on confirmed fraud cases. The false positive rate of 0.3% generates approximately 1,200 unnecessary customer alerts per day, which the team is working to reduce through improved feature engineering around recurring subscription patterns.