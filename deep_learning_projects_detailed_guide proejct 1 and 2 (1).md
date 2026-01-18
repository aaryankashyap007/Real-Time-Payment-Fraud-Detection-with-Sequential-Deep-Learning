# Complete Deep Learning Projects Guide
## 4 Production-Ready Projects for Big Tech Interviews

**Target Roles:** Data Scientist, AI/ML Engineer, Machine Learning Engineer  
**Target Companies:** Stripe, PayPal, Goldman Sachs, Capital One, Bloomberg, Insurance Tech  
**Timeline:** 10-12 weeks total

---

# PROJECT 1: Real-Time Payment Fraud Detection with Sequential Deep Learning

## 📋 Project Overview

**Business Problem:** Detect fraudulent payment transactions in real-time (<100ms) using sequential behavioral patterns.

**Why Deep Learning?** Traditional ML treats each transaction independently. Fraud has temporal patterns (velocity attacks, behavior shifts) that require sequence modeling.

**Estimated Timeline:** 2-3 weeks

---

## 1. INPUT SPECIFICATION

### 1.1 Input Data Format

**Single Transaction Input (Inference):**
```python
{
    "transaction_id": "txn_2024_abc123",
    "user_id": "user_789",
    "timestamp": "2024-12-17T14:23:45Z",
    "amount": 45.67,
    "merchant_id": "merch_456",
    "merchant_category": "restaurant",
    "merchant_name": "Joe's Pizza",
    "card_last_4": "4532",
    "location": {
        "lat": 40.7128,
        "lon": -74.0060,
        "city": "New York",
        "country": "US"
    },
    "device_id": "dev_mobile_xyz",
    "ip_address": "192.168.1.1",
    "is_online": true,
    "currency": "USD"
}
```

**Sequence Input (For model training/inference):**
```python
# Model needs last N transactions for context
{
    "user_id": "user_789",
    "current_transaction": {...},  # The transaction above
    "transaction_history": [
        # Last 20 transactions in chronological order
        {...}, {...}, {...}
    ],
    "user_metadata": {
        "account_age_days": 450,
        "total_transactions": 1247,
        "avg_monthly_spend": 2345.67,
        "countries_used": ["US", "CA"],
        "primary_merchant_categories": ["grocery", "restaurant", "gas"]
    }
}
```

### 1.2 Expected Output

```python
{
    "transaction_id": "txn_2024_abc123",
    "fraud_probability": 0.87,  # 0-1 score
    "risk_level": "HIGH",  # LOW, MEDIUM, HIGH
    "decision": "BLOCK",  # APPROVE, REVIEW, BLOCK
    "confidence": 0.92,  # Model confidence
    "explanation": {
        "top_reasons": [
            "Unusual transaction amount (3.2x user average)",
            "New merchant category not seen in last 90 days",
            "High velocity: 5 transactions in 10 minutes"
        ],
        "attention_weights": [0.45, 0.32, 0.23],  # Which past transactions mattered
        "feature_importance": {
            "amount_deviation": 0.35,
            "merchant_novelty": 0.28,
            "velocity": 0.22,
            "location_shift": 0.15
        }
    },
    "latency_ms": 23,
    "model_version": "v2.1.3",
    "timestamp": "2024-12-17T14:23:45.123Z"
}
```

---

## 2. DATASET SPECIFICATION

### 2.1 Dataset Structure

**Size Requirements:**
- Training: 500,000 users, ~50M transactions
- Validation: 50,000 users, ~5M transactions  
- Test: 50,000 users, ~5M transactions
- Fraud Rate: ~2-3% (realistic imbalance)

**Time Period:** 18 months of data
- Train: Months 1-12
- Validation: Months 13-15
- Test: Months 16-18 (must be temporal split, not random!)

### 2.2 Synthetic Data Generation Strategy

**Step 1: Generate Legitimate User Behavior**

```python
# User archetypes (different spending patterns)
ARCHETYPES = [
    "commuter": {
        "morning_coffee": (0.9, 5-10, "7-9am", "cafe"),
        "lunch": (0.7, 12-20, "12-2pm", "restaurant"),
        "evening_grocery": (0.3, 40-80, "6-8pm", "grocery"),
        "weekend_entertainment": (0.5, 30-100, "Sat-Sun", "entertainment")
    },
    "online_shopper": {
        "frequent_amazon": (0.8, 20-150, "anytime", "online_retail"),
        "monthly_subscriptions": (1.0, 9.99-29.99, "1st of month", "subscription"),
        "occasional_clothing": (0.3, 50-200, "weekends", "clothing")
    },
    "business_traveler": {
        "flights": (0.4, 200-800, "weekdays", "travel"),
        "hotels": (0.4, 150-400, "weekly", "lodging"),
        "restaurants": (0.9, 30-100, "daily", "restaurant"),
        "car_rental": (0.3, 100-300, "monthly", "transportation")
    },
    "student": {
        "textbooks": (0.2, 50-200, "semester_start", "books"),
        "fast_food": (0.8, 5-15, "daily", "fast_food"),
        "ride_share": (0.6, 8-25, "evenings", "transportation")
    },
    "family": {
        "grocery": (0.9, 80-200, "weekly", "grocery"),
        "gas": (0.8, 40-70, "weekly", "gas_station"),
        "utilities": (1.0, 100-300, "monthly", "utilities"),
        "kids_activities": (0.5, 50-150, "weekends", "recreation")
    }
]

# Each user gets 1-2 archetypes mixed with noise
```

**Step 2: Generate Fraud Patterns**

```python
FRAUD_TYPES = {
    "card_testing": {
        "description": "Small transactions to test if card works",
        "pattern": "5-20 transactions of $1-5 in <30 minutes",
        "merchants": "various online merchants",
        "success_if_not_caught": "escalates to large purchases",
        "frequency": "very common (30% of fraud)"
    },
    
    "account_takeover": {
        "description": "Legitimate account compromised",
        "pattern": "sudden behavior change - new location, new merchants, higher amounts",
        "indicators": [
            "Geographic impossibility (NYC then LA in 2 hours)",
            "New device/IP suddenly",
            "Merchant categories never used before",
            "Multiple high-value transactions rapidly"
        ],
        "frequency": "common (25% of fraud)"
    },
    
    "bust_out_fraud": {
        "description": "Slowly build trust, then max out",
        "pattern": "normal behavior for weeks, then sudden spike",
        "timeline": "2-3 months of legitimate-looking activity",
        "indicators": [
            "Gradual increase in transaction amounts",
            "Sudden maxing out of credit limit",
            "Multiple large cash advances"
        ],
        "frequency": "sophisticated (15% of fraud)"
    },
    
    "synthetic_identity": {
        "description": "Fake identity, no prior history",
        "pattern": "new account with suspicious activity",
        "indicators": [
            "Very short account age",
            "No established patterns",
            "Rapid high-value transactions",
            "Often online/card-not-present"
        ],
        "frequency": "growing threat (20% of fraud)"
    },
    
    "friendly_fraud": {
        "description": "Legitimate transaction, false chargeback claim",
        "pattern": "normal purchase, later disputed",
        "indicators": "hard to detect (legitimate transaction pattern)",
        "frequency": "common but hard to prevent (10% of fraud)"
    }
}
```

**Step 3: Add Realistic Noise & Edge Cases**

```python
# Legitimate but unusual behaviors that should NOT be flagged
EDGE_CASES = [
    "vacation spending": "Different location, higher amounts, new merchants",
    "moving": "New geographic area, utility setup transactions",
    "wedding/major purchase": "Unusually high spending for short period",
    "emergency": "Unexpected transaction patterns (hospital, repairs)",
    "gift shopping": "Multiple transactions, unusual merchants for user",
    "business expense reimbursement": "Large purchases outside normal pattern"
]
```

### 2.3 Data Files Structure

```
data/
├── raw/
│   ├── transactions.parquet          # All transactions
│   ├── users.parquet                 # User metadata
│   ├── merchants.parquet             # Merchant information
│   └── fraud_labels.parquet          # Ground truth labels
│
├── processed/
│   ├── sequences_train.parquet       # User sequences for training
│   ├── sequences_val.parquet
│   ├── sequences_test.parquet
│   ├── user_embeddings.npy           # Pre-computed user features
│   └── merchant_embeddings.npy       # Pre-computed merchant features
│
└── features/
    ├── velocity_features.parquet      # Time-based aggregations
    ├── behavioral_features.parquet    # User behavior patterns
    └── risk_scores.parquet            # Historical risk metrics
```

### 2.4 Key Features to Engineer

**Transaction-Level Features:**
```python
TRANSACTION_FEATURES = {
    # Raw features
    "amount": "float",
    "merchant_category": "categorical (50 categories)",
    "is_online": "boolean",
    "hour_of_day": "int (0-23)",
    "day_of_week": "int (0-6)",
    
    # Derived features
    "amount_z_score": "deviation from user's average",
    "merchant_is_new": "boolean (merchant not seen in last 90 days)",
    "category_is_new": "boolean (category not seen in last 90 days)",
    "time_since_last_txn": "seconds",
    "distance_from_last_location": "kilometers",
    
    # Velocity features (rolling windows: 10min, 1hr, 24hr)
    "txn_count_10m": "number of transactions in last 10 minutes",
    "txn_count_1h": "number of transactions in last 1 hour",
    "txn_count_24h": "number of transactions in last 24 hours",
    "amount_sum_10m": "total amount spent in last 10 minutes",
    "amount_sum_1h": "total amount spent in last 1 hour",
    "amount_sum_24h": "total amount spent in last 24 hours",
    
    # Behavioral deviation
    "amount_vs_avg": "current amount / user's average",
    "amount_vs_max": "current amount / user's historical max",
    "hour_deviation": "how unusual is this hour for user",
    "merchant_risk_score": "historical fraud rate for this merchant"
}
```

**Sequence-Level Features:**
```python
SEQUENCE_FEATURES = {
    # Aggregated from last N transactions
    "avg_amount": "average of last N transactions",
    "std_amount": "standard deviation",
    "trend_amount": "is spending increasing/decreasing",
    "merchant_diversity": "unique merchants in sequence",
    "category_distribution": "distribution of categories",
    "time_pattern": "regular vs irregular timing",
    "location_stability": "how much location varies"
}
```

---

## 3. DEEP LEARNING ARCHITECTURE

### 3.1 Model Architecture Choice

**Primary Model: Bidirectional LSTM with Attention**

**Why this architecture?**
- ✅ Sequential patterns: LSTM captures temporal dependencies
- ✅ Bidirectional: Look ahead and behind in sequence
- ✅ Attention: Identify which past transactions matter most
- ✅ Proven: Works well for fraud (many papers support this)

**Architecture Diagram:**

```
Input Sequence (Last 20 transactions)
         ↓
┌─────────────────────────────┐
│  Embedding Layers           │
│  - Merchant: 128-dim        │
│  - Category: 32-dim         │
│  - Device: 32-dim           │
└─────────────────────────────┘
         ↓
┌─────────────────────────────┐
│  Concatenate with           │
│  Numerical Features         │
│  (amount, time, location)   │
└─────────────────────────────┘
         ↓
┌─────────────────────────────┐
│  Bidirectional LSTM         │
│  - Hidden size: 256         │
│  - Layers: 2                │
│  - Dropout: 0.3             │
└─────────────────────────────┘
         ↓
┌─────────────────────────────┐
│  Attention Layer            │
│  - Learns importance of     │
│    each transaction         │
│  - Output: weighted sum     │
└─────────────────────────────┘
         ↓
┌─────────────────────────────┐
│  Dense Layers               │
│  - 512 → 256 → 128 → 1     │
│  - BatchNorm + ReLU         │
│  - Dropout: 0.3             │
└─────────────────────────────┘
         ↓
┌─────────────────────────────┐
│  Output Layer               │
│  - Sigmoid activation       │
│  - Fraud probability (0-1)  │
└─────────────────────────────┘
```

### 3.2 Detailed PyTorch Implementation

```python
import torch
import torch.nn as nn

class FraudDetectionLSTM(nn.Module):
    def __init__(
        self,
        num_merchants: int = 50000,
        num_categories: int = 50,
        num_devices: int = 10000,
        embedding_dim: int = 128,
        lstm_hidden_size: int = 256,
        lstm_num_layers: int = 2,
        dropout: float = 0.3,
        numerical_features: int = 25
    ):
        super().__init__()
        
        # Embedding layers for categorical features
        self.merchant_embedding = nn.Embedding(num_merchants, embedding_dim)
        self.category_embedding = nn.Embedding(num_categories, 32)
        self.device_embedding = nn.Embedding(num_devices, 32)
        
        # Total input size to LSTM
        lstm_input_size = embedding_dim + 32 + 32 + numerical_features
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            dropout=dropout if lstm_num_layers > 1 else 0,
            bidirectional=True
        )
        
        # Attention mechanism
        # Attention over sequence length
        self.attention = nn.Sequential(
            nn.Linear(lstm_hidden_size * 2, 128),  # *2 for bidirectional
            nn.Tanh(),
            nn.Linear(128, 1)
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden_size * 2, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
    def forward(self, merchant_ids, category_ids, device_ids, numerical_features, sequence_mask=None):
        """
        Args:
            merchant_ids: [batch, seq_len]
            category_ids: [batch, seq_len]
            device_ids: [batch, seq_len]
            numerical_features: [batch, seq_len, num_features]
            sequence_mask: [batch, seq_len] - for variable length sequences
        
        Returns:
            fraud_prob: [batch, 1]
            attention_weights: [batch, seq_len]
        """
        batch_size, seq_len = merchant_ids.size()
        
        # Get embeddings
        merchant_emb = self.merchant_embedding(merchant_ids)  # [batch, seq_len, 128]
        category_emb = self.category_embedding(category_ids)  # [batch, seq_len, 32]
        device_emb = self.device_embedding(device_ids)        # [batch, seq_len, 32]
        
        # Concatenate all features
        lstm_input = torch.cat([
            merchant_emb,
            category_emb,
            device_emb,
            numerical_features
        ], dim=-1)  # [batch, seq_len, total_features]
        
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(lstm_input)  # [batch, seq_len, hidden*2]
        
        # Attention mechanism
        attention_scores = self.attention(lstm_out)  # [batch, seq_len, 1]
        
        # Apply mask if provided (for variable length sequences)
        if sequence_mask is not None:
            attention_scores = attention_scores.masked_fill(
                sequence_mask.unsqueeze(-1) == 0, 
                float('-inf')
            )
        
        attention_weights = torch.softmax(attention_scores, dim=1)  # [batch, seq_len, 1]
        
        # Weighted sum of LSTM outputs
        context_vector = torch.sum(lstm_out * attention_weights, dim=1)  # [batch, hidden*2]
        
        # Classification
        fraud_prob = self.classifier(context_vector)  # [batch, 1]
        
        return fraud_prob, attention_weights.squeeze(-1)


# Model instantiation
model = FraudDetectionLSTM(
    num_merchants=50000,
    num_categories=50,
    num_devices=10000,
    embedding_dim=128,
    lstm_hidden_size=256,
    lstm_num_layers=2,
    dropout=0.3,
    numerical_features=25
)

print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
# Expected: ~40-50M parameters
```

### 3.3 Alternative Architectures to Compare

**Option 2: Temporal Convolutional Network (TCN)**
- Faster training than LSTM
- Better for very long sequences
- Parallel computation

**Option 3: Transformer-based**
- Multi-head attention
- Best performance but slower
- Use for final version if time permits

**Baseline Models (Must include for comparison!):**
```python
BASELINES = {
    "Random Forest": "sklearn.ensemble.RandomForestClassifier",
    "XGBoost": "xgboost.XGBClassifier",
    "Logistic Regression": "sklearn.linear_model.LogisticRegression",
    "Isolation Forest": "sklearn.ensemble.IsolationForest (unsupervised)",
    "Rule-based": "Simple if-else rules (velocity, amount thresholds)"
}
```

### 3.4 Training Configuration

```python
TRAINING_CONFIG = {
    # Optimizer
    "optimizer": "AdamW",
    "learning_rate": 1e-4,
    "weight_decay": 1e-5,
    "betas": (0.9, 0.999),
    
    # Learning rate schedule
    "scheduler": "ReduceLROnPlateau",
    "patience": 3,
    "factor": 0.5,
    "min_lr": 1e-7,
    
    # Training
    "batch_size": 128,
    "epochs": 50,
    "early_stopping_patience": 7,
    "gradient_clip": 1.0,
    
    # Loss function
    "loss": "weighted_binary_crossentropy",  # Due to imbalance
    "pos_weight": 30.0,  # Weight for fraud class (adjust based on ratio)
    
    # Data loading
    "num_workers": 8,
    "prefetch_factor": 2,
    "pin_memory": True,
    
    # Regularization
    "dropout": 0.3,
    "label_smoothing": 0.1,  # Prevents overconfidence
    
    # Hardware
    "device": "cuda",
    "mixed_precision": True,  # FP16 for speed
    "compile_model": True  # PyTorch 2.0+ for extra speed
}
```

### 3.5 Loss Function for Imbalanced Data

```python
import torch.nn.functional as F

class FocalLoss(nn.Module):
    """
    Focal Loss: Focuses on hard-to-classify examples
    Better than simple weighted BCE for fraud detection
    """
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)  # Probability of correct class
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()

# Alternative: Weighted BCE
class WeightedBCE(nn.Module):
    def __init__(self, pos_weight=30.0):
        super().__init__()
        self.pos_weight = pos_weight
    
    def forward(self, inputs, targets):
        return F.binary_cross_entropy(
            inputs, targets, 
            weight=targets * self.pos_weight + (1 - targets)
        )
```

---

## 4. EVALUATION PARAMETERS

### 4.1 Metrics Hierarchy

**Level 1: Classification Metrics** (Standard ML)
```python
CLASSIFICATION_METRICS = {
    "primary": {
        "PR-AUC": "Area under Precision-Recall curve (better for imbalanced)",
        "ROC-AUC": "Area under ROC curve",
        "F1-Score": "Harmonic mean of precision and recall",
        "F2-Score": "Weighted F-score (favors recall)"
    },
    
    "threshold_dependent": {
        "Precision": "TP / (TP + FP) - How many flagged are actually fraud",
        "Recall": "TP / (TP + FN) - How many frauds we catch",
        "Specificity": "TN / (TN + FP) - How many legit we correctly approve",
        "False Positive Rate": "FP / (FP + TN) - How many legit we wrongly block"
    },
    
    "business_focused": {
        "Precision @ 1% FPR": "Precision when FPR is 1%",
        "Recall @ 90% Precision": "Recall when precision is 90%",
        "Precision @ 95% Recall": "Precision when catching 95% of fraud"
    }
}
```

**Level 2: Business Metrics** (What companies actually care about)
```python
BUSINESS_METRICS = {
    "cost_savings": {
        "formula": "(TP * avg_fraud_amount) - (FP * customer_friction_cost)",
        "avg_fraud_amount": 180,  # USD
        "customer_friction_cost": 15,  # Cost of declining legitimate transaction
        "description": "Net financial impact"
    },
    
    "fraud_catch_rate": {
        "formula": "TP / (TP + FN)",
        "target": "> 90%",
        "description": "Percentage of actual fraud detected"
    },
    
    "false_decline_rate": {
        "formula": "FP / (FP + TN)",
        "target": "< 1%",
        "description": "Percentage of legitimate transactions blocked"
    },
    
    "manual_review_reduction": {
        "formula": "(baseline_reviews - model_reviews) / baseline_reviews",
        "description": "Percentage reduction in manual review queue"
    },
    
    "roi": {
        "formula": "(annual_savings - operational_cost) / operational_cost",
        "operational_cost": "include: compute, storage, engineering time",
        "target": "> 5x"
    }
}
```

**Level 3: Operational Metrics** (Production readiness)
```python
OPERATIONAL_METRICS = {
    "latency": {
        "p50": "< 20ms",
        "p95": "< 50ms",
        "p99": "< 100ms",
        "description": "Inference time percentiles"
    },
    
    "throughput": {
        "target": "> 10,000 requests/second",
        "description": "Transactions processed per second"
    },
    
    "model_stability": {
        "PSI": "Population Stability Index < 0.1",
        "CSI": "Characteristic Stability Index < 0.1",
        "description": "Distribution shift monitoring"
    },
    
    "fairness": {
        "demographic_parity": "< 0.05 across demographic groups",
        "equal_opportunity": "> 0.95 across groups",
        "description": "Ensure model doesn't discriminate"
    }
}
```

### 4.2 Evaluation Code Structure

```python
class FraudEvaluator:
    """Comprehensive evaluation for fraud detection"""
    
    def __init__(self, cost_fp=15, cost_fn=180):
        self.cost_fp = cost_fp  # Cost of false positive (customer friction)
        self.cost_fn = cost_fn  # Cost of false negative (fraud loss)
    
    def evaluate(self, y_true, y_pred_proba, y_pred_binary=None, threshold=0.5):
        """
        Args:
            y_true: Ground truth labels (0/1)
            y_pred_proba: Predicted probabilities (0-1)
            y_pred_binary: Predicted classes (optional, will compute if None)
            threshold: Classification threshold
        
        Returns:
            Dictionary of all metrics
        """
        if y_pred_binary is None:
            y_pred_binary = (y_pred_proba >= threshold).astype(int)
        
        results = {}
        
        # Classification metrics
        results['classification'] = {
            'roc_auc': roc_auc_score(y_true, y_pred_proba),
            'pr_auc': average_precision_score(y_true, y_pred_proba),
            'f1': f1_score(y_true, y_pred_binary),
            'f2': fbeta_score(y_true, y_pred_binary, beta=2),
            'precision': precision_score(y_true, y_pred_binary),
            'recall': recall_score(y_true, y_pred_binary),
            'accuracy': accuracy_score(y_true, y_pred_binary)
        }
        
        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary).ravel()
        results['confusion_matrix'] = {
            'TP': int(tp), 'FP': int(fp),
            'TN': int(tn), 'FN': int(fn)
        }
        
        # Rates
        results['rates'] = {
            'false_positive_rate': fp / (fp + tn),
            'false_negative_rate': fn / (fn + tp),
            'true_positive_rate': tp / (tp + fn),
            'true_negative_rate': tn / (tn + fp)
        }
        
        # Business metrics
        total_cost_saved = (tp * self.cost_fn)  # Fraud prevented
        total_cost_incurred = (fp * self.cost_fp)  # Customer friction
        net_savings = total_cost_saved - total_cost_incurred
        
        results['business'] = {
            'total_fraud_prevented_$': float(tp * self.cost_fn),
            'customer_friction_cost_$': float(fp * self.cost_fp),
            'net_savings_$': float(net_savings),
            'savings_per_transaction_$': float(net_savings / len(y_true)),
            'fraud_catch_rate_%': float(100 * tp / (tp + fn)),
            'false_decline_rate_%': float(100 * fp / (fp + tn))
        }
        
        # Precision at different recall levels
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_pred_proba)
        results['precision_at_recall'] = {
            'precision@90%_recall': float(precisions[recalls >= 0.90][0] if any(recalls >= 0.90) else 0),
            'precision@95%_recall': float(precisions[recalls >= 0.95][0] if any(recalls >= 0.95) else 0),
            'recall@90%_precision': float(recalls[precisions >= 0.90][-1] if any(precisions >= 0.90) else 0)
        }
        
        # Find optimal threshold (maximizes F1)
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
        optimal_idx = np.argmax(f1_scores)
        results['optimal_threshold'] = {
            'threshold': float(thresholds[optimal_idx]),
            'f1': float(f1_scores[optimal_idx]),
            'precision': float(precisions[optimal_idx]),
            'recall': float(recalls[optimal_idx])
        }
        
        return results
    
    def evaluate_at_multiple_thresholds(self, y_true, y_pred_proba, thresholds=None):
        """Evaluate model at different operating points"""
        if thresholds is None:
            thresholds = np.arange(0.1, 1.0, 0.1)
        
        results = []
        for threshold in thresholds:
            y_pred = (y_pred_proba >= threshold).astype(int)
            metrics = self.evaluate(y_true, y_pred_proba, y_pred, threshold)
            metrics['threshold'] = float(threshold)
            results.append(metrics)
        
        return pd.DataFrame(results)
    
    def plot_evaluation_curves(self, y_true, y_pred_proba, save_path=None):
        """Generate all evaluation plots"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. ROC Curve
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        auc = roc_auc_score(y_true, y_pred_proba)
        axes[0, 0].plot(fpr, tpr, label=f'ROC (AUC={auc:.3f})')
        axes[0, 0].plot([0, 1], [0, 1], 'k--', label='Random')
        axes[0, 0].set_xlabel('False Positive Rate')
        axes[0, 0].set_ylabel('True Positive Rate')
        axes[0, 0].set_title('ROC Curve')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # 2. Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        pr_auc = average_precision_score(y_true, y_pred_proba)
        axes[0, 1].plot(recall, precision, label=f'PR (AUC={pr_auc:.3f})')
        axes[0, 1].set_xlabel('Recall')
        axes[0, 1].set_ylabel('Precision')
        axes[0, 1].set_title('Precision-Recall Curve')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # 3. Confusion Matrix
        y_pred = (y_pred_proba >= 0.5).astype(int)
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 2])
        axes[0, 2].set_xlabel('Predicted')
        axes[0, 2].set_ylabel('Actual')
        axes[0, 2].set_title('Confusion Matrix')
        
        # 4. Prediction Distribution
        axes[1, 0].hist(y_pred_proba[y_true == 0], bins=50, alpha=0.5, label='Legitimate', density=True)
        axes[1, 0].hist(y_pred_proba[y_true == 1], bins=50, alpha=0.5, label='Fraud', density=True)
        axes[1, 0].set_xlabel('Predicted Probability')
        axes[1, 0].set_ylabel('Density')
        axes[1, 0].set_title('Prediction Distribution')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # 5. Cost vs Threshold
        thresholds = np.arange(0.05, 0.95, 0.05)
        costs = []
        for threshold in thresholds:
            y_pred = (y_pred_proba >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            cost = (fp * self.cost_fp) + (fn * self.cost_fn)
            costs.append(cost)
        
        axes[1, 1].plot(thresholds, costs)
        axes[1, 1].set_xlabel('Threshold')
        axes[1, 1].set_ylabel('Total Cost ($)')
        axes[1, 1].set_title('Cost vs Classification Threshold')
        axes[1, 1].grid(True)
        
        # 6. Business Metrics Comparison
        metrics_df = self.evaluate_at_multiple_thresholds(y_true, y_pred_proba)
        axes[1, 2].plot(metrics_df['threshold'], metrics_df['business.fraud_catch_rate_%'], label='Fraud Catch Rate')
        axes[1, 2].plot(metrics_df['threshold'], 100 - metrics_df['business.false_decline_rate_%'], label='Approval Rate')
        axes[1, 2].set_xlabel('Threshold')
        axes[1, 2].set_ylabel('Rate (%)')
        axes[1, 2].set_title('Business Metrics vs Threshold')
        axes[1, 2].legend()
        axes[1, 2].grid(True)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
```

### 4.3 Model Comparison Table

```python
def generate_comparison_table(models_dict, X_test, y_test):
    """
    Compare multiple models side-by-side
    
    Args:
        models_dict: {"Model Name": trained_model}
        X_test, y_test: Test data
    
    Returns:
        DataFrame with comparison metrics
    """
    results = []
    evaluator = FraudEvaluator()
    
    for model_name, model in models_dict.items():
        # Get predictions
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        else:
            y_pred_proba = model.predict(X_test)
        
        # Evaluate
        metrics = evaluator.evaluate(y_test, y_pred_proba)
        
        # Flatten metrics for table
        row = {
            'Model': model_name,
            'ROC-AUC': metrics['classification']['roc_auc'],
            'PR-AUC': metrics['classification']['pr_auc'],
            'F1': metrics['classification']['f1'],
            'Precision': metrics['classification']['precision'],
            'Recall': metrics['classification']['recall'],
            'FPR (%)': metrics['rates']['false_positive_rate'] * 100,
            'Fraud Catch Rate (%)': metrics['business']['fraud_catch_rate_%'],
            'Net Savings ($)': metrics['business']['net_savings_$'],
            'Precision @ 95% Recall': metrics['precision_at_recall']['precision@95%_recall']
        }
        results.append(row)
    
    df = pd.DataFrame(results)
    df = df.sort_values('Net Savings ($)', ascending=False)
    
    return df

# Example usage:
models = {
    "LSTM (Ours)": lstm_model,
    "XGBoost": xgb_model,
    "Random Forest": rf_model,
    "Logistic Regression": lr_model,
    "Rule-based": rule_based_system
}

comparison_table = generate_comparison_table(models, X_test, y_test)
print(comparison_table.to_markdown(index=False))
```

### 4.4 Target Performance Benchmarks

**Minimum Acceptable Performance:**
```python
MINIMUM_TARGETS = {
    "PR-AUC": 0.75,  # Better than 0.75
    "Fraud Catch Rate": 85,  # Catch at least 85% of fraud
    "False Positive Rate": 2.0,  # Block less than 2% of legitimate
    "Net Savings": "> $1M annually",
    "Latency p99": 100  # ms
}
```

**Excellent Performance (Top-tier):**
```python
EXCELLENT_TARGETS = {
    "PR-AUC": 0.90,
    "Fraud Catch Rate": 95,
    "False Positive Rate": 0.5,
    "Net Savings": "> $5M annually",
    "Latency p99": 50,
    "Model beats XGBoost by": "> 10%"
}
```

---

## 5. PROJECT DELIVERABLES CHECKLIST

### Must-Have Files:

```
✅ README.md
   - Problem statement
   - Results summary table
   - Architecture diagram
   - Quick start instructions
   
✅ trained_model.pt
   - Best performing model checkpoint
   - Include config used to train it
   
✅ evaluation_report.html
   - All metrics, plots, tables
   - Model comparison
   - Business impact analysis
   
✅ requirements.txt
   - Pinned versions
   
✅ Dockerfile
   - For reproducibility
   
✅ src/train.py
   - Runnable training script
   
✅ src/predict.py
   - Inference script (< 100ms)
   
✅ src/evaluate.py
   - Generate full evaluation report
   
✅ streamlit_app/app.py
   - Interactive demo
   
✅ notebooks/01_eda.ipynb
   - Data exploration
   
✅ notebooks/02_model_comparison.ipynb
   - Compare all models
```

---
