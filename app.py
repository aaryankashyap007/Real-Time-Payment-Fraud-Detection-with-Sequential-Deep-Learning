import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pickle
import json
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
import os

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="FinGuard AI | Fraud Detection",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CSS FOR UI POLISH ---
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        border-radius: 8px;
        height: 50px;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    .fraud-alert {
        padding: 20px;
        background-color: #ffebee;
        color: #c62828;
        border-left: 5px solid #c62828;
        border-radius: 5px;
    }
    .safe-alert {
        padding: 20px;
        background-color: #e8f5e9;
        color: #2e7d32;
        border-left: 5px solid #2e7d32;
        border-radius: 5px;
    }
    </style>
""", unsafe_allow_html=True)

# --- CONSTANTS ---
MODEL_PATH = 'output/fraud_detection_bilstm.pt'
PREPROCESSOR_PATH = 'output/preprocessor.pkl'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==========================================
# 1. MODEL DEFINITIONS (Must match training)
# ==========================================
class Attention(nn.Module):
    def __init__(self, hidden_size):
        super(Attention, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1)
        )

    def forward(self, hidden_states, mask=None):
        attn_scores = self.attention(hidden_states)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask.unsqueeze(-1) == 0, float('-inf'))
        attn_weights = F.softmax(attn_scores, dim=1)
        context = torch.sum(attn_weights * hidden_states, dim=1)
        return context, attn_weights

class BiLSTM_FraudDetector(nn.Module):
    def __init__(self, config, vocab_sizes):
        super(BiLSTM_FraudDetector, self).__init__()
        self.merch_emb = nn.Embedding(vocab_sizes['merchant'], config['embedding_dims']['merchant'], padding_idx=0)
        self.cat_emb = nn.Embedding(vocab_sizes['category'], config['embedding_dims']['category'], padding_idx=0)
        self.dev_emb = nn.Embedding(vocab_sizes['device'], config['embedding_dims']['device'], padding_idx=0)
        
        input_dim = (config['embedding_dims']['merchant'] + config['embedding_dims']['category'] + 
                     config['embedding_dims']['device'] + config['num_features'])

        self.lstm = nn.LSTM(input_dim, config['lstm_hidden'], config['lstm_layers'], 
                            batch_first=True, dropout=config['dropout'], bidirectional=True)
        self.attention = Attention(config['lstm_hidden'] * 2)
        self.classifier = nn.Sequential(
            nn.Linear(config['lstm_hidden'] * 2, 128), nn.ReLU(), nn.Dropout(config['dropout']),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(config['dropout']),
            nn.Linear(64, 1)
        )

    def forward(self, merch, cat, dev, feats, mask):
        e_m = self.merch_emb(merch)
        e_c = self.cat_emb(cat)
        e_d = self.dev_emb(dev)
        x = torch.cat([e_m, e_c, e_d, feats], dim=-1)
        lstm_out, _ = self.lstm(x)
        context, weights = self.attention(lstm_out, mask)
        return self.classifier(context), weights

class FraudPreprocessor:
    def __init__(self, config):
        self.config = config
        self.merchant_vocab = {'<PAD>': 0, '<UNK>': 1}
        self.category_vocab = {'<PAD>': 0, '<UNK>': 1}
        self.device_vocab = {'<PAD>': 0, '<UNK>': 1}
        self.scaler = StandardScaler()

    def transform_sequence(self, history, current_txn):
        full_sequence = history + [current_txn]
        if len(full_sequence) > self.config['seq_len']:
            full_sequence = full_sequence[-self.config['seq_len']:]

        merch_ids = np.zeros(self.config['seq_len'], dtype=int)
        cat_ids = np.zeros(self.config['seq_len'], dtype=int)
        dev_ids = np.zeros(self.config['seq_len'], dtype=int)
        features = np.zeros((self.config['seq_len'], self.config['num_features']), dtype=float)
        mask = np.zeros(self.config['seq_len'], dtype=float)

        raw_nums = []
        for i, txn in enumerate(full_sequence):
            merch_ids[i] = self.merchant_vocab.get(txn['merchant_id'], self.merchant_vocab['<UNK>'])
            cat_ids[i] = self.category_vocab.get(txn['merchant_category'], self.category_vocab['<UNK>'])
            dev_ids[i] = self.device_vocab.get(txn.get('device_id'), self.device_vocab['<UNK>'])

            dt = datetime.fromisoformat(txn['timestamp'].replace('Z', ''))
            raw_nums.append([
                txn['amount'], dt.hour, dt.weekday(),
                txn['location']['lat'], txn['location']['lon'], float(txn['is_online'])
            ])
            mask[i] = 1.0

        if raw_nums:
            scaled_nums = self.scaler.transform(raw_nums)
            features[:len(raw_nums)] = scaled_nums

        return {
            'merch_ids': torch.tensor([merch_ids], dtype=torch.long).to(DEVICE),
            'cat_ids': torch.tensor([cat_ids], dtype=torch.long).to(DEVICE),
            'dev_ids': torch.tensor([dev_ids], dtype=torch.long).to(DEVICE),
            'features': torch.tensor([features], dtype=torch.float32).to(DEVICE),
            'mask': torch.tensor([mask], dtype=torch.float32).to(DEVICE)
        }

# ==========================================
# 2. APP LOGIC
# ==========================================
@st.cache_resource
def load_engine():
    """Load model and preprocessor once"""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(PREPROCESSOR_PATH):
        st.error(f"Missing model files! Please check paths: {MODEL_PATH}")
        return None, None

    with open(PREPROCESSOR_PATH, 'rb') as f:
        preprocessor = pickle.load(f)

    config = {
        'seq_len': 20, 'embedding_dims': {'merchant': 64, 'category': 16, 'device': 16},
        'lstm_hidden': 128, 'lstm_layers': 2, 'dropout': 0.3, 'num_features': 6
    }

    vocab_sizes = {
        'merchant': len(preprocessor.merchant_vocab),
        'category': len(preprocessor.category_vocab),
        'device': len(preprocessor.device_vocab)
    }

    model = BiLSTM_FraudDetector(config, vocab_sizes).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    return model, preprocessor

def get_mock_history():
    """Generate safe user history (Mumbai context)"""
    history = []
    base_time = datetime.now() - timedelta(days=20)
    for i in range(20):
        history.append({
            'transaction_id': f'hist_{i}',
            'timestamp': (base_time + timedelta(days=i)).isoformat() + 'Z',
            'amount': np.random.uniform(50, 1500),
            'merchant_id': 'merch_swiggy',
            'merchant_category': 'restaurant',
            'merchant_name': 'Swiggy',
            'location': {'lat': 19.0760, 'lon': 72.8777, 'city': 'Mumbai', 'country': 'IN'},
            'device_id': 'dev_android_safe',
            'is_online': True
        })
    return history

# ==========================================
# 3. UI LAYOUT
# ==========================================
def main():
    model, preprocessor = load_engine()

    if not model:
        return

    # --- SIDEBAR ---
    st.sidebar.title("🛠️ Developer Tools")
    st.sidebar.info("This dashboard simulates a real-time payment gateway environment.")
    st.sidebar.markdown("---")
    st.sidebar.subheader("User Profile")
    user_status = st.sidebar.radio("Active User Type:", ["Safe User (Mumbai)", "New User (Cold Start)"])

    history = get_mock_history() if user_status == "Safe User (Mumbai)" else []

    # --- MAIN CONTENT ---
    st.title("🛡️ FinGuard AI | Payment Risk Engine")
    st.markdown("Enter transaction details below to evaluate fraud risk in **real-time**.")

    col1, col2 = st.columns([1, 1.5], gap="large")

    # --- INPUT FORM ---
    with col1:
        st.subheader("Transaction Details")

        with st.form("transaction_form"):
            merchant_name = st.text_input("Merchant Name", value="Zomato")
            amount = st.number_input("Amount (INR)", min_value=1.0, value=450.0, step=10.0)

            c1, c2 = st.columns(2)
            category = c1.selectbox("Category", ["restaurant", "electronics", "grocery", "travel", "gas_station"])
            device_type = c2.selectbox("Device", ["Android", "iOS", "Web", "Unknown"])

            st.markdown("### 📍 Location")
            city = st.selectbox("City", ["Mumbai", "Delhi", "Bangalore", "New York", "London", "Dubai"])

            # Map cities to lat/long
            loc_map = {
                "Mumbai": (19.0760, 72.8777, "IN"),
                "Delhi": (28.7041, 77.1025, "IN"),
                "Bangalore": (12.9716, 77.5946, "IN"),
                "New York": (40.7128, -74.0060, "US"),
                "London": (51.5074, -0.1278, "GB"),
                "Dubai": (25.2048, 55.2708, "AE")
            }

            submitted = st.form_submit_button("Analyze Risk 🚀")

    # --- RESULTS PANEL ---
    with col2:
        if submitted:
            # Prepare Input
            lat, lon, country = loc_map[city]
            current_txn = {
                'transaction_id': f'txn_{datetime.now().strftime("%Y%m%d%H%M%S")}',
                'timestamp': datetime.now().isoformat() + 'Z',
                'amount': amount,
                'merchant_id': f'merch_{merchant_name.lower()}',
                'merchant_category': category,
                'merchant_name': merchant_name,
                'location': {'lat': lat, 'lon': lon, 'city': city, 'country': country},
                'device_id': f'dev_{device_type.lower()}_123',
                'is_online': True
            }

            # Run Inference
            start_t = datetime.now()
            inputs = preprocessor.transform_sequence(history, current_txn)

            with torch.no_grad():
                logits, _ = model(
                    inputs['merch_ids'], inputs['cat_ids'], inputs['dev_ids'], 
                    inputs['features'], inputs['mask']
                )
                prob = torch.sigmoid(logits).item()

            latency = (datetime.now() - start_t).total_seconds() * 1000

            # --- DISPLAY RESULTS ---
            st.subheader("Risk Analysis Result")

            # Gauge & Decision
            if prob > 0.8:
                risk_level = "CRITICAL"
                color = "red"
                st.markdown(f"""
                <div class="fraud-alert">
                    <h2>🚫 BLOCK TRANSACTION</h2>
                    <p>High confidence fraud detected. Immediate block applied.</p>
                </div>
                """, unsafe_allow_html=True)
            elif prob > 0.5:
                risk_level = "HIGH"
                color = "orange"
                st.markdown(f"""
                <div style="padding:20px; background-color:#fff3e0; color:#e65100; border-left:5px solid #e65100; border-radius:5px;">
                    <h2>⚠️ MANUAL REVIEW</h2>
                    <p>Suspicious activity detected. Verification required.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                risk_level = "LOW"
                color = "green"
                st.markdown(f"""
                <div class="safe-alert">
                    <h2>✅ APPROVE</h2>
                    <p>Transaction looks safe. Proceeding to settlement.</p>
                </div>
                """, unsafe_allow_html=True)

            # Metrics Row
            st.markdown("<br>", unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("Fraud Probability", f"{prob:.2%}", delta_color="inverse")
            m2.metric("Inference Latency", f"{int(latency)} ms")
            m3.metric("Risk Level", risk_level)

            # Explanation Logic
            st.markdown("### 🧠 Why this decision?")
            reasons = []

            # 1. Amount Check
            hist_amts = [t['amount'] for t in history]
            if hist_amts:
                avg_amt = np.mean(hist_amts)
                if amount > avg_amt * 5:
                    reasons.append(f"Amount (₹{amount}) is **{amount/avg_amt:.1f}x** higher than user average (₹{avg_amt:.0f}).")

            # 2. Location Check
            if history:
                home_city = history[0]['location']['city']
                if city != home_city:
                    reasons.append(f"Unusual location: **{city}** (User usually in {home_city}).")

            if prob > 0.5 and not reasons:
                reasons.append("Complex behavioral pattern detected by Bi-LSTM model.")
            elif prob < 0.5 and not reasons:
                reasons.append("Transaction aligns with past user behavior.")

            for r in reasons:
                st.info(r)

            # Debug Data
            with st.expander("View Raw JSON Output"):
                st.json(current_txn)

if __name__ == "__main__":
    main()