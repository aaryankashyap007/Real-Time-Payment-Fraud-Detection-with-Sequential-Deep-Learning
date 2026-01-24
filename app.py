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
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CSS FOR UI POLISH ---
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button { width: 100%; background-color: #4CAF50; color: white; border-radius: 8px; height: 50px; font-weight: bold; }
    .stButton>button:hover { background-color: #45a049; }
    .fraud-alert { padding: 20px; background-color: #ffebee; color: #c62828; border-left: 5px solid #c62828; border-radius: 5px; }
    .safe-alert { padding: 20px; background-color: #e8f5e9; color: #2e7d32; border-left: 5px solid #2e7d32; border-radius: 5px; }
    .review-alert { padding:20px; background-color:#fff3e0; color:#e65100; border-left:5px solid #e65100; border-radius:5px; }
    </style>
""", unsafe_allow_html=True)

# --- CONSTANTS ---
MODEL_PATH = 'output/fraud_detection_bilstm.pt'
PREPROCESSOR_PATH = 'output/preprocessor.pkl'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==========================================
# 1. MODEL & PREPROCESSOR DEFINITIONS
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

            # Clean timestamp for parsing
            ts_str = txn['timestamp'].replace('Z', '')
            dt = datetime.fromisoformat(ts_str)
            
            raw_nums.append([
                txn['amount'], dt.hour, dt.weekday(),
                txn['location']['lat'], txn['location']['lon'], float(txn.get('is_online', True))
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
# 2. CORE UTILITIES
# ==========================================

@st.cache_resource
def load_engine():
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

def load_history_from_json(uploaded_file):
    try:
        data = json.load(uploaded_file)
        if isinstance(data, list):
            return data
        st.warning("JSON format incorrect: Expected a list of transaction objects.")
        return []
    except Exception as e:
        st.error(f"Error reading JSON: {e}")
        return []

# ==========================================
# 3. UI LAYOUT & MAIN LOGIC
# ==========================================

def main():
    model, preprocessor = load_engine()
    if not model: return

    # --- SIDEBAR: DATA INPUT ---
    st.sidebar.title("Data Configuration")
    st.sidebar.markdown("Upload historical transaction data to provide context for the Bi-LSTM model.")
    
    uploaded_history = st.sidebar.file_uploader("Upload Transaction History (JSON)", type=["json"])
    
    if uploaded_history:
        history = load_history_from_json(uploaded_history)
        st.sidebar.success(f"Successfully loaded {len(history)} past transactions.")
    else:
        st.sidebar.info("No history uploaded. Analyzing as a 'Cold Start' transaction.")
        history = []

    st.sidebar.markdown("---")
    st.sidebar.write("### Model Metadata")
    st.sidebar.code(f"Device: {DEVICE}\nSeq Len: 20\nFeatures: 6")

    # --- MAIN PANEL ---
    st.title("FinGuard AI | Payment Risk Engine")
    st.markdown("This engine uses a **Bi-Directional LSTM with Attention** to analyze temporal patterns in user behavior.")

    col1, col2 = st.columns([1, 1.5], gap="large")

    with col1:
        st.subheader("Current Transaction")
        with st.form("transaction_form"):
            merchant_name = st.text_input("Merchant Name", value="Amazon")
            amount = st.number_input("Amount (INR)", min_value=1.0, value=1200.0)

            c1, c2 = st.columns(2)
            category = c1.selectbox("Category", ["electronics", "restaurant", "grocery", "travel", "gas_station"])
            device_type = c2.selectbox("Device", ["Android", "iOS", "Web", "Unknown"])

            city = st.selectbox("City", ["Mumbai", "Delhi", "Bangalore", "New York", "London", "Dubai"])

            loc_map = {
                "Mumbai": (19.0760, 72.8777, "IN"),
                "Delhi": (28.7041, 77.1025, "IN"),
                "Bangalore": (12.9716, 77.5946, "IN"),
                "New York": (40.7128, -74.0060, "US"),
                "London": (51.5074, -0.1278, "GB"),
                "Dubai": (25.2048, 55.2708, "AE")
            }

            submitted = st.form_submit_button("Analyze Risk")

    with col2:
        if submitted:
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

            # Inference
            start_t = datetime.now()
            inputs = preprocessor.transform_sequence(history, current_txn)

            with torch.no_grad():
                logits, _ = model(
                    inputs['merch_ids'], inputs['cat_ids'], inputs['dev_ids'], 
                    inputs['features'], inputs['mask']
                )
                prob = torch.sigmoid(logits).item()

            latency = (datetime.now() - start_t).total_seconds() * 1000

            # Result Display
            st.subheader("Risk Analysis Result")
            
            if prob > 0.8:
                st.markdown('<div class="fraud-alert"><h2>BLOCK</h2>High fraud confidence.</div>', unsafe_allow_html=True)
            elif prob > 0.5:
                st.markdown('<div class="review-alert"><h2>REVIEW</h2>Suspicious pattern detected.</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="safe-alert"><h2>APPROVE</h2>Transaction looks legitimate.</div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("Fraud Probability", f"{prob:.2%}")
            m2.metric("Inference Latency", f"{int(latency)} ms")
            m3.metric("Sequence Length", f"{min(len(history)+1, 20)}")

            st.markdown("### Logic Explanation")
            if not history:
                st.info("Cold Start: System is evaluating this transaction without historical context.")
            else:
                avg_hist = np.mean([t['amount'] for t in history])
                if amount > avg_hist * 3:
                    st.warning(f"Amount is significantly higher than historical average of ₹{avg_hist:.2f}.")
                else:
                    st.success("Transaction amount is within the typical range for this user.")

            with st.expander("View Input Sequence (JSON)"):
                st.json(history[-5:] + [current_txn])

if __name__ == "__main__":
    main()