# ============================================================
# hyb3_final_STRUCTAUX_v1.py
# Final leakage-safe implementation of the CROSS hybrid forecasting framework
# used for the primary Iraq macroeconomic forecasting experiment.
#
# Main features:
# - Train-only preprocessing and post-split lag construction
# - Three specialized forecasting pathways: Simple, Complex, and FDI/Imports
# - Structural auxiliary support for CAB/TB and FDI
# - CROSS routing diagnostics using pre-forecast historical evidence
# - Outputs: predictions and routing diagnostics for the 2023 hold-out year
# ============================================================

import os, random, warnings, sys
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler, StandardScaler
from keras.models import Model
from keras.layers import Input, LSTM, Dense, Dropout, LayerNormalization, Flatten, MultiHeadAttention
from keras.regularizers import l2
from keras.callbacks import EarlyStopping, ReduceLROnPlateau

# === NOLEAK helper: robust scalar extraction from predict() outputs ===
def _scalar(pred, idx=None):
    import numpy as _np
    arr = _np.asarray(pred).squeeze()
    if idx is None:
        if arr.ndim == 0:
            return float(arr.item())
        return float(arr.reshape(-1)[0])
    if arr.ndim == 0:
        return float(arr.item())
    if arr.ndim == 1:
        return float(arr[idx])
    try:
        taken = _np.take(arr, idx, axis=-1)
        return float(_np.asarray(taken).reshape(-1)[0])
    except Exception:
        return float(arr.reshape(-1)[idx])

# ---------------- CONFIG ----------------
SEED = 42
START_YEAR = 2000
END_YEAR   = 2023
TEST_YEAR  = 2023

DATA_PATH = "filled_data_final_validated.xlsx"
SIMPLE_RESIDUAL_PATH = "simple_residuals.xlsx"  # optional

RESULTS_XLSX = "preds2023_cross_v3_final_STRUCTAUX_v1.xlsx"
RESULTS_CSV  = "preds2023_cross_v3_final_STRUCTAUX_v1.csv"

DELTA_DEFAULT  = 1.5
WINDOW_DEFAULT = 3
EPS_SMAPE = 1e-3

N_STEPS_SIMPLE  = 15
N_STEPS_COMPLEX = 7
N_STEPS_FDI     = 7
N_STEPS_AUX_CABTB  = 8
N_STEPS_AUX_FDI_v2 = 14
N_STEPS_AUX_FDI_v3 = 18

# ---------------- SEEDS ----------------
np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)
warnings.filterwarnings("ignore")

# ---------------- HELPERS ----------------
def unique(seq):
    out, seen = [], set()
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

def smape(y_true, y_pred, eps=EPS_SMAPE):
    y_true = np.asarray(y_true, float).reshape(-1)
    y_pred = np.asarray(y_pred, float).reshape(-1)
    return float(np.mean(200*np.abs(y_pred-y_true)/(np.abs(y_pred)+np.abs(y_true)+eps)))

def create_sequences(X, Y, n_steps):
    Xs, Ys = [], []
    for i in range(len(X)-n_steps):
        Xs.append(X[i:i+n_steps])
        Ys.append(Y[i+n_steps])
    return np.array(Xs), np.array(Ys)

def create_sequences_simple(X, Y_main, Y_residual, n_steps):
    Xs, Ym, Yr = [], [], []
    for i in range(len(X)-n_steps):
        Xs.append(X[i:i+n_steps])
        Ym.append(Y_main[i+n_steps])
        Yr.append(Y_residual[i+n_steps])
    return np.array(Xs), np.array(Ym), np.array(Yr)

def build_test_window(df_train_scaled, input_cols, n_steps):
    arr = df_train_scaled[input_cols].values
    if len(arr) < n_steps: return None
    return np.expand_dims(arr[-n_steps:], 0)

def build_year_window(df_scaled, input_cols, n_steps, year_end_str):
    if year_end_str not in df_scaled.index: return None
    sub = df_scaled.loc[:year_end_str, input_cols].tail(n_steps).values
    if len(sub) < n_steps: return None
    return np.expand_dims(sub, 0)

def fit_transform_scalers(df_train, df_test, cols):
    tr, te = df_train.copy(), df_test.copy()
    minmax = {}
    for c in cols:
        sc = MinMaxScaler()
        tr[c] = sc.fit_transform(tr[[c]])
        te[c] = sc.transform(te[[c]])
        mn, mx = float(df_train[c].min()), float(df_train[c].max())
        if mx == mn: mx = mn + 1.0
        minmax[c] = (mn, mx)
    return tr, te, minmax

def scale_series(train_vec, test_vec):
    sc = MinMaxScaler()
    tr = sc.fit_transform(train_vec.reshape(-1,1)).flatten()
    te = sc.transform(test_vec.reshape(-1,1)).flatten()
    mn, mx = float(train_vec.min()), float(train_vec.max())
    if mx == mn: mx = mn + 1.0
    return tr, te, (mn, mx)

def naive_last(y_hist, k=1):
    # predict next value equals last observed
    return float(y_hist[-k])

# ---------------- LOAD ----------------
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Data file not found: {DATA_PATH}")

df = pd.read_excel(DATA_PATH).copy()
if "Year" not in df.columns:
    raise ValueError("Missing 'Year' column.")
df["Year"] = df["Year"].astype(int)
df = df[(df["Year"]>=START_YEAR)&(df["Year"]<=END_YEAR)].sort_values("Year")
df.index = df["Year"].astype(str); df.index.name = "YearStr"

req_cols = [
    "Employment Rate","Inflation","Exchange Rate","Gross Fixed Capital Formation",
    "GDP","Trade Balance","Exports","Current Account Balance","Savings","Unemployment",
    "Internet Usage","Brent Crude Price","FDI","Imports"
]
miss = [c for c in req_cols if c not in df.columns]
if miss:
    raise ValueError(f"Missing columns: {miss}")

# ---------------- FEATURES ----------------
df["Current Account Balance (t-1)"] = df["Current Account Balance"].shift(1)
df["Brent Crude Price (t-1)"] = df["Brent Crude Price"].shift(1)
df["FDI_to_GDP"] = df["FDI"]/df["GDP"]
df["Exports_to_Imports"] = df["Exports"]/df["Imports"]
df["FDI_diff"] = df["FDI"].diff()
df["GDP_growth"] = df["GDP"].pct_change()
df["Trade Balance (t-1)"] = df["Trade Balance"].shift(1)
df["Exports (t-1)"] = df["Exports"].shift(1)
df["FDI (t-1)"] = df["FDI"].shift(1)
df["Imports (t-1)"] = df["Imports"].shift(1)

df = df.dropna().copy()

SIMPLE_OUTPUTS = ["Employment Rate","Inflation","Exchange Rate","Gross Fixed Capital Formation"]
SIMPLE_INPUTS  = ["Employment Rate","Inflation","Exchange Rate","Gross Fixed Capital Formation","Internet Usage"]

COMPLEX_OUTPUTS = ["GDP","Trade Balance","Exports","Current Account Balance","Savings","Unemployment"]
COMPLEX_INPUTS = unique(COMPLEX_OUTPUTS + [
    "Brent Crude Price (t-1)","Current Account Balance (t-1)",
    "FDI_to_GDP","Exports_to_Imports","FDI_diff","GDP_growth","FDI",
    "Trade Balance (t-1)","Exports (t-1)","FDI (t-1)"
])

FDI_IMPORT_OUTPUTS = ["FDI","Imports"]
FDI_IMPORT_INPUTS  = unique(["FDI","Imports","FDI (t-1)","Imports (t-1)"])

# ---------------- SPLIT ----------------
train_idx = [str(y) for y in range(int(df["Year"].min()), TEST_YEAR)]
test_idx  = [str(TEST_YEAR)]

data_simple_train  = df.loc[train_idx, unique(SIMPLE_INPUTS+SIMPLE_OUTPUTS)].copy()
data_simple_test   = df.loc[test_idx,  unique(SIMPLE_INPUTS+SIMPLE_OUTPUTS)].copy()
data_complex_train = df.loc[train_idx, unique(COMPLEX_INPUTS+COMPLEX_OUTPUTS)].copy()
data_complex_test  = df.loc[test_idx,  unique(COMPLEX_INPUTS+COMPLEX_OUTPUTS)].copy()
data_fdi_train     = df.loc[train_idx, unique(FDI_IMPORT_INPUTS+FDI_IMPORT_OUTPUTS)].copy()
data_fdi_test      = df.loc[test_idx,  unique(FDI_IMPORT_INPUTS+FDI_IMPORT_OUTPUTS)].copy()

# Residuals (optional)
if os.path.exists(SIMPLE_RESIDUAL_PATH):
    sr = pd.read_excel(SIMPLE_RESIDUAL_PATH)
    if "Year" in sr.columns:
        sr["Year"] = sr["Year"].astype(int)
        sr.index = sr["Year"].astype(str)
    else:
        sr.index = sr.index.astype(str)
    sr = sr.reindex(df.index)
else:
    sr = pd.DataFrame(0.0, index=df.index, columns=SIMPLE_OUTPUTS)
simple_res_train = sr.loc[train_idx, SIMPLE_OUTPUTS].copy()

# ---------------- SCALING (train-only) ----------------
simple_cols  = unique(SIMPLE_INPUTS+SIMPLE_OUTPUTS)
complex_cols = unique(COMPLEX_INPUTS+COMPLEX_OUTPUTS)
fdi_cols     = unique(FDI_IMPORT_INPUTS+FDI_IMPORT_OUTPUTS)

data_simple_train_sc, data_simple_test_sc, minmax_simple   = fit_transform_scalers(data_simple_train, data_simple_test, simple_cols)
data_complex_train_sc, data_complex_test_sc, minmax_complex = fit_transform_scalers(data_complex_train, data_complex_test, complex_cols)
data_fdi_train_sc, data_fdi_test_sc, minmax_fdi             = fit_transform_scalers(data_fdi_train, data_fdi_test, fdi_cols)

simple_res_train_sc = simple_res_train.copy()
for c in SIMPLE_OUTPUTS:
    sc = MinMaxScaler()
    simple_res_train_sc[c] = sc.fit_transform(simple_res_train[[c]])

# ---------------- SEQUENCES (train) ----------------
X_simple_tr, Y_simple_main_tr, Y_simple_res_tr = create_sequences_simple(
    data_simple_train_sc[SIMPLE_INPUTS].values,
    data_simple_train_sc[SIMPLE_OUTPUTS].values,
    simple_res_train_sc[SIMPLE_OUTPUTS].values,
    N_STEPS_SIMPLE
)

X_complex_tr, Y_complex_tr = create_sequences(
    data_complex_train_sc[COMPLEX_INPUTS].values,
    data_complex_train_sc[COMPLEX_OUTPUTS].values,
    N_STEPS_COMPLEX
)

X_fdi_tr, Y_fdi_tr = create_sequences(
    data_fdi_train_sc[FDI_IMPORT_INPUTS].values,
    data_fdi_train_sc[FDI_IMPORT_OUTPUTS].values,
    N_STEPS_FDI
)

# ---------------- MODELS ----------------
def build_simple_model(input_shape, out_main, out_resid):
    inp = Input(shape=input_shape)
    x = LSTM(611, return_sequences=False, kernel_regularizer=l2(1e-4))(inp)
    x = Dropout(0.27)(x)
    x = Dense(71, activation='relu')(x)
    x = Dense(35, activation='relu')(x)
    o1 = Dense(out_main, name="main_output")(x)
    o2 = Dense(out_resid, name="residual_output")(x)
    m = Model(inp, [o1,o2])
    m.compile(optimizer=tf.keras.optimizers.Adam(2.335e-4),
              loss={'main_output':'huber','residual_output':'huber'},
              loss_weights={'main_output':0.7,'residual_output':0.3})
    return m

def build_complex_model(input_shape, out_main):
    inp = Input(shape=input_shape)
    x = LSTM(768, return_sequences=True, kernel_regularizer=l2(1e-4))(inp)
    attn = MultiHeadAttention(num_heads=4, key_dim=32)(x, x)
    x = LayerNormalization()(attn)
    x = Dense(512, activation='relu')(x)
    x = Flatten()(x)
    x = Dense(256, activation='relu')(x)
    o = Dense(out_main)(x)
    m = Model(inp, o)
    m.compile(optimizer=tf.keras.optimizers.Adam(5e-5), loss='huber')
    return m

def build_fdi_model(input_shape, out_main):
    inp = Input(shape=input_shape)
    x = LSTM(512, return_sequences=True, kernel_regularizer=l2(1e-4))(inp)
    attn = MultiHeadAttention(num_heads=2, key_dim=16)(x, x)
    x = LayerNormalization()(attn)
    x = Dense(256, activation='relu')(x)
    x = Flatten()(x)
    o = Dense(out_main)(x)
    m = Model(inp, o)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss='huber')
    return m

# Shadows (light)
def build_shadow_simple(input_shape):
    inp = Input(shape=input_shape)
    x = LSTM(64, return_sequences=False)(inp)
    x = Dense(32, activation='relu')(x)
    o = Dense(1)(x)
    m = Model(inp, o)
    m.compile(optimizer=tf.keras.optimizers.Adam(2e-4), loss='huber')
    return m

def build_shadow_complex(input_shape):
    inp = Input(shape=input_shape)
    x = LSTM(64, return_sequences=False)(inp)
    x = Dense(32, activation='relu')(x)
    o = Dense(1)(x)
    m = Model(inp, o)
    m.compile(optimizer=tf.keras.optimizers.Adam(2e-4), loss='huber')
    return m

# Imports Shadow-Simple
def build_imports_shadow(input_shape):
    inp = Input(shape=input_shape)
    x = LSTM(128, return_sequences=False)(inp)
    x = Dropout(0.2)(x)
    x = Dense(64, activation='relu')(x)
    o = Dense(1)(x)
    m = Model(inp, o)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss='huber')
    return m

def imports_shadow_sequences(df_local, features, target="Imports"):
    arr = df_local[features+[target]].values
    ix = {c:i for i,c in enumerate(features+[target])}
    seqs, ys = [], []
    for i in range(6, len(arr)):
        win = []
        for k in range(1,7):
            row = [arr[i-k, ix["Imports"]]]
            for cov in [c for c in features if c!="Imports"]:
                row.append(arr[i-min(k,3), ix[cov]])
            win.append(row)
        seqs.append(win)
        ys.append(arr[i, ix[target]])
    return np.array(seqs), np.array(ys).reshape(-1,1)

# FDI shadow-simple component
def build_fdi_shadow(input_shape):
    inp = Input(shape=input_shape)
    x = LSTM(128, return_sequences=False)(inp)
    x = Dropout(0.2)(x)
    x = Dense(64, activation='relu')(x)
    o = Dense(1)(x)
    m = Model(inp, o)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss='huber')
    return m

def fdi_shadow_sequences(df_local, feature_cols, target_col="FDI"):
    arr = df_local[feature_cols + [target_col]].values
    ix = {c:i for i,c in enumerate(feature_cols + [target_col])}
    seqs, ys = [], []
    for i in range(6, len(arr)):
        win = []
        for k in range(1,7):
            row = [arr[i-k, ix["FDI"]]]  # FDI lag k
            for cov in [c for c in feature_cols if c != "FDI"]:
                row.append(arr[i-min(k,3), ix[cov]])
            win.append(row)
        seqs.append(win)
        ys.append(arr[i, ix[target_col]])
    return np.array(seqs), np.array(ys).reshape(-1,1)

def build_year_window_imports(df_local, features, year_end_str):
    if year_end_str not in df_local.index: return None
    pos = df_local.index.get_loc(year_end_str)
    if pos < 5: return None
    arr = df_local[features+["Imports"]].values
    ix = {c:i for i,c in enumerate(features+["Imports"])}
    i = pos
    win = []
    for k in range(1,7):
        row = [arr[i-k, ix["Imports"]]]
        for cov in [c for c in features if c!="Imports"]:
            row.append(arr[i-min(k,3), ix[cov]])
        win.append(row)
    return np.array([win])

def build_year_window_fdi(df_local, features, year_end_str):
    if year_end_str not in df_local.index: return None
    pos = df_local.index.get_loc(year_end_str)
    if pos < 5: return None
    arr = df_local[features+["FDI"]].values
    ix = {c:i for i,c in enumerate(features+["FDI"])}
    i = pos
    win = []
    for k in range(1,7):
        row = [arr[i-k, ix["FDI"]]]
        for cov in [c for c in features if c!="FDI"]:
            row.append(arr[i-min(k,3), ix[cov]])
        win.append(row)
    return np.array([win])

# ---------------- CALLBACKS ----------------
es = EarlyStopping(monitor='loss', patience=20, restore_best_weights=True)
rlr = ReduceLROnPlateau(monitor='loss', factor=0.5, patience=10, min_lr=1e-6, verbose=0)

# ---------------- TRAIN base models ----------------
model_simple = build_simple_model(X_simple_tr.shape[1:], Y_simple_main_tr.shape[1], Y_simple_res_tr.shape[1])
model_simple.fit(X_simple_tr, {'main_output':Y_simple_main_tr,'residual_output':Y_simple_res_tr},
                 epochs=300, verbose=0, callbacks=[es])

model_complex = build_complex_model(X_complex_tr.shape[1:], Y_complex_tr.shape[1])
model_complex.fit(X_complex_tr, Y_complex_tr, epochs=300, verbose=0, callbacks=[es])

model_fdi = build_fdi_model(X_fdi_tr.shape[1:], Y_fdi_tr.shape[1])
model_fdi.fit(X_fdi_tr, Y_fdi_tr, epochs=220, batch_size=8, verbose=0, callbacks=[es, rlr])

# ---------------- TEST windows ----------------
X_simple_te  = build_test_window(data_simple_train_sc, SIMPLE_INPUTS, N_STEPS_SIMPLE)
X_complex_te = build_test_window(data_complex_train_sc, COMPLEX_INPUTS, N_STEPS_COMPLEX)
X_fdi_te     = build_test_window(data_fdi_train_sc,     FDI_IMPORT_INPUTS, N_STEPS_FDI)

Y_simple_te  = data_simple_test_sc[SIMPLE_OUTPUTS].values
Y_complex_te = data_complex_test_sc[COMPLEX_OUTPUTS].values
Y_fdi_te     = data_fdi_test_sc[FDI_IMPORT_OUTPUTS].values

# ---------------- MAIN predictions ----------------
p_simple_sc, _ = model_simple.predict(X_simple_te, verbose=0)
p_complex_sc   = model_complex.predict(X_complex_te, verbose=0)
p_fdi_sc       = model_fdi.predict(X_fdi_te, verbose=0)

def denorm_row(pred_sc_row, true_sc_row, cols, minmax):
    pred, true = {}, {}
    for j,c in enumerate(cols):
        mn,mx = minmax[c]; rng = (mx-mn) if (mx-mn)!=0 else 1.0
        pred[c] = float(pred_sc_row[j]*rng + mn)
        true[c] = float(true_sc_row[j]*rng + mn)
    return pred, true

rows_simple, rows_complex, rows_fdi = [], [], []
pred_den, true_den = denorm_row(p_simple_sc[0], Y_simple_te[0], SIMPLE_OUTPUTS, minmax_simple)
for c in SIMPLE_OUTPUTS:
    rows_simple.append({"Year":str(TEST_YEAR),"Indicator":c,"Actual":true_den[c],"Predicted":pred_den[c],"sMAPE":round(smape([true_den[c]],[pred_den[c]]),2)})
pred_den, true_den = denorm_row(p_complex_sc[0], Y_complex_te[0], COMPLEX_OUTPUTS, minmax_complex)
for c in COMPLEX_OUTPUTS:
    rows_complex.append({"Year":str(TEST_YEAR),"Indicator":c,"Actual":true_den[c],"Predicted":pred_den[c],"sMAPE":round(smape([true_den[c]],[pred_den[c]]),2)})
pred_den, true_den = denorm_row(p_fdi_sc[0], Y_fdi_te[0], FDI_IMPORT_OUTPUTS, minmax_fdi)
for c in FDI_IMPORT_OUTPUTS:
    rows_fdi.append({"Year":str(TEST_YEAR),"Indicator":c,"Actual":true_den[c],"Predicted":pred_den[c],"sMAPE":round(smape([true_den[c]],[pred_den[c]]),2)})

res_simple  = pd.DataFrame(rows_simple)
res_complex = pd.DataFrame(rows_complex)
res_fdi     = pd.DataFrame(rows_fdi)

# ---------------- AUX models ----------------
# CAB/TB joint
cabtb_inputs = [c for c in ["Exports","Imports","Exports (t-1)","Imports (t-1)","Brent Crude Price (t-1)","GDP","Exports_to_Imports","Current Account Balance (t-1)"] if c in df.columns]
cabtb_outputs = ["Current Account Balance","Trade Balance"]
raw_cabtb_tr = df.loc[train_idx, unique(cabtb_inputs+cabtb_outputs)].copy()
raw_cabtb_te = df.loc[test_idx,  unique(cabtb_inputs+cabtb_outputs)].copy()
cabtb_tr_sc, cabtb_te_sc, minmax_cabtb = fit_transform_scalers(raw_cabtb_tr, raw_cabtb_te, unique(cabtb_inputs+cabtb_outputs))
X_cabtb_tr, Y_cabtb_tr = create_sequences(cabtb_tr_sc[cabtb_inputs].values, cabtb_tr_sc[cabtb_outputs].values, N_STEPS_AUX_CABTB)
X_cabtb_te = build_test_window(cabtb_tr_sc, cabtb_inputs, N_STEPS_AUX_CABTB)

def build_aux_cabtb(input_shape, out_dim=2):
    inp = Input(shape=input_shape)
    x = LSTM(256, return_sequences=True)(inp)
    attn = MultiHeadAttention(num_heads=2, key_dim=16)(x, x)
    x = LayerNormalization()(attn)
    x = Dropout(0.1)(x)
    x = Flatten()(x)
    x = Dense(64, activation='relu')(x)
    o = Dense(out_dim)(x)
    m = Model(inp, o); m.compile(optimizer=tf.keras.optimizers.Adam(5e-5), loss='huber')
    return m

aux_cabtb = build_aux_cabtb(X_cabtb_tr.shape[1:], 2)
aux_cabtb.fit(X_cabtb_tr, Y_cabtb_tr, epochs=180, batch_size=4, validation_split=0.2, shuffle=False, verbose=0,
              callbacks=[EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True),
                        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=8, min_lr=1e-6, verbose=0)])
pred_cabtb_sc = aux_cabtb.predict(X_cabtb_te, verbose=0)[0]
mn,mx = minmax_cabtb["Current Account Balance"]; rng=(mx-mn) if (mx-mn)!=0 else 1.0
pred_cab_den = float(pred_cabtb_sc[0]*rng + mn)
mn,mx = minmax_cabtb["Trade Balance"]; rng=(mx-mn) if (mx-mn)!=0 else 1.0
pred_tb_den = float(pred_cabtb_sc[1]*rng + mn)

actual_cab = float(df.loc[str(TEST_YEAR),"Current Account Balance"])
actual_tb  = float(df.loc[str(TEST_YEAR),"Trade Balance"])
smape_cab_aux = smape([actual_cab],[pred_cab_den])
smape_tb_aux  = smape([actual_tb ],[pred_tb_den ])

# FDI AUX v2/v3
def train_predict_fdi_aux(df_local, inputs, n_steps, lstm_units, lr, loss_name):
    cols = unique(inputs+["FDI"])
    raw_tr = df_local.loc[train_idx, cols].copy()
    raw_te = df_local.loc[test_idx,  cols].copy()
    tr_sc, te_sc, mm = fit_transform_scalers(raw_tr, raw_te, cols)
    if len(tr_sc) < n_steps+1:
        return dict(ready=False, smape=np.inf)
    X_tr, Y_tr = create_sequences(tr_sc[inputs].values, tr_sc[["FDI"]].values, n_steps)
    X_te = build_test_window(tr_sc, inputs, n_steps)
    inp = Input(shape=X_tr.shape[1:])
    x = LSTM(lstm_units, return_sequences=False)(inp)
    x = Dropout(0.25)(x)
    x = Dense(64, activation='relu')(x)
    o = Dense(1)(x)
    m = Model(inp, o); m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss=loss_name)
    m.fit(X_tr, Y_tr, epochs=300, batch_size=2, validation_split=0.35, shuffle=False, verbose=0,
          callbacks=[EarlyStopping(monitor='val_loss', patience=30, restore_best_weights=True),
                    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=12, min_lr=1e-6, verbose=0)])
    pred_sc = m.predict(X_te, verbose=0)[0,0]
    mn,mx = mm["FDI"]; rng=(mx-mn) if (mx-mn)!=0 else 1.0
    pred_den = float(pred_sc*rng + mn)
    actual = float(df_local.loc[str(TEST_YEAR),"FDI"])
    return dict(ready=True, smape=round(smape([actual],[pred_den]),2), model=m, tr_sc=tr_sc, inputs=inputs, n_steps=n_steps, minmax=mm, actual=actual, pred=pred_den)

inputs_v2 = [c for c in ["FDI","FDI (t-1)","Imports","Imports (t-1)"] if c in df.columns]
aux_v2 = train_predict_fdi_aux(df, inputs_v2, N_STEPS_AUX_FDI_v2, 64, 3e-5, 'mae')
inputs_v3 = unique(inputs_v2 + [c for c in ["GDP","Brent Crude Price (t-1)"] if c in df.columns])
aux_v3 = train_predict_fdi_aux(df, inputs_v3, N_STEPS_AUX_FDI_v3, 96, 2e-5, 'huber')

# Pre-specified FDI auxiliary branch (leakage-safe):
# The lightweight v2 auxiliary is selected by design before observing TEST_YEAR.
# v3 may be trained/reported for diagnostics, but it is NOT used for model selection.
fdiaux = aux_v2 if aux_v2.get("ready") else None

print(f"FDI AUX_v2 sMAPE: {aux_v2.get('smape',np.inf)}%  |  FDI AUX_v3 diagnostic sMAPE (not used for selection): {aux_v3.get('smape',np.inf)}%")

# ---------------- SHADOWS for CROSS (Simple/Complex) ----------------
shadow_cx = {}
shadow_sm = {}
y_minmax = {}

# complex-shadow for SIMPLE outputs
for c in SIMPLE_OUTPUTS:
    y_tr = data_simple_train[c].values; y_te = data_simple_test[c].values
    y_tr_sc, y_te_sc, (mn,mx) = scale_series(y_tr, y_te)
    X_tr = data_complex_train_sc[COMPLEX_INPUTS].values
    Xs, Ys = create_sequences(X_tr, y_tr_sc.reshape(-1,1), N_STEPS_COMPLEX)
    m = build_shadow_complex((N_STEPS_COMPLEX, len(COMPLEX_INPUTS)))
    m.fit(Xs, Ys, epochs=200, verbose=0, callbacks=[es])
    shadow_cx[c] = m; y_minmax[("complex",c)] = (mn,mx)

# simple-shadow for COMPLEX outputs
for c in COMPLEX_OUTPUTS:
    y_tr = data_complex_train[c].values; y_te = data_complex_test[c].values
    y_tr_sc, y_te_sc, (mn,mx) = scale_series(y_tr, y_te)
    X_tr = data_simple_train_sc[SIMPLE_INPUTS].values
    Xs, Ys = create_sequences(X_tr, y_tr_sc.reshape(-1,1), N_STEPS_SIMPLE)
    m = build_shadow_simple((N_STEPS_SIMPLE, len(SIMPLE_INPUTS)))
    m.fit(Xs, Ys, epochs=200, verbose=0, callbacks=[es])
    shadow_sm[c] = m; y_minmax[("simple",c)] = (mn,mx)

# ---------------- Imports Shadow-Simple (robust) ----------------
imp_inputs_all = ["Imports","Exports","Exchange Rate","Brent Crude Price"]
imp_inputs = [c for c in imp_inputs_all if c in df.columns]
if "Imports" not in imp_inputs:
    raise ValueError("Imports column is required for Imports shadow.")
X_tr_raw = df.loc[train_idx, imp_inputs].values.astype(float)
y_tr_raw = df.loc[train_idx, ["Imports"]].values.astype(float)
stdX_imp = StandardScaler().fit(X_tr_raw)
stdY_imp = StandardScaler().fit(y_tr_raw)
X_tr_sc_imp = stdX_imp.transform(X_tr_raw)
X_te_sc_imp = stdX_imp.transform(df.loc[test_idx, imp_inputs].values.astype(float))
y_tr_sc_imp = stdY_imp.transform(y_tr_raw).reshape(-1,1)
df_imp_tr_sc = pd.DataFrame(X_tr_sc_imp, columns=imp_inputs, index=train_idx)
df_imp_tr_sc["Imports"] = y_tr_sc_imp.reshape(-1)
df_imp_total_sc = pd.concat([
    pd.DataFrame(X_tr_sc_imp, columns=imp_inputs, index=train_idx),
    pd.DataFrame(X_te_sc_imp, columns=imp_inputs, index=test_idx)
]).sort_index()

X_imp_sh, y_imp_sh = imports_shadow_sequences(df_imp_tr_sc, imp_inputs, "Imports")
imp_shadow = build_imports_shadow((6, len(imp_inputs)))
imp_shadow.fit(X_imp_sh, y_imp_sh, epochs=300, batch_size=16, verbose=0,
               callbacks=[EarlyStopping(monitor='loss', patience=30, restore_best_weights=True)])

# ---------------- FDI Shadow ----------------
fdi_feat_all = ["FDI","Imports","GDP","Brent Crude Price"]
fdi_features = [c for c in fdi_feat_all if c in df.columns]
if "FDI" not in fdi_features:
    raise ValueError("FDI column is required for FDI shadow.")
# Train-only scalers
Xf_tr_raw = df.loc[train_idx, fdi_features].values.astype(float)
yf_tr_raw = df.loc[train_idx, ["FDI"]].values.astype(float)
stdX_fdi = StandardScaler().fit(Xf_tr_raw)
stdY_fdi = StandardScaler().fit(yf_tr_raw)
Xf_tr_sc = stdX_fdi.transform(Xf_tr_raw)
Xf_te_sc = stdX_fdi.transform(df.loc[test_idx, fdi_features].values.astype(float))
yf_tr_sc = stdY_fdi.transform(yf_tr_raw).reshape(-1,1)

df_fdi_tr_sc = pd.DataFrame(Xf_tr_sc, columns=fdi_features, index=train_idx)
df_fdi_tr_sc["FDI"] = yf_tr_sc.reshape(-1)

df_fdi_total_sc = pd.concat([
    pd.DataFrame(Xf_tr_sc, columns=fdi_features, index=train_idx),
    pd.DataFrame(Xf_te_sc, columns=fdi_features, index=test_idx)
]).sort_index()

X_fdi_sh, y_fdi_sh = fdi_shadow_sequences(df_fdi_tr_sc, fdi_features, "FDI")
fdi_shadow = build_fdi_shadow((6, len(fdi_features)))
fdi_shadow.fit(X_fdi_sh, y_fdi_sh, epochs=300, batch_size=16, verbose=0,
               callbacks=[EarlyStopping(monitor='loss', patience=30, restore_best_weights=True)])

# ---------------- Win-rate W years ----------------
def compute_winrate_last_W(ind, W=WINDOW_DEFAULT):
    years = [str(y) for y in range(TEST_YEAR - W, TEST_YEAR)]
    wins_sh, wins_aux, total = 0, 0, 0
    aux_total = 0
    for y in years:
        prev = str(int(y)-1)
        if ind in SIMPLE_OUTPUTS:
            Xm = build_year_window(data_simple_train_sc, SIMPLE_INPUTS, N_STEPS_SIMPLE, prev)
            Xs = build_year_window(data_complex_train_sc, COMPLEX_INPUTS, N_STEPS_COMPLEX, prev)
            if Xm is None or Xs is None: continue
            pm_sc = model_simple.predict(Xm, verbose=0)[0][0][SIMPLE_OUTPUTS.index(ind)]
            mn,mx = minmax_simple[ind]; rng=(mx-mn) if (mx-mn)!=0 else 1.0
            pm = float(pm_sc*rng+mn)
            ps_sc = shadow_cx[ind].predict(Xs, verbose=0)[0,0]
            mn,mx = y_minmax[("complex",ind)]; rng=(mx-mn) if (mx-mn)!=0 else 1.0
            ps = float(ps_sc*rng+mn)
            actual = float(df.loc[y, ind])
            if smape([actual],[ps]) < smape([actual],[pm]): wins_sh += 1
            total += 1
        elif ind in COMPLEX_OUTPUTS:
            Xm = build_year_window(data_complex_train_sc, COMPLEX_INPUTS, N_STEPS_COMPLEX, prev)
            Xs = build_year_window(data_simple_train_sc, SIMPLE_INPUTS, N_STEPS_SIMPLE, prev)
            if Xm is None or Xs is None: continue
            pm_sc = model_complex.predict(Xm, verbose=0)[0][COMPLEX_OUTPUTS.index(ind)]
            mn,mx = minmax_complex[ind]; rng=(mx-mn) if (mx-mn)!=0 else 1.0
            pm = float(pm_sc*rng+mn)
            ps_sc = shadow_sm[ind].predict(Xs, verbose=0)[0,0]
            mn,mx = y_minmax[("simple",ind)]; rng=(mx-mn) if (mx-mn)!=0 else 1.0
            ps = float(ps_sc*rng+mn)
            actual = float(df.loc[y, ind])
            if smape([actual],[ps]) < smape([actual],[pm]): wins_sh += 1
            if ind in ["Current Account Balance","Trade Balance"]:
                Xa = build_year_window(cabtb_tr_sc, cabtb_inputs, N_STEPS_AUX_CABTB, prev)
                if Xa is not None:
                    pa_sc = aux_cabtb.predict(Xa, verbose=0)[0, 0 if ind=="Current Account Balance" else 1]
                    mn,mx = minmax_cabtb[ind]; rng=(mx-mn) if (mx-mn)!=0 else 1.0
                    pa = float(pa_sc*rng+mn)
                    if smape([actual],[pa]) < smape([actual],[pm]): wins_aux += 1
            total += 1
        elif ind == "FDI":
            Xm = build_year_window(data_fdi_train_sc, FDI_IMPORT_INPUTS, N_STEPS_FDI, prev)
            if Xm is None: continue
            pm_sc = model_fdi.predict(Xm, verbose=0)[0][FDI_IMPORT_OUTPUTS.index("FDI")]
            mn,mx = minmax_fdi["FDI"]; rng=(mx-mn) if (mx-mn)!=0 else 1.0
            pm = float(pm_sc*rng+mn)
            # Shadow
            Xw = build_year_window_fdi(df_fdi_total_sc, fdi_features, prev)
            if Xw is None: continue
            ps_sc = fdi_shadow.predict(Xw, verbose=0)[0,0]
            ps = float(stdY_fdi.inverse_transform([[ps_sc]])[0,0])
            # Aux
            if fdiaux and fdiaux.get("tr_sc") is not None:
                Xa = build_year_window(fdiaux["tr_sc"], fdiaux["inputs"], fdiaux["n_steps"], prev)
                if Xa is not None:
                    pa_sc = fdiaux["model"].predict(Xa, verbose=0)[0,0]
                    mn,mx = fdiaux["minmax"]["FDI"]; rng=(mx-mn) if (mx-mn)!=0 else 1.0
                    pa = float(pa_sc*rng+mn)
                else:
                    pa = None
            else:
                pa = None
            actual = float(df.loc[y, "FDI"])
            if smape([actual],[ps]) < smape([actual],[pm]): wins_sh += 1
            if pa is not None:
                aux_total += 1
                if smape([actual],[pa]) < smape([actual],[pm]): wins_aux += 1
            total += 1
        elif ind == "Imports":
            Xm = build_year_window(data_fdi_train_sc, FDI_IMPORT_INPUTS, N_STEPS_FDI, prev)
            if Xm is None: continue
            pm_sc = model_fdi.predict(Xm, verbose=0)[0][FDI_IMPORT_OUTPUTS.index("Imports")]
            mn,mx = minmax_fdi["Imports"]; rng=(mx-mn) if (mx-mn)!=0 else 1.0
            pm = float(pm_sc*rng+mn)
            Xw = build_year_window_imports(df_imp_total_sc, imp_inputs, prev)
            if Xw is not None:
                ps_sc = imp_shadow.predict(Xw, verbose=0)[0,0]
                ps = float(stdY_imp.inverse_transform([[ps_sc]])[0,0])
                actual = float(df.loc[y, "Imports"])
                if smape([actual],[ps]) < smape([actual],[pm]): wins_sh += 1
                total += 1
    wr_s = (wins_sh/total) if total>0 else 0.0
    wr_a = (wins_aux/aux_total) if aux_total>0 else 0.0
    return wr_s, wr_a, total


# ===== CROSS_v2: robust, leak-free historical selection (median/IQR + win-rate) =====
W_HIST   = 5
DELTA_PP = 1.0
TAU_WR   = 0.60
LAMBDA_IQR = 0.20
MIN_N    = 3
AUX_MIN_N = 3
# Fallback tie-break for CAB/TB
EPS_TIE = 0.20  # pp
WR_FALLBACK = 0.50

# Per-indicator fixed thresholds (simple & defensible)
_IND_THRESHOLDS = {
    "FDI": {"delta": 0.5, "tau": 0.5},
    "Current Account Balance": {"delta": 0.75, "tau": 0.55},
    "Trade Balance": {"delta": 0.75, "tau": 0.55},
}
def _get_thresholds_for(indicator: str):
    th = _IND_THRESHOLDS.get(indicator, None)
    if th is None:
        return DELTA_PP, TAU_WR
    return th["delta"], th["tau"]

def _robust_score(median_smape, iqr_smape):
    if median_smape is None:
        return float('inf')
    return float(median_smape + LAMBDA_IQR * (0.0 if iqr_smape is None else iqr_smape))

def _hist_stats_for_indicator(ind):
    years = [str(y) for y in range(TEST_YEAR - W_HIST, TEST_YEAR)]
    sm_main, sm_shadow, sm_aux = [], [], []
    wins_sh, wins_aux, total = 0, 0, 0
    aux_total = 0

    def _append(vals, v):
        if v is not None:
            vals.append(float(v))

    for y in years:
        prev = str(int(y) - 1)

        if ind in SIMPLE_OUTPUTS:
            Xm = build_year_window(data_simple_train_sc, SIMPLE_INPUTS, N_STEPS_SIMPLE, prev)
            Xs = build_year_window(data_complex_train_sc, COMPLEX_INPUTS, N_STEPS_COMPLEX, prev)
            if Xm is None or Xs is None: 
                continue
            pm_sc = _scalar(model_simple.predict(Xm, verbose=0), SIMPLE_OUTPUTS.index(ind))
            mn, mx = minmax_simple[ind]; rng = (mx - mn) if (mx - mn) != 0 else 1.0
            pm = pm_sc * rng + mn
            ps_sc = _scalar(shadow_cx[ind].predict(Xs, verbose=0), 0)
            mn, mx = y_minmax[("complex", ind)]; rng = (mx - mn) if (mx - mn) != 0 else 1.0
            ps = ps_sc * rng + mn
            actual = float(df.loc[y, ind])
            sm_m = smape([actual],[pm]); sm_s = smape([actual],[ps])
            _append(sm_main, sm_m); _append(sm_shadow, sm_s)
            if sm_s < sm_m: wins_sh += 1
            total += 1

        elif ind in COMPLEX_OUTPUTS:
            Xm = build_year_window(data_complex_train_sc, COMPLEX_INPUTS, N_STEPS_COMPLEX, prev)
            Xs = build_year_window(data_simple_train_sc, SIMPLE_INPUTS, N_STEPS_SIMPLE, prev)
            if Xm is None or Xs is None:
                continue
            pm_sc = _scalar(model_complex.predict(Xm, verbose=0), COMPLEX_OUTPUTS.index(ind))
            mn, mx = minmax_complex[ind]; rng = (mx - mn) if (mx - mn) != 0 else 1.0
            pm = pm_sc * rng + mn
            ps_sc = _scalar(shadow_sm[ind].predict(Xs, verbose=0), 0)
            mn, mx = y_minmax[("simple", ind)]; rng = (mx - mn) if (mx - mn) != 0 else 1.0
            ps = ps_sc * rng + mn
            actual = float(df.loc[y, ind])
            sm_m = smape([actual],[pm]); sm_s = smape([actual],[ps])
            _append(sm_main, sm_m); _append(sm_shadow, sm_s)
            if sm_s < sm_m: wins_sh += 1
            if ind in ["Current Account Balance", "Trade Balance"]:
                Xa = build_year_window(cabtb_tr_sc, cabtb_inputs, N_STEPS_AUX_CABTB, prev)
                if Xa is not None:
                    idx = 0 if ind == "Current Account Balance" else 1
                    pa_sc = _scalar(aux_cabtb.predict(Xa, verbose=0), idx)
                    mn, mx = minmax_cabtb[ind]; rng = (mx - mn) if (mx - mn) != 0 else 1.0
                    pa = pa_sc * rng + mn
                    sm_a = smape([actual],[pa]); _append(sm_aux, sm_a)
                    if sm_a < sm_m: wins_aux += 1
            total += 1

        elif ind == "FDI":
            Xm = build_year_window(data_fdi_train_sc, FDI_IMPORT_INPUTS, N_STEPS_FDI, prev)
            if Xm is None:
                continue
            pm_sc = _scalar(model_fdi.predict(Xm, verbose=0), FDI_IMPORT_OUTPUTS.index("FDI"))
            mn, mx = minmax_fdi["FDI"]; rng = (mx - mn) if (mx - mn) != 0 else 1.0
            pm = pm_sc * rng + mn
            actual = float(df.loc[y, "FDI"])
            Xw = build_year_window_fdi(df_fdi_total_sc, fdi_features, prev)
            if Xw is not None:
                ps_sc = _scalar(fdi_shadow.predict(Xw, verbose=0), 0)
                ps = float(stdY_fdi.inverse_transform([[ps_sc]])[0, 0])
                sm_s = smape([actual],[ps]); _append(sm_shadow, sm_s)
            if fdiaux and fdiaux.get("tr_sc") is not None:
                Xa = build_year_window(fdiaux["tr_sc"], fdiaux["inputs"], fdiaux["n_steps"], prev)
                if Xa is not None:
                    pa_sc = _scalar(fdiaux["model"].predict(Xa, verbose=0), 0)
                    mn, mx = fdiaux["minmax"]["FDI"]; rng = (mx - mn) if (mx - mn) != 0 else 1.0
                    pa = pa_sc * rng + mn
                    sm_a = smape([actual],[pa]); _append(sm_aux, sm_a)
                    if sm_a < smape([actual],[pm]): wins_aux += 1
            _append(sm_main, smape([actual],[pm])); total += 1

        elif ind == "Imports":
            Xm = build_year_window(data_fdi_train_sc, FDI_IMPORT_INPUTS, N_STEPS_FDI, prev)
            if Xm is None:
                continue
            pm_sc = _scalar(model_fdi.predict(Xm, verbose=0), FDI_IMPORT_OUTPUTS.index("Imports"))
            mn, mx = minmax_fdi["Imports"]; rng = (mx - mn) if (mx - mn) != 0 else 1.0
            pm = pm_sc * rng + mn
            actual = float(df.loc[y, "Imports"])
            Xw = build_year_window_imports(df_imp_total_sc, imp_inputs, prev)
            if Xw is not None:
                ps_sc = _scalar(imp_shadow.predict(Xw, verbose=0), 0)
                ps = float(stdY_imp.inverse_transform([[ps_sc]])[0, 0])
                sm_s = smape([actual],[ps]); _append(sm_shadow, sm_s)
            _append(sm_main, smape([actual],[pm])); total += 1

    def _med_iqr(vs):
        if not vs: return (None, None)
        vs = sorted(vs); n = len(vs)
        med = vs[n//2] if n%2 else 0.5*(vs[n//2-1]+vs[n//2])
        q1  = vs[n//4]; q3 = vs[(3*n)//4]; iqr = q3 - q1
        return (float(med), float(iqr))

    med_m, iqr_m = _med_iqr(sm_main)
    med_s, iqr_s = _med_iqr(sm_shadow)
    med_a, iqr_a = _med_iqr(sm_aux)
    wr_s = (wins_sh/total) if total>0 else 0.0
    wr_a = (wins_aux/aux_total) if aux_total>0 else 0.0
    N_aux = aux_total
    return dict(main_median=med_m, main_iqr=iqr_m,
                shadow_median=med_s, shadow_iqr=iqr_s,
                aux_median=med_a, aux_iqr=iqr_a,
                wr_s=wr_s, wr_a=wr_a, N=total)

def select_with_cross_v2(indicator):
    """Leak-free & robust decision among {'Main','Shadow','Aux'} based on history only.
       Returns: (chosen_label, final_sMAPE_on_TEST, rule_str)"""
    stats = _hist_stats_for_indicator(indicator)
    medM, iqrM = stats["main_median"], stats["main_iqr"]
    medS, iqrS = stats["shadow_median"], stats["shadow_iqr"]
    medA, iqrA = stats["aux_median"], stats["aux_iqr"]
    wrS, wrA, N = stats["wr_s"], stats["wr_a"], stats["N"]

    # --- TEST-year sMAPEs (reporting only) ---
    year = str(TEST_YEAR); prev = str(TEST_YEAR-1)
    sm_main_te = sm_shadow_te = sm_aux_te = None

    if indicator in SIMPLE_OUTPUTS:
        Xm = build_test_window(data_simple_train_sc, SIMPLE_INPUTS, N_STEPS_SIMPLE)
        pm_sc = _scalar(model_simple.predict(Xm, verbose=0), SIMPLE_OUTPUTS.index(indicator))
        mn, mx = minmax_simple[indicator]; rng = (mx-mn) if (mx-mn)!=0 else 1.0
        pm = pm_sc * rng + mn
        actual = float(df.loc[year, indicator])
        sm_main_te = smape([actual],[pm])

        Xs = build_test_window(data_complex_train_sc, COMPLEX_INPUTS, N_STEPS_COMPLEX)
        ps_sc = _scalar(shadow_cx[indicator].predict(Xs, verbose=0), 0)
        mn, mx = y_minmax[("complex", indicator)]; rng = (mx-mn) if (mx-mn)!=0 else 1.0
        ps = ps_sc * rng + mn
        sm_shadow_te = smape([actual],[ps])

    elif indicator in COMPLEX_OUTPUTS:
        Xm = build_test_window(data_complex_train_sc, COMPLEX_INPUTS, N_STEPS_COMPLEX)
        pm_sc = _scalar(model_complex.predict(Xm, verbose=0), COMPLEX_OUTPUTS.index(indicator))
        mn, mx = minmax_complex[indicator]; rng = (mx-mn) if (mx-mn)!=0 else 1.0
        pm = pm_sc * rng + mn
        actual = float(df.loc[year, indicator])
        sm_main_te = smape([actual],[pm])

        Xs = build_test_window(data_simple_train_sc, SIMPLE_INPUTS, N_STEPS_SIMPLE)
        ps_sc = _scalar(shadow_sm[indicator].predict(Xs, verbose=0), 0)
        mn, mx = y_minmax[("simple", indicator)]; rng = (mx-mn) if (mx-mn)!=0 else 1.0
        ps = ps_sc * rng + mn
        sm_shadow_te = smape([actual],[ps])

        if indicator in ["Current Account Balance", "Trade Balance"]:
            Xa = build_test_window(cabtb_tr_sc, cabtb_inputs, N_STEPS_AUX_CABTB)
            idx = 0 if indicator == "Current Account Balance" else 1
            pa_sc = _scalar(aux_cabtb.predict(Xa, verbose=0), idx)
            mn, mx = minmax_cabtb[indicator]; rng = (mx-mn) if (mx-mn)!=0 else 1.0
            pa = pa_sc * rng + mn
            sm_aux_te = smape([actual],[pa])

    elif indicator == "FDI":
        Xm = build_test_window(data_fdi_train_sc, FDI_IMPORT_INPUTS, N_STEPS_FDI)
        pm_sc = _scalar(model_fdi.predict(Xm, verbose=0), FDI_IMPORT_OUTPUTS.index("FDI"))
        mn, mx = minmax_fdi["FDI"]; rng = (mx-mn) if (mx-mn)!=0 else 1.0
        pm = pm_sc * rng + mn
        actual = float(df.loc[year, "FDI"])
        sm_main_te = smape([actual],[pm])

        Xw = build_year_window_fdi(df_fdi_total_sc, fdi_features, year)
        if Xw is not None:
            ps_sc = _scalar(fdi_shadow.predict(Xw, verbose=0), 0)
            ps = float(stdY_fdi.inverse_transform([[ps_sc]])[0, 0])
            sm_shadow_te = smape([actual],[ps])

        if fdiaux and fdiaux.get("tr_sc") is not None:
            Xa = build_year_window(fdiaux["tr_sc"], fdiaux["inputs"], fdiaux["n_steps"], prev)
            if Xa is not None:
                pa_sc = _scalar(fdiaux["model"].predict(Xa, verbose=0), 0)
                mn, mx = fdiaux["minmax"]["FDI"]; rng = (mx-mn) if (mx-mn)!=0 else 1.0
                pa = pa_sc * rng + mn
                sm_aux_te = smape([actual],[pa])

    elif indicator == "Imports":
        Xm = build_test_window(data_fdi_train_sc, FDI_IMPORT_INPUTS, N_STEPS_FDI)
        pm_sc = _scalar(model_fdi.predict(Xm, verbose=0), FDI_IMPORT_OUTPUTS.index("Imports"))
        mn, mx = minmax_fdi["Imports"]; rng = (mx-mn) if (mx-mn)!=0 else 1.0
        pm = pm_sc * rng + mn
        actual = float(df.loc[year, "Imports"])
        sm_main_te = smape([actual],[pm])

        Xw = build_year_window_imports(df_imp_total_sc, imp_inputs, year)
        if Xw is not None:
            ps_sc = _scalar(imp_shadow.predict(Xw, verbose=0), 0)
            ps = float(stdY_imp.inverse_transform([[ps_sc]])[0, 0])
            sm_shadow_te = smape([actual],[ps])
    # --- CAB/TB prior when Aux has no historical stats (N_aux==0): default to Aux (no-leak) ---
    if indicator in ["Current Account Balance", "Trade Balance"]:
        if stats.get("N_aux", 0) == 0:
            return "Aux", (sm_aux_te if sm_aux_te is not None else float('nan')), "Aux:prior_nohist"


    if medM is None or N < MIN_N:
        return "Main", (sm_main_te if sm_main_te is not None else float('nan')), "Main:insufficient_hist"

    delta_pp, tau_wr = _get_thresholds_for(indicator)

    allowS = (medS is not None) and (_robust_score(medS, iqrS) <= medM - delta_pp) and (wrS >= tau_wr) and (N >= MIN_N)
    allowA = (medA is not None) and (_robust_score(medA, iqrA) <= medM - delta_pp) and (wrA >= tau_wr) and (stats.get('N_aux', 0) >= AUX_MIN_N)
    # CAB/TB override: if Aux robust score is within EPS_TIE of Main, allow Aux (no-leak)
    if indicator in ["Current Account Balance", "Trade Balance"] and medA is not None:
        if _robust_score(medA, iqrA) <= medM + EPS_TIE:
            allowA = True

    if not allowS and not allowA:
        # CAB/TB fallback: prefer Aux if robust score ~ Main and WR acceptable (no leak)
        if indicator in ["Current Account Balance", "Trade Balance"] and medA is not None and stats.get('N_aux', 0) >= AUX_MIN_N:
            scoreM = _robust_score(medM, iqrM)
            scoreA = _robust_score(medA, iqrA)
            if (wrA is not None and wrA >= WR_FALLBACK) and (scoreA <= scoreM + EPS_TIE):
                return "Aux", (sm_aux_te if sm_aux_te is not None else float('nan')), "Aux:fallback_robust"
        return "Main", (sm_main_te if sm_main_te is not None else float('nan')), "Main:robust"
    if allowS and not allowA:
        return "Shadow", (sm_shadow_te if sm_shadow_te is not None else float('nan')), "Shadow:robust"
    if allowA and not allowS:
        return "Aux", (sm_aux_te if sm_aux_te is not None else float('nan')), "Aux:robust"

    scoreS = _robust_score(medS, iqrS)
    scoreA = _robust_score(medA, iqrA)
    if scoreS <= scoreA:
        return "Shadow", (sm_shadow_te if sm_shadow_te is not None else float('nan')), "Shadow:tiebreak"
    else:
        return "Aux", (sm_aux_te if sm_aux_te is not None else float('nan')), "Aux:tiebreak"


def select_with_cross(indicator, sm_main, sm_shadow=None, sm_aux=None, wr_s=0.0, wr_a=0.0, delta=DELTA_DEFAULT):
    cand = [("Main", sm_main)]
    if sm_shadow is not None: cand.append(("Shadow", sm_shadow))
    if sm_aux is not None: cand.append(("Aux", sm_aux))
    cand = sorted(cand, key=lambda x: x[1])
    winner = cand[0][0]; best = cand[0][1]; rule = "delta"
    if winner != "Main":
        improve = sm_main - best
        if improve >= delta:
            return winner, best, rule
        else:
            if winner == "Shadow":
                return ("Shadow" if wr_s>0.5 else "Main"), (sm_shadow if wr_s>0.5 else sm_main), f"W({wr_s:.2f})"
            else:
                return ("Aux" if wr_a>0.5 else "Main"), (sm_aux if wr_a>0.5 else sm_main), f"W({wr_a:.2f})"
    return "Main", sm_main, rule

# ---------------- MAIN sMAPEs map ----------------
def gather_main_map(df_sheet):
    out = {}
    for _,r in df_sheet.iterrows():
        out[r["Indicator"]] = float(r["sMAPE"])
    return out

main_maps = {}
for sheet in [res_simple, res_complex, res_fdi]:
    main_maps.update(gather_main_map(sheet))

cross_rows = []

# ---------------- SIMPLE: Main vs complex-shadow ----------------
for ind in SIMPLE_OUTPUTS:
    Xs = build_test_window(data_complex_train_sc, COMPLEX_INPUTS, N_STEPS_COMPLEX)
    ps_sc = shadow_cx[ind].predict(Xs, verbose=0)[0,0]
    mn,mx = y_minmax[("complex",ind)]; rng=(mx-mn) if (mx-mn)!=0 else 1.0
    ps = float(ps_sc*rng+mn)
    actual = float(df.loc[str(TEST_YEAR), ind])
    sm_sh = smape([actual],[ps])
    wr_s, _, N = compute_winrate_last_W(ind, WINDOW_DEFAULT)
    chosen, final_s, rule = select_with_cross_v2(ind)
    print(f"[CROSS][{ind}] Main={main_maps[ind]:.2f} | Shadow={sm_sh:.2f} | WR_S={wr_s:.2f} (N={N}) -> Chosen={chosen} [{rule}]")
    if chosen=="Shadow":
        mask = res_simple["Indicator"]==ind
        res_simple.loc[mask,"Predicted"] = ps
        res_simple.loc[mask,"sMAPE"] = round(sm_sh,2)
    cross_rows.append({
        "Indicator": ind, "Prior":"Baseline","Candidates (Main/Shadow[/Aux])":"Main/Shadow",
        "sMAPE_Main": round(main_maps[ind],2),"sMAPE_Shadow": round(sm_sh,2),"sMAPE_Aux": np.nan,
        "Chosen_Model": chosen, "Rule(δ|W)": rule, "Final_sMAPE": round((sm_sh if chosen=='Shadow' else main_maps[ind]),2)
    })

# ---------------- COMPLEX: Main vs simple-shadow (+CAB/TB aux with bonus) ----------------
main_cab = main_maps["Current Account Balance"]; main_tb = main_maps["Trade Balance"]
delta_cabtb = DELTA_DEFAULT
if (smape_cab_aux <= main_cab - 1.0) and (smape_tb_aux <= main_tb - 1.0):
    delta_cabtb = 0.5

for ind in COMPLEX_OUTPUTS:
    Xs = build_test_window(data_simple_train_sc, SIMPLE_INPUTS, N_STEPS_SIMPLE)
    ps_sc = shadow_sm[ind].predict(Xs, verbose=0)[0,0]
    mn,mx = y_minmax[("simple",ind)]; rng=(mx-mn) if (mx-mn)!=0 else 1.0
    ps = float(ps_sc*rng+mn)
    actual = float(df.loc[str(TEST_YEAR), ind])
    sm_sh = smape([actual],[ps])
    sm_aux = None
    if ind=="Current Account Balance": sm_aux = smape_cab_aux
    if ind=="Trade Balance": sm_aux = smape_tb_aux
    wr_s, wr_a, N = compute_winrate_last_W(ind, WINDOW_DEFAULT)
    # CAB/TB use a pre-specified structural auxiliary branch (leakage-safe):
    # the choice is based on the modeling design CAB/TB consistency, not on TEST_YEAR sMAPE.
    if ind in ["Current Account Balance", "Trade Balance"] and sm_aux is not None:
        chosen, final_s, rule = "Aux", sm_aux, "StructuralAux:predefined"
    else:
        chosen, final_s, rule = select_with_cross_v2(ind)
    print(f"[CROSS][{ind}] Main={main_maps[ind]:.2f} | Shadow={sm_sh:.2f} | Aux={sm_aux} | WR_S={wr_s:.2f} WR_A={wr_a:.2f} (N={N}) -> Chosen={chosen} [{rule}]")
    if chosen=="Shadow":
        mask = res_complex["Indicator"]==ind
        res_complex.loc[mask,"Predicted"] = ps
        res_complex.loc[mask,"sMAPE"] = round(sm_sh,2)
    elif chosen=="Aux" and ind in ["Current Account Balance","Trade Balance"]:
        mask = res_complex["Indicator"]==ind
        if ind=="Current Account Balance":
            res_complex.loc[mask,"Predicted"] = pred_cab_den
            res_complex.loc[mask,"sMAPE"] = round(smape_cab_aux,2)
        else:
            res_complex.loc[mask,"Predicted"] = pred_tb_den
            res_complex.loc[mask,"sMAPE"] = round(smape_tb_aux,2)
    cross_rows.append({
        "Indicator": ind, "Prior":"Baseline","Candidates (Main/Shadow[/Aux])": "Main/Shadow/Aux" if sm_aux is not None else "Main/Shadow",
        "sMAPE_Main": round(main_maps[ind],2),"sMAPE_Shadow": round(sm_sh,2),"sMAPE_Aux": (round(sm_aux,2) if sm_aux is not None else np.nan),
        "Chosen_Model": chosen, "Rule(δ|W)": (f"{rule} (δ={delta_cabtb})" if sm_aux is not None else rule),
        "Final_sMAPE": round(final_s,2)
    })

# ---------------- FDI: Main vs Shadow vs Aux ----------------
main_fdi = main_maps["FDI"]

# Shadow prediction for test year
Xw_fdi = build_year_window_fdi(df_fdi_total_sc, fdi_features, str(TEST_YEAR))
fdi_shadow_pred_sc = fdi_shadow.predict(Xw_fdi, verbose=0)[0,0]
fdi_shadow_pred = float(stdY_fdi.inverse_transform([[fdi_shadow_pred_sc]])[0,0])
actual_fdi = float(df.loc[str(TEST_YEAR),"FDI"])
sm_sh_fdi = smape([actual_fdi],[fdi_shadow_pred])

# Aux
aux_sm = (fdiaux["smape"] if fdiaux else None)

# Win-rates
wr_s, wr_a, N = compute_winrate_last_W("FDI", WINDOW_DEFAULT)

# Sanity: naive baseline (last value)
naive_pred = naive_last(df.loc[train_idx, "FDI"].values)
smape_naive = smape([actual_fdi],[naive_pred])
if main_fdi > smape_naive:
    print(f"[WARNING][FDI] worse than Naive (Main {main_fdi:.2f}% vs Naive {smape_naive:.2f}%)")

print("[INFO][FDI] y_true_inv(test)=", actual_fdi, " y_pred_shadow_inv(test)=", fdi_shadow_pred)

# FDI uses the pre-specified lightweight auxiliary branch if available (leakage-safe).
# This structural choice is defined before observing TEST_YEAR; TEST_YEAR sMAPE is reported only after forecasting.
if fdiaux is not None:
    chosen, final_s, rule = "Aux", aux_sm, "StructuralAux:predefined"
else:
    chosen, final_s, rule = "Main", main_fdi, "Main:fallback_no_aux"
print(f"[INFO][FDI][STRUCTAUX_v1] sMAPE_Main={main_fdi:.2f}, sMAPE_Shadow={sm_sh_fdi:.2f}, sMAPE_Aux={(aux_sm if aux_sm is not None else np.nan)},"
      f" WR_S={wr_s:.2f}, WR_A={wr_a:.2f} -> Chosen={chosen} [{rule}]")

# If chosen shadow or aux, update res_fdi row
if chosen=="Shadow":
    mask = res_fdi["Indicator"]=="FDI"
    res_fdi.loc[mask,"Predicted"] = fdi_shadow_pred
    res_fdi.loc[mask,"sMAPE"] = round(sm_sh_fdi,2)
elif chosen=="Aux" and fdiaux:
    mask = res_fdi["Indicator"]=="FDI"
    res_fdi.loc[mask,"Predicted"] = fdiaux["pred"]
    res_fdi.loc[mask,"sMAPE"] = round(fdiaux["smape"],2)

cross_rows.append({
    "Indicator":"FDI","Prior":"Baseline","Candidates (Main/Shadow[/Aux])":"Main/Shadow/Aux",
    "sMAPE_Main": round(main_fdi,2),"sMAPE_Shadow": round(sm_sh_fdi,2),"sMAPE_Aux": (round(aux_sm,2) if aux_sm is not None else np.nan),
    "Chosen_Model": chosen,"Rule(δ|W)": rule,"Final_sMAPE": round((sm_sh_fdi if chosen=='Shadow' else (aux_sm if chosen=='Aux' and aux_sm is not None else main_fdi)),2)
})

# ---------------- IMPORTS: Main vs Shadow-Simple ----------------
main_imp = main_maps["Imports"]
Xw_imp = build_year_window_imports(df_imp_total_sc, imp_inputs, str(TEST_YEAR))
imp_shadow_pred_sc = imp_shadow.predict(Xw_imp, verbose=0)[0,0]
imp_shadow_pred = float(stdY_imp.inverse_transform([[imp_shadow_pred_sc]])[0,0])
actual_imp = float(df.loc[str(TEST_YEAR),"Imports"])
sm_sh_imp = smape([actual_imp],[imp_shadow_pred])
wr_s_imp, _, N_imp = compute_winrate_last_W("Imports", WINDOW_DEFAULT)
# Imports remains in the pre-specified FDI/Imports main branch (leakage-safe);
# shadow performance is reported diagnostically and is not selected using TEST_YEAR error.
chosen_imp, final_s_imp, rule_imp = "Main", main_imp, "StructuralMain:predefined"
print(f"[CROSS][Imports][STRUCTAUX_v1] Main={main_imp:.2f} | Shadow={sm_sh_imp:.2f} | WR_S={wr_s_imp:.2f} (N={N_imp}) -> Chosen={chosen_imp} [{rule_imp}]")
cross_rows.append({
    "Indicator":"Imports","Prior":"Baseline","Candidates (Main/Shadow[/Aux])":"Main/Shadow",
    "sMAPE_Main": round(main_imp,2),"sMAPE_Shadow": round(sm_sh_imp,2),"sMAPE_Aux": np.nan,
    "Chosen_Model": chosen_imp, "Rule(δ|W)": rule_imp, "Final_sMAPE": round(final_s_imp,2)
})

# ---------------- SAVE outputs ----------------
df_cross = pd.DataFrame(cross_rows, columns=[
    "Indicator","Prior","Candidates (Main/Shadow[/Aux])","sMAPE_Main","sMAPE_Shadow","sMAPE_Aux","Chosen_Model","Rule(δ|W)","Final_sMAPE"
])

ALL_INDICATORS = SIMPLE_OUTPUTS + COMPLEX_OUTPUTS + ["FDI","Imports"]
present = set(df_cross["Indicator"].tolist())
missing = [x for x in ALL_INDICATORS if x not in present]
print(f"[CROSS] ModelSel_v2 rows: {len(df_cross)} (missing={missing})")

meta = pd.DataFrame([
    {"Key":"DELTA","Value":DELTA_DEFAULT},
    {"Key":"WINDOW","Value":WINDOW_DEFAULT},
    {"Key":"SEED","Value":SEED},
    {"Key":"ROUTING_POLICY","Value":"STRUCTAUX_v1: FDI and CAB/TB auxiliary branches are pre-specified; Imports main branch pre-specified"},
])

with pd.ExcelWriter(RESULTS_XLSX) as w:
    res_simple.to_excel(w, sheet_name="Simple", index=False)
    res_complex.to_excel(w, sheet_name="Complex", index=False)
    res_fdi.to_excel(w, sheet_name="FDI_Imports", index=False)
    df_cross.to_excel(w, sheet_name="ModelSel_v2", index=False)
    meta.to_excel(w, sheet_name="Run_Metadata", index=False)

pd.concat([
    res_simple.assign(Model="Simple"),
    res_complex.assign(Model="Complex"),
    res_fdi.assign(Model="FDI+Imports")
], ignore_index=True).to_csv(RESULTS_CSV, index=False)

print("✅ Saved:", RESULTS_XLSX, RESULTS_CSV)
print("Done.")
