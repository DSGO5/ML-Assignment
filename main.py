import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import optuna
import time
import warnings
from optuna.samplers import TPESampler
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.model_selection import KFold, cross_val_predict, cross_val_score
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_percentage_error, r2_score, make_scorer
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from joblib import Parallel, delayed

# Reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Load Data

train = pd.read_csv('train.csv')
test  = pd.read_csv('test.csv')

print(f"Train shape: {train.shape}")
print(f"Test shape:  {test.shape}")
train.head()


# Drop rows where target is missing 
before = len(train)
train = train.dropna(subset=['Target Pressure (bar)'])
print(f"Dropped {before - len(train)} rows with missing Target Pressure. Remaining: {len(train)}")

#  Remove duplicates 
before = len(train)
train = train.drop_duplicates()
print(f"Dropped {before - len(train)} duplicate rows. Remaining: {len(train)}")


# Normalise Status column 
STATUS_MAP = {
    'Subcooled':    'Subcooled',
    'subcooled':    'Subcooled',
    'Subcool':      'Subcooled',
    'Subcoled':     'Subcooled',
    'Superheated':  'Superheated',
    'superheated':  'Superheated',
    'Superheat':    'Superheated',
    'Saperheated':  'Superheated',
}
train['Status'] = train['Status'].map(STATUS_MAP)
test['Status'] = test['Status'].map(STATUS_MAP)

print("Status value counts after normalisation:")
print(train['Status'].value_counts(dropna=False))


# Remove corrupted Tank Failure Pressure rows 
TFP_THRESHOLD = 100  # bar — above any realistic value
before = len(train)
train = train[train['Tank Failure Pressure (bar)'] <= TFP_THRESHOLD]
print(f"Dropped {before - len(train)} rows with TFP > {TFP_THRESHOLD} bar. Remaining: {len(train)}")

# Clip BLEVE Height negatives to 0 
neg_bleve_train = (train['BLEVE Height (m)'] < 0).sum()
neg_bleve_test  = (test['BLEVE Height (m)'] < 0).sum()
train['BLEVE Height (m)'] = train['BLEVE Height (m)'].clip(lower=0)
test['BLEVE Height (m)']  = test['BLEVE Height (m)'].clip(lower=0)
print(f"Clipped {neg_bleve_train} train rows and {neg_bleve_test} test rows for BLEVE Height.")

# Missing Value Imputation
# Only 2 substances appear in the data (butane and propane). If we know any one
# of their three property columns, the other two can be looked up exactly.

SUBSTANCE_LOOKUP = {
    # Liquid Critical Pressure -> (Boiling Temp, Critical Temp)
    37.9: (-1.0,  152.0),   # butane
    42.5: (-42.0,  96.7),   # propane
}
TBOIL_TO_LCP  = {v[0]: k for k, v in SUBSTANCE_LOOKUP.items()}
TCRIT_TO_LCP  = {v[1]: k for k, v in SUBSTANCE_LOOKUP.items()}

LCP_COL  = 'Liquid Critical Pressure (bar)'
LBT_COL  = 'Liquid Boiling Temperature (K)'
LCT_COL  = 'Liquid Critical Temperature (K)'

def impute_substance_cols(df):
    df = df.copy()
    for idx, row in df.iterrows():
        lcp = row[LCP_COL]
        lbt = row[LBT_COL]
        lct = row[LCT_COL]
        if pd.notna(lcp) and lcp in SUBSTANCE_LOOKUP:
            df.at[idx, LBT_COL] = SUBSTANCE_LOOKUP[lcp][0]
            df.at[idx, LCT_COL] = SUBSTANCE_LOOKUP[lcp][1]
        elif pd.notna(lbt) and lbt in TBOIL_TO_LCP:
            ref_lcp = TBOIL_TO_LCP[lbt]
            df.at[idx, LCP_COL] = ref_lcp
            df.at[idx, LCT_COL] = SUBSTANCE_LOOKUP[ref_lcp][1]
        elif pd.notna(lct) and lct in TCRIT_TO_LCP:
            ref_lcp = TCRIT_TO_LCP[lct]
            df.at[idx, LCP_COL] = ref_lcp
            df.at[idx, LBT_COL] = SUBSTANCE_LOOKUP[ref_lcp][0]
    return df

train = impute_substance_cols(train)
test  = impute_substance_cols(test)

print("Substance column NaNs after imputation:")
print(train[[LCP_COL, LBT_COL, LCT_COL]].isnull().sum())

# Impute Status NaN using mode 
status_mode = train['Status'].mode()[0]
train['Status'] = train['Status'].fillna(status_mode)
print(f"Status NaN rows filled with mode: '{status_mode}'")

# Median imputation for remaining numeric columns (fit on train only)
exclude_cols = ['ID', 'Status', 'Target Pressure (bar)']
numeric_cols = [c for c in train.select_dtypes(include=np.number).columns
                if c not in exclude_cols]

train_medians = train[numeric_cols].median()

train[numeric_cols] = train[numeric_cols].fillna(train_medians)
test[numeric_cols]  = test[numeric_cols].fillna(train_medians)

print("Remaining NaNs in train after imputation:")
print(train.isnull().sum()[train.isnull().sum() > 0])

# Binary encode Status 
train['Status'] = train['Status'].map({'Subcooled': 0, 'Superheated': 1}).astype(int)
test['Status']  = test['Status'].map({'Subcooled': 0, 'Superheated': 1}).astype(int)
print("Status encoded: Subcooled=0, Superheated=1")

# One-hot encode Sensor Position Side 
train['Sensor Position Side'] = train['Sensor Position Side'].astype(int)
test['Sensor Position Side']  = test['Sensor Position Side'].astype(int)

for side in range(1, 6):
    col = f'Side_{side}'
    train[col] = (train['Sensor Position Side'] == side).astype(int)
    test[col]  = (test['Sensor Position Side'] == side).astype(int)

train = train.drop(columns=['Sensor Position Side'])
test  = test.drop(columns=['Sensor Position Side'])
print("Sensor Position Side one-hot encoded into Side_1 … Side_5.")


# Feature Engineering
def add_engineered_features(df):
    df = df.copy()

    # Tank geometry
    df['Tank_Aspect_Ratio'] = df['Tank Width (m)'] / df['Tank Length (m)']
    df['Tank_Volume']       = df['Tank Width (m)'] * df['Tank Length (m)'] * df['Tank Height (m)']
    df['Liquid_Volume']     = df['Liquid Ratio (%)'] * df['Tank_Volume']
    df['Vapour_Liquid_Temp_Diff'] = df['Vapour Temperature (K)'] - df['Liquid Temperature (K)']

    # Distance from the explosion to the sensor — the most important driver
    # of pressure since blast waves drop off with distance.
    df['Sensor_Distance_BLEVE'] = np.sqrt(
        df['Sensor Position x']**2 +
        df['Sensor Position y']**2 +
        df['Sensor Position z']**2
    )

    # Rough proxy for total explosion energy
    df['Explosion_Energy'] = df['Tank Failure Pressure (bar)'] * df['Tank_Volume']

    # How high the sensor sits relative to the explosion
    df['Sensor_BLEVE_Height_Diff'] = df['Sensor Position z'] - df['BLEVE Height (m)']

    # Bigger obstacle / closer sensor -> more of the sensor's view is blocked
    df['Obstacle_Solid_Angle'] = (
        df['Obstacle Width (m)'] * df['Obstacle Height (m)']
    ) / (df['Sensor_Distance_BLEVE']**2 + 1e-8)

    # Energy reaching the sensor per unit area (inverse-square law)
    df['Energy_Density_at_Sensor'] = df['Explosion_Energy'] / (df['Sensor_Distance_BLEVE']**2 + 1e-8)

    # Log distances make it easier for tree models to split on small distances
    df['Log_Sensor_Distance']   = np.log1p(df['Sensor_Distance_BLEVE'])
    df['Log_Obstacle_Distance'] = np.log1p(df['Obstacle Distance to BLEVE (m)'])

    # Vapour column height relative to sensor distance
    df['Vapour_Height_Distance_Ratio'] = (
        df['Vapour Height (m)'] / (df['Sensor_Distance_BLEVE'] + 1e-8)
    )

    # Cube-root scaled distance — standard scaling for blast pressure that
    # normalises distance by the cube-root of explosion energy.
    df['Scaled_Distance'] = (
        df['Sensor_Distance_BLEVE'] / (df['Explosion_Energy'] ** (1/3) + 1e-8)
    )

    # Same scaling but using tank volume instead of energy as the length scale.
    df['Volume_Scaled_Distance'] = (
        df['Sensor_Distance_BLEVE'] / (df['Tank_Volume'] ** (1/3) + 1e-8)
    )

    return df

train = add_engineered_features(train)
test  = add_engineered_features(test)

new_features = ['Tank_Aspect_Ratio', 'Tank_Volume', 'Liquid_Volume', 'Vapour_Liquid_Temp_Diff']
print(f"Added {len(new_features)} engineered features: {new_features}")
print(train[new_features].describe().round(3))


# Drop Redundant Columns

DROP_COLS = ['ID', LBT_COL, LCT_COL]
train = train.drop(columns=DROP_COLS)
test  = test.drop(columns=DROP_COLS)
print(f"Dropped columns: {DROP_COLS}")
print(f"Final feature count: {train.shape[1] - 1}")  # minus target

# Prepare Feature Matrix and Target
TARGET = 'Target Pressure (bar)'

X_train = train.drop(columns=[TARGET])
y_train = train[TARGET]
X_test  = test.copy()

# Ensure column alignment
assert list(X_train.columns) == list(X_test.columns), "Column mismatch between train and test!"

print(f"X_train: {X_train.shape}  |  y_train: {y_train.shape}")
print(f"X_test:  {X_test.shape}")
print(f"\nFeature list:\n{X_train.columns.tolist()}")

# Feature Scaling

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# Convert back to DataFrames for readability
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
X_test_scaled  = pd.DataFrame(X_test_scaled,  columns=X_test.columns,  index=X_test.index)

print("Scaling complete.")
print(f"X_train_scaled mean (should be ~0): {X_train_scaled.mean().abs().mean():.6f}")
print(f"X_train_scaled std  (should be ~1): {X_train_scaled.std().mean():.6f}")

# Visualisations

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Target distribution
axes[0].hist(y_train, bins=60, edgecolor='k', color='steelblue')
axes[0].set_title('Target Pressure Distribution')
axes[0].set_xlabel('Target Pressure (bar)')
axes[0].set_ylabel('Count')

# Target by Status
for label, val in [('Subcooled', 0), ('Superheated', 1)]:
    axes[1].hist(y_train[X_train['Status'] == val], bins=40, alpha=0.6, label=label)
axes[1].set_title('Target Pressure by Status')
axes[1].set_xlabel('Target Pressure (bar)')
axes[1].legend()

# Obstacle distance vs target
axes[2].scatter(X_train['Obstacle Distance to BLEVE (m)'], y_train,
                alpha=0.1, s=5, color='tomato')
axes[2].set_title('Obstacle Distance vs Target Pressure')
axes[2].set_xlabel('Obstacle Distance to BLEVE (m)')
axes[2].set_ylabel('Target Pressure (bar)')

plt.tight_layout()
plt.savefig('eda_plots.png', dpi=120)
plt.show()
print("EDA plots saved to eda_plots.png")

print("\n=== Preprocessing complete ===")
print(f"X_train (unscaled): {X_train.shape}")
print(f"X_train (scaled):   {X_train_scaled.shape}")
print(f"X_test  (unscaled): {X_test.shape}")
print(f"X_test  (scaled):   {X_test_scaled.shape}")
print(f"y_train range:      {y_train.min():.4f} – {y_train.max():.4f} bar")


# =============================================================================
# MODEL DEVELOPMENT
# =============================================================================

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Single 5-fold split used inside Optuna objectives (kept fast)
cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# Multiple 5-fold splits used to generate out-of-fold predictions.
# Averaging OOF preds across several shuffles makes the stacking
# meta-learner's training signal less noisy.
CV_SPLITS = [
    KFold(n_splits=5, shuffle=True, random_state=42),
    KFold(n_splits=5, shuffle=True, random_state=123),
    KFold(n_splits=5, shuffle=True, random_state=456),
    KFold(n_splits=5, shuffle=True, random_state=789),
    KFold(n_splits=5, shuffle=True, random_state=1001),
]

# Train each model with several random seeds and average — reduces
# variance from random initialisation.
ENSEMBLE_SEEDS = [42, 123, 456, 789, 1001, 2024, 3141]

# Quantile-transform the target to a normal distribution. This makes the
# heavy-tailed pressure values easier for models to fit.
qt = QuantileTransformer(output_distribution='normal',
                         n_quantiles=min(1000, len(y_train)),
                         random_state=RANDOM_STATE)
y_qt = qt.fit_transform(y_train.values.reshape(-1, 1)).ravel()


def inverse_qt(y_pred):
    """Convert predictions from quantile-transformed space back to bar."""
    y_orig = qt.inverse_transform(np.array(y_pred).reshape(-1, 1)).ravel()
    return np.clip(y_orig, 0, None)


def mape_in_original_scale(y_true_qt, y_pred_qt):
    """MAPE computed after inverse-transforming back to bar."""
    return mean_absolute_percentage_error(inverse_qt(y_true_qt), inverse_qt(y_pred_qt))


mape_scorer = make_scorer(mape_in_original_scale, greater_is_better=False)


def average_predictions(models, X):
    """Average predictions from a list of models (in original scale)."""
    return np.mean([inverse_qt(m.predict(X)) for m in models], axis=0)


def evaluate_model(name, build_model, X_fit, y_qt, y_orig,
                   n_jobs_cv=-1, seeds=None, parallel_seeds=False):
    """Train one model per seed, generate OOF predictions, report metrics."""
    seeds = seeds if seeds is not None else ENSEMBLE_SEEDS

    def fit_seed(seed):
        model = build_model(seed)
        model.fit(X_fit, y_qt)
        train_pred = inverse_qt(model.predict(X_fit))
        # Average OOF preds across the repeated CV splits
        oof_qts = [
            cross_val_predict(model, X_fit, y_qt, cv=cvs, n_jobs=n_jobs_cv)
            for cvs in CV_SPLITS
        ]
        oof_pred = inverse_qt(np.mean(oof_qts, axis=0))
        return train_pred, oof_pred, model

    t0 = time.time()
    if parallel_seeds:
        results = Parallel(n_jobs=len(seeds), prefer='threads')(
            delayed(fit_seed)(seed) for seed in seeds
        )
    else:
        results = [fit_seed(seed) for seed in seeds]

    train_preds   = [r[0] for r in results]
    oof_preds     = [r[1] for r in results]
    fitted_models = [r[2] for r in results]
    elapsed = time.time() - t0

    train_pred = np.mean(train_preds, axis=0)
    oof_pred   = np.mean(oof_preds,   axis=0)

    train_mape = mean_absolute_percentage_error(y_orig, train_pred)
    train_r2   = r2_score(y_orig, train_pred)
    cv_mape    = mean_absolute_percentage_error(y_orig, oof_pred)
    cv_r2      = r2_score(y_orig, oof_pred)

    print(f"\n{'─'*52}")
    print(f"  {name}  (seed avg × {len(seeds)})")
    print(f"{'─'*52}")
    print(f"  Train  — MAPE: {train_mape:.4f}  |  R²: {train_r2:.4f}")
    print(f"  CV(5)  — MAPE: {cv_mape:.4f}  |  R²: {cv_r2:.4f}")
    print(f"  Total fit time: {elapsed:.1f}s")

    return {
        'models':     fitted_models,
        'train_mape': train_mape,
        'train_r2':   train_r2,
        'cv_mape':    cv_mape,
        'cv_r2':      cv_r2,
        'oof_pred':   oof_pred,
    }


# =============================================================================
# Model 1 — XGBoost
# Optuna's TPE sampler picks hyperparameter combinations using Bayesian
# optimisation, which converges faster than random search.
# =============================================================================

print("\n\n=== 1/5  XGBoost — Optuna TPE (100 trials, 5-fold CV) ===")

def xgb_objective(trial):
    params = {
        'n_estimators':     trial.suggest_int('n_estimators', 400, 2500, step=100),
        'max_depth':        trial.suggest_int('max_depth', 3, 10),
        'learning_rate':    trial.suggest_float('learning_rate', 0.005, 0.3, log=True),
        'subsample':        trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 15),
        'reg_alpha':        trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
        'reg_lambda':       trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
        'gamma':            trial.suggest_float('gamma', 0.0, 1.0),
    }
    model = XGBRegressor(tree_method='hist', n_jobs=-1, random_state=RANDOM_STATE, verbosity=0, **params)
    scores = cross_val_score(model, X_train, y_qt, cv=cv, scoring=mape_scorer, n_jobs=1)
    return -scores.mean()

t0 = time.time()
xgb_study = optuna.create_study(direction='minimize', sampler=TPESampler(seed=RANDOM_STATE))
xgb_study.optimize(xgb_objective, n_trials=100, show_progress_bar=True)
print(f"XGBoost done in {time.time()-t0:.0f}s  |  best CV MAPE: {xgb_study.best_value:.4f}")
print(f"Best params: {xgb_study.best_params}")

xgb_results = evaluate_model(
    'XGBoost',
    lambda seed: XGBRegressor(tree_method='hist', n_jobs=-1, random_state=seed, verbosity=0, **xgb_study.best_params),
    X_train, y_qt, y_train, n_jobs_cv=1
)


# =============================================================================
# Model 2 — LightGBM
# =============================================================================

print("\n\n=== 2/5  LightGBM — Optuna TPE (100 trials, 5-fold CV) ===")

def lgb_objective(trial):
    params = {
        'n_estimators':      trial.suggest_int('n_estimators', 400, 2500, step=100),
        'max_depth':         trial.suggest_int('max_depth', -1, 12),
        'learning_rate':     trial.suggest_float('learning_rate', 0.005, 0.3, log=True),
        'num_leaves':        trial.suggest_int('num_leaves', 20, 300),
        'subsample':         trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree':  trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'reg_alpha':         trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
        'reg_lambda':        trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
    }
    model = LGBMRegressor(n_jobs=-1, random_state=RANDOM_STATE, verbose=-1, **params)
    scores = cross_val_score(model, X_train, y_qt, cv=cv, scoring=mape_scorer, n_jobs=1)
    return -scores.mean()

t0 = time.time()
lgb_study = optuna.create_study(direction='minimize', sampler=TPESampler(seed=RANDOM_STATE))
lgb_study.optimize(lgb_objective, n_trials=100, show_progress_bar=True)
print(f"LightGBM done in {time.time()-t0:.0f}s  |  best CV MAPE: {lgb_study.best_value:.4f}")
print(f"Best params: {lgb_study.best_params}")

lgb_results = evaluate_model(
    'LightGBM',
    lambda seed: LGBMRegressor(n_jobs=-1, random_state=seed, verbose=-1, **lgb_study.best_params),
    X_train, y_qt, y_train, n_jobs_cv=1
)


# =============================================================================
# Model 3 — CatBoost
# Third gradient boosted tree model. CatBoost grows trees differently
# from XGBoost and LightGBM, which gives the ensemble a bit more diversity.
# =============================================================================

print("\n\n=== 3/5  CatBoost — Optuna TPE (100 trials, 5-fold CV) ===")

def cat_objective(trial):
    params = {
        'iterations':       trial.suggest_int('iterations', 400, 2500, step=100),
        'depth':            trial.suggest_int('depth', 4, 10),
        'learning_rate':    trial.suggest_float('learning_rate', 0.005, 0.3, log=True),
        'l2_leaf_reg':      trial.suggest_float('l2_leaf_reg', 1e-3, 10.0, log=True),
        'subsample':        trial.suggest_float('subsample', 0.5, 1.0),
        'random_strength':  trial.suggest_float('random_strength', 1e-3, 10.0, log=True),
    }
    model = CatBoostRegressor(bootstrap_type='Bernoulli', thread_count=-1,
                              random_seed=RANDOM_STATE, verbose=0, **params)
    scores = cross_val_score(model, X_train, y_qt, cv=cv, scoring=mape_scorer, n_jobs=1)
    return -scores.mean()

t0 = time.time()
cat_study = optuna.create_study(direction='minimize', sampler=TPESampler(seed=RANDOM_STATE))
cat_study.optimize(cat_objective, n_trials=100, show_progress_bar=True)
print(f"CatBoost done in {time.time()-t0:.0f}s  |  best CV MAPE: {cat_study.best_value:.4f}")
print(f"Best params: {cat_study.best_params}")

cat_results = evaluate_model(
    'CatBoost',
    lambda seed: CatBoostRegressor(bootstrap_type='Bernoulli', thread_count=-1,
                                   random_seed=seed, verbose=0, **cat_study.best_params),
    X_train, y_qt, y_train, n_jobs_cv=1
)


# =============================================================================
# Model 4 — Support Vector Regression (SVR)
# =============================================================================

print("\n\n=== 4/5  SVR — Optuna TPE (50 trials, 5-fold CV) ===")

def svr_objective(trial):
    C          = trial.suggest_float('C', 0.1, 2000.0, log=True)
    epsilon    = trial.suggest_float('epsilon', 1e-4, 0.5, log=True)
    gamma_type = trial.suggest_categorical('gamma_type', ['scale', 'auto', 'numeric'])
    gamma      = trial.suggest_float('gamma_val', 1e-5, 1.0, log=True) \
                 if gamma_type == 'numeric' else gamma_type
    model  = SVR(kernel='rbf', C=C, epsilon=epsilon, gamma=gamma, cache_size=1000)
    scores = cross_val_score(model, X_train_scaled, y_qt, cv=cv, scoring=mape_scorer, n_jobs=-1)
    return -scores.mean()

t0 = time.time()
svr_study = optuna.create_study(direction='minimize', sampler=TPESampler(seed=RANDOM_STATE))
svr_study.optimize(svr_objective, n_trials=50, show_progress_bar=True)
print(f"SVR done in {time.time()-t0:.0f}s  |  best CV MAPE: {svr_study.best_value:.4f}")

# Resolve the conditional gamma parameter back into a single value
svr_params = svr_study.best_params
gamma_type = svr_params['gamma_type']
gamma_val  = svr_params.get('gamma_val', gamma_type) if gamma_type == 'numeric' else gamma_type
svr_best   = {'C': svr_params['C'], 'epsilon': svr_params['epsilon'], 'gamma': gamma_val}
print(f"Best params: {svr_best}")

svr_results = evaluate_model(
    'SVR',
    lambda seed: SVR(kernel='rbf', cache_size=1000, **svr_best),
    X_train_scaled, y_qt, y_train, n_jobs_cv=-1
)


# =============================================================================
# Model 5 — MLP Neural Network
# Architecture is capped at 3 hidden layers and 512 units per layer to keep
# each Optuna trial fast and to avoid overfitting on this dataset.
# =============================================================================

print("\n\n=== 5/5  MLP Neural Network — Optuna TPE (50 trials, 5-fold CV) ===")

def mlp_objective(trial):
    n_layers = trial.suggest_int('n_layers', 1, 3)
    layers   = tuple(
        trial.suggest_categorical(f'n_units_{i}', [64, 128, 256, 512])
        for i in range(n_layers)
    )
    params = {
        'hidden_layer_sizes': layers,
        'activation':         trial.suggest_categorical('activation', ['relu', 'tanh']),
        'alpha':              trial.suggest_float('alpha', 1e-6, 0.1, log=True),
        'learning_rate_init': trial.suggest_float('learning_rate_init', 1e-4, 1e-2, log=True),
        'batch_size':         trial.suggest_categorical('batch_size', [128, 256, 512]),
    }
    model  = MLPRegressor(solver='adam', early_stopping=True, validation_fraction=0.1,
                          n_iter_no_change=50, max_iter=500, random_state=RANDOM_STATE,
                          learning_rate='adaptive', **params)
    scores = cross_val_score(model, X_train_scaled, y_qt, cv=cv, scoring=mape_scorer, n_jobs=1)
    return -scores.mean()

t0 = time.time()
mlp_study = optuna.create_study(direction='minimize', sampler=TPESampler(seed=RANDOM_STATE))
mlp_study.optimize(mlp_objective, n_trials=50, show_progress_bar=True)
print(f"MLP done in {time.time()-t0:.0f}s  |  best CV MAPE: {mlp_study.best_value:.4f}")

# Reconstruct hidden_layer_sizes tuple from the per-layer Optuna params
mlp_params    = mlp_study.best_params
n_layers      = mlp_params['n_layers']
hidden_layers = tuple(mlp_params[f'n_units_{i}'] for i in range(n_layers))
mlp_best = {
    'hidden_layer_sizes': hidden_layers,
    'activation':         mlp_params['activation'],
    'alpha':              mlp_params['alpha'],
    'learning_rate_init': mlp_params['learning_rate_init'],
    'batch_size':         mlp_params['batch_size'],
}
print(f"Best params: {mlp_best}")

mlp_results = evaluate_model(
    'MLP',
    lambda seed: MLPRegressor(solver='adam', early_stopping=True, validation_fraction=0.1,
                              n_iter_no_change=50, max_iter=500, random_state=seed,
                              learning_rate='adaptive', **mlp_best),
    X_train_scaled, y_qt, y_train, n_jobs_cv=1, parallel_seeds=True
)


# =============================================================================
# Individual Model Comparison
# =============================================================================

model_names = ['XGBoost', 'LightGBM', 'CatBoost', 'SVR', 'MLP']
all_results = {
    'XGBoost':  xgb_results,
    'LightGBM': lgb_results,
    'CatBoost': cat_results,
    'SVR':      svr_results,
    'MLP':      mlp_results,
}

# Track which feature matrix each model was trained on so we can re-predict
# correctly during ensembling and final test inference.
X_for_model = {
    'XGBoost':  (X_train, X_test),
    'LightGBM': (X_train, X_test),
    'CatBoost': (X_train, X_test),
    'SVR':      (X_train_scaled, X_test_scaled),
    'MLP':      (X_train_scaled, X_test_scaled),
}

print("\n\n" + "="*65)
print("  INDIVIDUAL MODEL COMPARISON")
print("="*65)
print(f"{'Model':<12} {'Train MAPE':>12} {'Train R²':>10} {'CV MAPE':>10} {'CV R²':>10}")
print("─"*65)
for name, res in all_results.items():
    print(f"{name:<12} {res['train_mape']:>12.4f} {res['train_r2']:>10.4f} "
          f"{res['cv_mape']:>10.4f} {res['cv_r2']:>10.4f}")
print("="*65)

best_name = min(all_results, key=lambda k: all_results[k]['cv_mape'])
print(f"\nBest individual model: {best_name}  (CV MAPE = {all_results[best_name]['cv_mape']:.4f})")


# =============================================================================
# Ensemble 1 — Weighted Average (better models get larger weights)
# =============================================================================

print("\n\n=== Ensemble: Weighted Average ===")

# Weight each model by 1 / its CV MAPE so lower-error models contribute more,
# then normalise so the weights sum to 1.
raw_weights = {name: 1.0 / all_results[name]['cv_mape'] for name in model_names}
total = sum(raw_weights.values())
weights = {name: w / total for name, w in raw_weights.items()}

for name in model_names:
    print(f"  {name}: {weights[name]:.4f}  (CV MAPE = {all_results[name]['cv_mape']:.4f})")

weighted_oof   = sum(weights[name] * all_results[name]['oof_pred'] for name in model_names)
weighted_train = sum(
    weights[name] * average_predictions(all_results[name]['models'], X_for_model[name][0])
    for name in model_names
)

weighted_train_mape = mean_absolute_percentage_error(y_train, weighted_train)
weighted_train_r2   = r2_score(y_train, weighted_train)
weighted_cv_mape    = mean_absolute_percentage_error(y_train, weighted_oof)
weighted_cv_r2      = r2_score(y_train, weighted_oof)

print(f"\nWeighted Avg — Train MAPE: {weighted_train_mape:.4f}  |  R²: {weighted_train_r2:.4f}")
print(f"Weighted Avg — CV(5) MAPE: {weighted_cv_mape:.4f}  |  R²: {weighted_cv_r2:.4f}")


# =============================================================================
# Ensemble 2 — Stacking with Ridge meta-learner
# =============================================================================

print("\n\n=== Ensemble: Stacking ===")

# Stack the OOF predictions side-by-side as features for the meta-learner
stack_oof = np.column_stack([all_results[name]['oof_pred'] for name in model_names])

meta = Ridge(alpha=1.0)
meta.fit(stack_oof, y_train)

# Cross-validate the meta-learner across the same repeated splits for a
# more reliable estimate of stacking performance.
stack_cv_preds = [cross_val_predict(meta, stack_oof, y_train, cv=cvs) for cvs in CV_SPLITS]
stack_cv_pred  = np.mean(stack_cv_preds, axis=0)
stack_cv_mape  = mean_absolute_percentage_error(y_train, stack_cv_pred)
stack_cv_r2    = r2_score(y_train, stack_cv_pred)

stack_train_pred = meta.predict(stack_oof)
stack_train_mape = mean_absolute_percentage_error(y_train, stack_train_pred)
stack_train_r2   = r2_score(y_train, stack_train_pred)

print("Ridge meta weights: " + ", ".join(
    f"{name}={coef:.3f}" for name, coef in zip(model_names, meta.coef_)
))
print(f"Stacking — Train MAPE: {stack_train_mape:.4f}  |  R²: {stack_train_r2:.4f}")
print(f"Stacking — CV(5) MAPE: {stack_cv_mape:.4f}  |  R²: {stack_cv_r2:.4f}")


# =============================================================================
# Final Comparison & Best Model Selection
# =============================================================================

print("\n\n" + "="*65)
print("  FINAL COMPARISON (all models + ensembles)")
print("="*65)
print(f"{'Model':<16} {'Train MAPE':>12} {'Train R²':>10} {'CV MAPE':>10} {'CV R²':>10}")
print("─"*65)
for name, res in all_results.items():
    print(f"{name:<16} {res['train_mape']:>12.4f} {res['train_r2']:>10.4f} "
          f"{res['cv_mape']:>10.4f} {res['cv_r2']:>10.4f}")
print(f"{'Weighted Avg':<16} {weighted_train_mape:>12.4f} {weighted_train_r2:>10.4f} "
      f"{weighted_cv_mape:>10.4f} {weighted_cv_r2:>10.4f}")
print(f"{'Stacking':<16} {stack_train_mape:>12.4f} {stack_train_r2:>10.4f} "
      f"{stack_cv_mape:>10.4f} {stack_cv_r2:>10.4f}")
print("="*65)

# Pick whichever has the lowest CV MAPE — single model or ensemble
candidates = {name: res['cv_mape'] for name, res in all_results.items()}
candidates['Weighted Avg'] = weighted_cv_mape
candidates['Stacking']     = stack_cv_mape

final_name = min(candidates, key=candidates.get)
print(f"\nSelected for submission: {final_name}  (CV MAPE = {candidates[final_name]:.4f})")


# =============================================================================
# Generate Test Predictions & Export prediction.csv
# =============================================================================

# Predict on test set using each base model
test_preds = {
    name: average_predictions(all_results[name]['models'], X_for_model[name][1])
    for name in model_names
}

# Combine according to whichever ensemble (or single model) won on CV
if final_name == 'Stacking':
    stack_test  = np.column_stack([test_preds[name] for name in model_names])
    final_preds = meta.predict(stack_test)
elif final_name == 'Weighted Avg':
    final_preds = sum(weights[name] * test_preds[name] for name in model_names)
else:
    final_preds = test_preds[final_name]

final_preds = np.clip(final_preds, 0, None)

submission = pd.DataFrame({
    'ID':                    test.index,
    'Target Pressure (bar)': final_preds,
})
submission.to_csv('prediction.csv', index=False)
print(f"\nprediction.csv saved — {len(submission)} rows")
print(submission.head())
print(f"Prediction stats: min={final_preds.min():.4f}, "
      f"max={final_preds.max():.4f}, mean={final_preds.mean():.4f}")
