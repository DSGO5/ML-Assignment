import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import optuna
import time
import warnings
from optuna.samplers import TPESampler
from sklearn.preprocessing import StandardScaler, QuantileTransformer, PowerTransformer
from sklearn.model_selection import KFold, cross_val_predict, cross_val_score
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_percentage_error, r2_score, make_scorer
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from joblib import Parallel, delayed
##############################################################################
# Data Preprocessing
##############################################################################
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Load Data
train = pd.read_csv('train.csv')
test  = pd.read_csv('test.csv')

print(f"Train shape: {train.shape}")
print(f"Test shape:  {test.shape}")

# Drop rows where target is missing 
num_rows_before = len(train)
train = train.dropna(subset=['Target Pressure (bar)'])
print(f"Dropped {num_rows_before - len(train)} rows with missing Target Pressure. Remaining rows: {len(train)}")

#  Remove duplicates 
num_rows_before = len(train)
train = train.drop_duplicates()
print(f"Dropped {num_rows_before - len(train)} duplicate rows. Remaining rows: {len(train)}")


# Normalise Status column as theyre named differently on some rows 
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

print("Status values normalised")

# Remove corrupted Tank Failure Pressure rows 
THRESHOLD = 100  # bar — above any realistic value
num_rows_before = len(train)
train = train[train['Tank Failure Pressure (bar)'] <= THRESHOLD]
print(f"Dropped {num_rows_before - len(train)} rows with TFP > {THRESHOLD} bar. Remaining rows: {len(train)}")

# Clip BLEVE Height negatives to 0 
neg_bleve_train_count = (train['BLEVE Height (m)'] < 0).sum()
neg_bleve_test_count = (test['BLEVE Height (m)'] < 0).sum()
train['BLEVE Height (m)'] = train['BLEVE Height (m)'].clip(lower=0)
test['BLEVE Height (m)']  = test['BLEVE Height (m)'].clip(lower=0)
print(f"Clipped {neg_bleve_train_count} train rows and {neg_bleve_test_count} test rows for BLEVE Height to 0")

# Imputate missing values as we know there are only butane and propane in the data set and if we know atleast one of the three property columns we can fit the rest in
SUBSTANCE_LOOKUP = {
    # Liquid Critical Pressure -> (Boiling Temp, Critical Temp)
    37.9: (-1.0,  152.0),   # butane
    42.5: (-42.0,  96.7),   # propane
}

BOILTEMP_TO_LiqCritPres = {
    boil: crit_pres for crit_pres, (boil, _) in SUBSTANCE_LOOKUP.items()
}

CRITTEMP_TO_LiqCritPres = {
    crit_temp: crit_pres for crit_pres, (_, crit_temp) in SUBSTANCE_LOOKUP.items()
}

LCP_COL  = 'Liquid Critical Pressure (bar)'
LBT_COL  = 'Liquid Boiling Temperature (K)'
LCT_COL  = 'Liquid Critical Temperature (K)'

def impute_substance_cols(in_data):
    in_data = in_data.copy()
    for idx, row in in_data.iterrows():
        lcp = row[LCP_COL]
        lbt = row[LBT_COL]
        lct = row[LCT_COL]

        if pd.notna(lcp) and lcp in SUBSTANCE_LOOKUP:
            in_data.at[idx, LBT_COL] = SUBSTANCE_LOOKUP[lcp][0]
            in_data.at[idx, LCT_COL] = SUBSTANCE_LOOKUP[lcp][1]

        elif pd.notna(lbt) and lbt in BOILTEMP_TO_LiqCritPres:
            ref_lcp = BOILTEMP_TO_LiqCritPres[lbt]
            in_data.at[idx, LCP_COL] = ref_lcp
            in_data.at[idx, LCT_COL] = SUBSTANCE_LOOKUP[ref_lcp][1]

        elif pd.notna(lct) and lct in CRITTEMP_TO_LiqCritPres:
            ref_lcp = CRITTEMP_TO_LiqCritPres[lct]
            in_data.at[idx, LCP_COL] = ref_lcp
            in_data.at[idx, LBT_COL] = SUBSTANCE_LOOKUP[ref_lcp][0]

    return in_data

train = impute_substance_cols(train)
test  = impute_substance_cols(test)

print("Substance column NaNs after imputation:")
print(train[[LCP_COL, LBT_COL, LCT_COL]].isnull().sum())

# Impute Status NaN using mode 
status_mode = train['Status'].mode()[0]
train['Status'] = train['Status'].fillna(status_mode)
print(f"Status NaN rows filled with mode: '{status_mode}'")

# Median imputation for remaining empty numeric columns (train only)
#first drop ID, status and target pressure 
exclude_cols = ['ID', 'Status', 'Target Pressure (bar)']
numeric_cols = [cols for cols in train.select_dtypes(include=np.number).columns if cols not in exclude_cols]

train_medians = train[numeric_cols].median()

train[numeric_cols] = train[numeric_cols].fillna(train_medians)
test[numeric_cols]  = test[numeric_cols].fillna(train_medians)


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
print("Sensor Position Side one-hot encoded into Side_1 to Side_5.")


# Feature Engineering
def add_engineered_features(in_data):
    in_data = in_data.copy()

    # Tank geometry
    in_data['Tank_Aspect_Ratio'] = in_data['Tank Width (m)'] / in_data['Tank Length (m)']
    in_data['Tank_Volume']       = in_data['Tank Width (m)'] * in_data['Tank Length (m)'] * in_data['Tank Height (m)']
    in_data['Liquid_Volume']     = in_data['Liquid Ratio (%)'] * in_data['Tank_Volume']
    in_data['Vapour_Liquid_Temp_Diff'] = in_data['Vapour Temperature (K)'] - in_data['Liquid Temperature (K)']

    # Distance from the explosion to the sensor
    in_data['Sensor_Distance_BLEVE'] = np.sqrt(
        in_data['Sensor Position x']**2 +
        in_data['Sensor Position y']**2 +
        in_data['Sensor Position z']**2
    )

    # Due to my limited knowledge of the physics regarding this topic, I used ChatGPT to develop the features below. 
    # Context: I passed ChatGPT a list of the columns we have in the data and also gave it context regarding trying to predict target pressure and the introduction and problem description segments of the assignment spec
    # Prompt: Given these columns and the target pressure that my model will predict, what are some useful features we can generate to use for feature engineering? 
    # Output: List of potential features and how to calculate them
    # From the list I tested out different combinitations and settled on these.

    # Rough proxy for total explosion energy
    in_data['Explosion_Energy'] = in_data['Tank Failure Pressure (bar)'] * in_data['Tank_Volume']

    # How high the sensor sits relative to the explosion
    in_data['Sensor_BLEVE_Height_Diff'] = in_data['Sensor Position z'] - in_data['BLEVE Height (m)']

    # Bigger obstacle / closer sensor -> more of the sensor's view is blocked
    in_data['Obstacle_Solid_Angle'] = (
        in_data['Obstacle Width (m)'] * in_data['Obstacle Height (m)']
    ) / (in_data['Sensor_Distance_BLEVE']**2 + 1e-8)

    # Energy reaching the sensor per unit area (inverse-square law)
    in_data['Energy_Density_at_Sensor'] = in_data['Explosion_Energy'] / (in_data['Sensor_Distance_BLEVE']**2 + 1e-8)

    # Log distances
    in_data['Log_Sensor_Distance']   = np.log1p(in_data['Sensor_Distance_BLEVE'])
    in_data['Log_Obstacle_Distance'] = np.log1p(in_data['Obstacle Distance to BLEVE (m)'])

    # Vapour column height relative to sensor distance
    in_data['Vapour_Height_Distance_Ratio'] = (
        in_data['Vapour Height (m)'] / (in_data['Sensor_Distance_BLEVE'] + 1e-8)
    )

    # Cube-root scaled distance — standard scaling for blast pressure that
    # normalises distance by the cube-root of explosion energy.
    in_data['Scaled_Distance'] = (
        in_data['Sensor_Distance_BLEVE'] / (in_data['Explosion_Energy'] ** (1/3) + 1e-8)
    )

    # Same scaling but using tank volume instead of energy as the length scale.
    in_data['Volume_Scaled_Distance'] = (
        in_data['Sensor_Distance_BLEVE'] / (in_data['Tank_Volume'] ** (1/3) + 1e-8)
    )

    # Near-field flag: paper shows sensors at 5-10m are hardest to predict accurately
    in_data['Is_Near_Field'] = (in_data['Sensor_Distance_BLEVE'] <= 10.0).astype(int)

    return in_data

train = add_engineered_features(train)
test  = add_engineered_features(test)
print(f"Added newly engineered features")

# Drop Redundant Columns
DROP_COLS = ['ID', LBT_COL, LCT_COL]
train = train.drop(columns=DROP_COLS)
test  = test.drop(columns=DROP_COLS)
print(f"Dropped columns: {DROP_COLS}")
print(f"Final feature count: {train.shape[1] - 1}")  # minus target

# Setup Feature Matrix and Target
TARGET = 'Target Pressure (bar)'
X_train = train.drop(columns=[TARGET])
y_train = train[TARGET]
X_test  = test.copy()
# Y_test is the predictions 

# column alignment check
if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Column mismatch between train and test!")
print(f"X_train: {X_train.shape}  ,  y_train: {y_train.shape}")
print(f"X_test:  {X_test.shape}")
print(f"\nFeature list:\n{X_train.columns.tolist()}")

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
X_test_scaled  = pd.DataFrame(X_test_scaled,  columns=X_test.columns,  index=X_test.index)

print("Scaling complete.")
print(f"X_train_scaled mean (should be ~0): {X_train_scaled.mean().abs().mean():.6f}")
print(f"X_train_scaled std  (should be ~1): {X_train_scaled.std().mean():.6f}")

# Power transform (Yeo-Johnson) — used only for SVR and MLP since their kernels
# and activations work best on approximately Gaussian inputs. Many of the
# engineered features (energy density, scaled distances) are heavy-tailed.
power = PowerTransformer(method='yeo-johnson', standardize=True)
X_train_power = pd.DataFrame(power.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
X_test_power  = pd.DataFrame(power.transform(X_test),     columns=X_test.columns,  index=X_test.index)
print(f"Power transform applied to {X_train_power.shape[1]} features (for SVR/MLP only).")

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
plt.show()

print("\n=== Preprocessing complete ===")
print(f"X_train (unscaled): {X_train.shape}")
print(f"X_train (scaled):   {X_train_scaled.shape}")
print(f"X_test  (unscaled): {X_test.shape}")
print(f"X_test  (scaled):   {X_test_scaled.shape}")
print(f"y_train range:      {y_train.min():.4f} – {y_train.max():.4f} bar")

##############################################################################
# Model Development
##############################################################################

# Suppress logs from optuna 
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Single 5-fold split used inside Optuna objectives
cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# Multiple 5-fold splits used to generate out of fold predictions
CV_SPLITS = [
    KFold(n_splits=5, shuffle=True, random_state=42),
    KFold(n_splits=5, shuffle=True, random_state=123),
    KFold(n_splits=5, shuffle=True, random_state=456),
    KFold(n_splits=5, shuffle=True, random_state=789),
    KFold(n_splits=5, shuffle=True, random_state=1001),
    KFold(n_splits=5, shuffle=True, random_state=2024),
    KFold(n_splits=5, shuffle=True, random_state=3141),
]

# Train each model with 10 random seeds and average as it reduces variance from random initialisation.
ENSEMBLE_SEEDS = [42, 123, 456, 789, 1001, 2024, 3141, 5000, 7777, 9999]

# Quantile transform the target to a normal distribution
qauntile = QuantileTransformer(output_distribution='normal', n_quantiles=min(1000, len(y_train)), random_state=RANDOM_STATE)
y_qauntile = qauntile.fit_transform(y_train.values.reshape(-1, 1)).ravel()

# Convert predictions from quantile-transformed values back to bar
def quant_to_bar(y_pred):
    y_orig = qauntile.inverse_transform(np.array(y_pred).reshape(-1, 1)).ravel()
    return np.clip(y_orig, 0, None)

# MAPE computed after transforming back to bar
def mape_in_bar(y_real_quantile, y_pred_quantile):
    return mean_absolute_percentage_error(quant_to_bar(y_real_quantile), quant_to_bar(y_pred_quantile))

mape_scorer = make_scorer(mape_in_bar, greater_is_better=False)

def average_predictions(models, X):
    return np.mean([quant_to_bar(m.predict(X)) for m in models], axis=0)

# Train one model per seed, generate out of fold predictions and print stats
def evaluate_model(name, build_model, X_fit, y_quantile, y_orig, n_jobs_cv=-1, seeds=None, parallel_seeds=False):

    seeds = seeds if seeds is not None else ENSEMBLE_SEEDS

    def fit_seed(seed):
        model = build_model(seed)
        model.fit(X_fit, y_quantile)
        train_pred = quant_to_bar(model.predict(X_fit))
        # Average out of fold preds across the repeated CV splits
        oof_qts = [
            cross_val_predict(model, X_fit, y_quantile, cv=cvs, n_jobs=n_jobs_cv)
            for cvs in CV_SPLITS
        ]
        oof_pred = quant_to_bar(np.mean(oof_qts, axis=0))
        return train_pred, oof_pred, model

    time_init = time.time()

    # fit in parallel or dont depending on model
    if parallel_seeds:
        results = Parallel(n_jobs=len(seeds), prefer='threads')(
            delayed(fit_seed)(seed) for seed in seeds
        )
    else:
        results = [fit_seed(seed) for seed in seeds]

    train_preds   = [result[0] for result in results]
    oof_preds     = [result[1] for result in results]
    fitted_models = [result[2] for result in results]
    
    #print results
    elapsed_time = time.time() - time_init
    train_pred = np.mean(train_preds, axis=0)
    oof_pred   = np.mean(oof_preds,   axis=0)
    train_mape = mean_absolute_percentage_error(y_orig, train_pred)
    train_r2   = r2_score(y_orig, train_pred)
    cv_mape    = mean_absolute_percentage_error(y_orig, oof_pred)
    cv_r2      = r2_score(y_orig, oof_pred)

    print(f"\n{'─'*50}")
    print(f"{name}")
    print(f"{'─'*50}")
    print(f"  Train MAPE: {train_mape:.4f}  |  R2: {train_r2:.4f}")
    print(f"  CV MAPE: {cv_mape:.4f}  |  R2: {cv_r2:.4f}")
    print(f"  Total fit time: {elapsed_time:.1f}s")

    return {
        'models':     fitted_models,
        'train_mape': train_mape,
        'train_r2':   train_r2,
        'cv_mape':    cv_mape,
        'cv_r2':      cv_r2,
        'oof_pred':   oof_pred,
    }



# MODEL 1 - XGBOOST
print("\n\n Model 1/5:  XGBoost ")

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
    scores = cross_val_score(model, X_train_power, y_qauntile, cv=cv, scoring=mape_scorer, n_jobs=1)
    return -scores.mean()

t0 = time.time()
xgb_study = optuna.create_study(direction='minimize', sampler=TPESampler(seed=RANDOM_STATE))
xgb_study.optimize(xgb_objective, n_trials=100, show_progress_bar=True)

print(f"XGBoost study done in {time.time()-t0:.0f}s  |  best CV MAPE: {xgb_study.best_value:.4f}")
print(f"Best params found: {xgb_study.best_params}")

xgb_results = evaluate_model(
    'XGBoost',
    lambda seed: XGBRegressor(tree_method='hist', n_jobs=-1, random_state=seed, verbosity=0, **xgb_study.best_params),
    X_train_power, y_qauntile, y_train, n_jobs_cv=1
)



# MODEL 2 — LIGHTGBM
print("\n\n Model 2/5: LightGBM ")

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
    scores = cross_val_score(model, X_train_power, y_qauntile, cv=cv, scoring=mape_scorer, n_jobs=1)
    return -scores.mean()

t0 = time.time()
lgb_study = optuna.create_study(direction='minimize', sampler=TPESampler(seed=RANDOM_STATE))
lgb_study.optimize(lgb_objective, n_trials=100, show_progress_bar=True)

print(f"LightGBM study done in {time.time()-t0:.0f}s  |  best CV MAPE: {lgb_study.best_value:.4f}")
print(f"Best params found: {lgb_study.best_params}")

lgb_results = evaluate_model(
    'LightGBM',
    lambda seed: LGBMRegressor(n_jobs=-1, random_state=seed, verbose=-1, **lgb_study.best_params),
    X_train_power, y_qauntile, y_train, n_jobs_cv=1
)



# MODEL 3 — CATBOOST
print("\n\n Model 3/5:  CatBoost ")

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
    scores = cross_val_score(model, X_train_power, y_qauntile, cv=cv, scoring=mape_scorer, n_jobs=1)
    return -scores.mean()

t0 = time.time()
cat_study = optuna.create_study(direction='minimize', sampler=TPESampler(seed=RANDOM_STATE))
cat_study.optimize(cat_objective, n_trials=100, show_progress_bar=True)

print(f"CatBoost study done in {time.time()-t0:.0f}s  |  best CV MAPE: {cat_study.best_value:.4f}")
print(f"Best params found: {cat_study.best_params}")

cat_results = evaluate_model(
    'CatBoost',
    lambda seed: CatBoostRegressor(bootstrap_type='Bernoulli', thread_count=-1,
                                   random_seed=seed, verbose=0, **cat_study.best_params),
    X_train_power, y_qauntile, y_train, n_jobs_cv=1
)



# MODEL 4 — SUPPORT VECTOR REGRESSOR (SVR)
print("\n\n Model 4/5:  SVR")

def svr_objective(trial):
    C          = trial.suggest_float('C', 0.1, 2000.0, log=True)
    epsilon    = trial.suggest_float('epsilon', 1e-4, 0.5, log=True)
    gamma_type = trial.suggest_categorical('gamma_type', ['scale', 'auto', 'numeric'])
    gamma      = trial.suggest_float('gamma_val', 1e-5, 1.0, log=True) \
                 if gamma_type == 'numeric' else gamma_type
    model  = SVR(kernel='rbf', C=C, epsilon=epsilon, gamma=gamma, cache_size=1000)
    scores = cross_val_score(model, X_train_power, y_qauntile, cv=cv, scoring=mape_scorer, n_jobs=-1)
    return -scores.mean()

t0 = time.time()
svr_study = optuna.create_study(direction='minimize', sampler=TPESampler(seed=RANDOM_STATE))
svr_study.optimize(svr_objective, n_trials=50, show_progress_bar=True)
print(f"SVR study done in {time.time()-t0:.0f}s  |  best CV MAPE: {svr_study.best_value:.4f}")

# Resolve the gamma parameter back into a single value
svr_params = svr_study.best_params
gamma_type = svr_params['gamma_type']
gamma_val  = svr_params.get('gamma_val', gamma_type) if gamma_type == 'numeric' else gamma_type
svr_best_params   = {'C': svr_params['C'], 'epsilon': svr_params['epsilon'], 'gamma': gamma_val}
print(f"Best params: {svr_best_params}")

svr_results = evaluate_model(
    'SVR',
    lambda seed: SVR(kernel='rbf', cache_size=1000, **svr_best_params),
    X_train_power, y_qauntile, y_train, n_jobs_cv=-1
)



# MODEL 5 — MLP NEURAL NETWORK

print("\n\n Model 5/5:  MLP Neural Network ")

def mlp_objective(trial):
    n_layers = trial.suggest_int('n_layers', 1, 3)
    layers   = tuple( trial.suggest_categorical(f'n_units_{i}', [64, 128, 256, 512]) for i in range(n_layers) )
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
    scores = cross_val_score(model, X_train_power, y_qauntile, cv=cv, scoring=mape_scorer, n_jobs=1)
    return -scores.mean()

t0 = time.time()
mlp_study = optuna.create_study(direction='minimize', sampler=TPESampler(seed=RANDOM_STATE))
mlp_study.optimize(mlp_objective, n_trials=50, show_progress_bar=True)
print(f"MLP study done in {time.time()-t0:.0f}s  |  best CV MAPE: {mlp_study.best_value:.4f}")

# Reconstruct hidden layer tuple from the Optuna params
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
print(f"Best params found: {mlp_best}")

mlp_results = evaluate_model(
    'MLP',
    lambda seed: MLPRegressor(solver='adam', early_stopping=True, validation_fraction=0.1,
                              n_iter_no_change=50, max_iter=500, random_state=seed,
                              learning_rate='adaptive', **mlp_best),
    X_train_power, y_qauntile, y_train, n_jobs_cv=1, parallel_seeds=True
)



# MODEL 6 — EXTRA TREES REGRESSOR
# Bagging with fully random thresholds — genuinely different from boosting models.
# Papers show combining diverse model families improves ensemble performance.
print("\n\n Model 6/6:  Extra Trees Regressor ")

def et_objective(trial):
    params = {
        'n_estimators':      trial.suggest_int('n_estimators', 100, 1000, step=100),
        'max_depth':         trial.suggest_int('max_depth', 5, 30),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf':  trial.suggest_int('min_samples_leaf', 1, 10),
        'max_features':      trial.suggest_float('max_features', 0.3, 1.0),
    }
    model = ExtraTreesRegressor(n_jobs=-1, random_state=RANDOM_STATE, **params)
    scores = cross_val_score(model, X_train_power, y_qauntile, cv=cv, scoring=mape_scorer, n_jobs=1)
    return -scores.mean()

t0 = time.time()
et_study = optuna.create_study(direction='minimize', sampler=TPESampler(seed=RANDOM_STATE))
et_study.optimize(et_objective, n_trials=100, show_progress_bar=True)
print(f"Extra Trees study done in {time.time()-t0:.0f}s  |  best CV MAPE: {et_study.best_value:.4f}")
print(f"Best params found: {et_study.best_params}")

et_results = evaluate_model(
    'ExtraTrees',
    lambda seed: ExtraTreesRegressor(n_jobs=-1, random_state=seed, **et_study.best_params),
    X_train_power, y_qauntile, y_train, n_jobs_cv=1
)



##############################################################################
# Model Comparison and Ensembling
##############################################################################

model_names = ['XGBoost', 'LightGBM', 'CatBoost', 'SVR', 'MLP', 'ExtraTrees']
all_results = {
    'XGBoost':    xgb_results,
    'LightGBM':   lgb_results,
    'CatBoost':   cat_results,
    'SVR':        svr_results,
    'MLP':        mlp_results,
    'ExtraTrees': et_results,
}

#keep track of which features were used for each model
X_for_model = {
    'XGBoost':    (X_train_power, X_test_power),
    'LightGBM':   (X_train_power, X_test_power),
    'CatBoost':   (X_train_power, X_test_power),
    'SVR':        (X_train_power, X_test_power),
    'MLP':        (X_train_power, X_test_power),
    'ExtraTrees': (X_train_power, X_test_power),
}


print("  INDIVIDUAL MODEL COMPARISON \n\n")
print("Model | Train MAPE | Train R2 | CV MAPE | CV R2")
for name, result in all_results.items():
    print(
        f"{name} | "
        f"{result['train_mape']:.4f} | "
        f"{result['train_r2']:.4f} | "
        f"{result['cv_mape']:.4f} | "
        f"{result['cv_r2']:.4f}"
    )


best_model_name = min(all_results, key=lambda k: all_results[k]['cv_mape'])
print(f"\nBest individual model: {best_model_name}  (CV MAPE = {all_results[best_model_name]['cv_mape']:.4f})")


# Ensemble 1 — Weighted Average 
print("\n\n Ensemble: Weighted Average ")

# Weight done so that each model uses 1 / its CV MAPE so lower-error models contribute more, then normalise so the weights sum to 1.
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

print(f"\nWeighted Avg — Train MAPE: {weighted_train_mape:.4f}  |  R2: {weighted_train_r2:.4f}")
print(f"\nWeighted Avg — CV(5) MAPE: {weighted_cv_mape:.4f}  |  R2: {weighted_cv_r2:.4f}")


# Ensemble 2 — Stacking with Ridge meta-learner


print("\n\n Ensemble: Stacking")

# Stack the OOF predictions side-by-side as features for the meta-learner
stack_oof = np.column_stack([all_results[name]['oof_pred'] for name in model_names])

meta = Ridge(alpha=1.0)
meta.fit(stack_oof, y_train)

# Cross-validate the meta-learner across the same repeated splits
stack_cv_preds = [cross_val_predict(meta, stack_oof, y_train, cv=cvs) for cvs in CV_SPLITS]
stack_cv_pred  = np.mean(stack_cv_preds, axis=0)
stack_cv_mape  = mean_absolute_percentage_error(y_train, stack_cv_pred)
stack_cv_r2    = r2_score(y_train, stack_cv_pred)

stack_train_pred = meta.predict(stack_oof)
stack_train_mape = mean_absolute_percentage_error(y_train, stack_train_pred)
stack_train_r2   = r2_score(y_train, stack_train_pred)

weight_strs = []
for name, coef in zip(model_names, meta.coef_):
    weight_strs.append(f"{name}={coef:.3f}")
print("Ridge meta weights:", ", ".join(weight_strs))
print(f"Stacking — Train MAPE: {stack_train_mape:.4f}  |  R2: {stack_train_r2:.4f}")
print(f"Stacking — CV(5) MAPE: {stack_cv_mape:.4f}  |  R2: {stack_cv_r2:.4f}")


##############################################################################
# Final Comparison and Best Model Selection
##############################################################################
print("  FINAL COMPARISON (all models + ensembles)")
for name, res in all_results.items():
    print(
        f"{name} | "
        f"{res['train_mape']:.4f} | "
        f"{res['train_r2']:.4f} | "
        f"{res['cv_mape']:.4f} | "
        f"{res['cv_r2']:.4f}"
    )

print(
    f"Weighted Avg | "
    f"{weighted_train_mape:.4f} | "
    f"{weighted_train_r2:.4f} | "
    f"{weighted_cv_mape:.4f} | "
    f"{weighted_cv_r2:.4f}"
)

print(
    f"Stacking | "
    f"{stack_train_mape:.4f} | "
    f"{stack_train_r2:.4f} | "
    f"{stack_cv_mape:.4f} | "
    f"{stack_cv_r2:.4f}"
)


# Pick whichever has the lowest CV MAPE 
candidates = {name: result['cv_mape'] for name, result in all_results.items()}
candidates['Weighted Avg'] = weighted_cv_mape
candidates['Stacking']     = stack_cv_mape

final_model_name = min(candidates, key=candidates.get)
print(f"\n final selected model: {final_model_name}  (CV MAPE = {candidates[final_model_name]:.4f})")


# =============================================================================
# Generate Test Predictions & Export prediction.csv


# Predict on test set using each base model
test_preds = {
    name: average_predictions(all_results[name]['models'], X_for_model[name][1])
    for name in model_names
}

# Combine according to whichever ensemble (or single model) won on CV
if final_model_name == 'Stacking':
    stack_test  = np.column_stack([test_preds[name] for name in model_names])
    final_preds = meta.predict(stack_test)
elif final_model_name == 'Weighted Avg':
    final_preds = sum(weights[name] * test_preds[name] for name in model_names)
else:
    final_preds = test_preds[final_model_name]

final_preds = np.clip(final_preds, 0, None)

predictions = pd.DataFrame({
    'ID':                    test.index,
    'Target Pressure (bar)': final_preds,
})
predictions.to_csv('prediction.csv', index=False)
print(f"\nprediction.csv saved — {len(predictions)} rows")
