"""
╔══════════════════════════════════════════════════════════╗
║           DEATH CLOCK ☠ — STEP 3: TRAIN MODELS          ║
║              NLR GROUP OF COMPANY                        ║
╚══════════════════════════════════════════════════════════╝

MODELS TRAINED:
  Model 1 → Linear Regression    (simple, interpretable baseline)
  Model 2 → Random Forest        (200 trees, handles non-linear data)
  Model 3 → Gradient Boosting    (learns from each mistake, most accurate)

The best model is selected automatically by R² score.
All models + scaler saved as .pkl files for the web app.

RUN AFTER:  step2_clean.py
RUN BEFORE: streamlit run step4_app.py
"""

import pandas as pd
import numpy as np
import os
import json
import joblib
import warnings
warnings.filterwarnings('ignore')

print("\n☠  DEATH CLOCK — Model Trainer")
print("=" * 55)
print("  Training 3 models on NHANES + Sleep merged data\n")


# ═════════════════════════════════════════════════════════
# SECTION 1: LOAD CLEANED DATA
# ═════════════════════════════════════════════════════════

print("📂 SECTION 1: Loading Cleaned Data...")
print("-" * 55)

DATA_PATH = "deathclock_data/cleaned/cleaned_nhanes.csv"

if not os.path.exists(DATA_PATH):
    print("  ❌ cleaned_nhanes.csv not found!")
    print("  👉 Run step2_clean.py first!")
    exit(1)

df = pd.read_csv(DATA_PATH)
print(f"  ✅ Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"  📋 Columns: {list(df.columns)}")


# ═════════════════════════════════════════════════════════
# SECTION 2: DEFINE FEATURES & TARGET
# ═════════════════════════════════════════════════════════

print("\n⚙  SECTION 2: Defining Features (X) and Target (Y)...")
print("-" * 55)

# ── All features the model learns from ──────────────────
ALL_FEATURES = [
    # Demographics
    'Age', 'Gender', 'EducationLevel', 'IncomeRatio',
    # Body measurements
    'BMI', 'Weight_kg', 'Height_cm', 'Waist_cm',
    # Vitals
    'SystolicBP', 'DiastolicBP',
    # Blood work
    'TotalCholesterol', 'HDL_Cholesterol', 'FastingGlucose',
    # Lifestyle
    'SleepHours', 'SmokingStatus', 'AlcoholPerWeek', 'ExerciseDays',
    # Diet
    'DailyCalories', 'SugarGrams', 'SodiumMg', 'ProteinGrams',
    # Mental health
    'FeelingDepressed', 'StressLevel',
    # Sleep dataset features 😴
    'AHI',               # Sleep apnea severity
    'OxygenSaturation',  # Blood oxygen % during sleep
    'DeepSleepPct',      # % in deep restorative sleep
    'REMSleepPct',       # % in REM dream sleep
    'SleepEfficiency',   # % time in bed actually asleep
    'DaytimeSleepiness', # How sleepy during the day
    'SleepYearsLost',    # Estimated years lost from sleep
]

# TARGET: what the model predicts
TARGET = 'AgeAtDeath'

# Only keep features that actually exist in the dataset
FEATURES = [f for f in ALL_FEATURES if f in df.columns]
missing_features = [f for f in ALL_FEATURES if f not in df.columns]

print(f"  ✅ Features used    : {len(FEATURES)}")
if missing_features:
    print(f"  ⚠  Features missing : {missing_features}")

print(f"  🎯 Target variable  : {TARGET}")
print(f"\n  📋 Feature list:")

sleep_cols = ['AHI','OxygenSaturation','DeepSleepPct','REMSleepPct',
              'SleepEfficiency','DaytimeSleepiness','SleepYearsLost']
for i, feat in enumerate(FEATURES, 1):
    tag = " 😴" if feat in sleep_cols else ""
    print(f"     {i:2d}. {feat}{tag}")

# Check target exists
if TARGET not in df.columns:
    print(f"\n  ❌ Target column '{TARGET}' not found!")
    exit(1)

# Drop rows where target is missing
df_model = df[FEATURES + [TARGET]].dropna()
print(f"\n  📊 Rows after dropping nulls: {len(df_model):,}")
print(f"  🎯 Target stats:")
print(f"     Mean = {df_model[TARGET].mean():.1f} years")
print(f"     Std  = {df_model[TARGET].std():.1f} years")
print(f"     Min  = {df_model[TARGET].min():.0f} years")
print(f"     Max  = {df_model[TARGET].max():.0f} years")

X = df_model[FEATURES]
y = df_model[TARGET]


# ═════════════════════════════════════════════════════════
# SECTION 3: TRAIN / TEST SPLIT
# ═════════════════════════════════════════════════════════

print("\n✂  SECTION 3: Train / Test Split...")
print("-" * 55)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 20% for testing
    random_state=42     # fixed seed = reproducible results
)

print(f"  ✅ Training set : {X_train.shape[0]:,} people (80%)")
print(f"  ✅ Test set     : {X_test.shape[0]:,} people (20%)")
print(f"\n  WHY SPLIT?")
print(f"  → Train on 80% so model LEARNS the patterns")
print(f"  → Test on 20% so we CHECK how accurate it is")
print(f"  → Never test on data the model already saw!")


# ═════════════════════════════════════════════════════════
# SECTION 4: FEATURE SCALING
# ═════════════════════════════════════════════════════════

print("\n📏 SECTION 4: Feature Scaling (StandardScaler)...")
print("-" * 55)
print("  WHY SCALE?")
print("  → BMI = 25, Sodium = 4000, Cholesterol = 200")
print("  → Without scaling, large numbers dominate the model")
print("  → After scaling: everything has mean=0, std=1")
print("  → All features treated equally by the model\n")

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # Learn scale from training data
X_test_scaled  = scaler.transform(X_test)         # Apply same scale to test data

print("  ✅ Scaling complete")
print("  ℹ  scaler.pkl saved for use in the web app")


# ═════════════════════════════════════════════════════════
# SECTION 5: TRAIN MODEL 1 — LINEAR REGRESSION
# ═════════════════════════════════════════════════════════

print("\n" + "=" * 55)
print("🤖 MODEL 1: Multiple Linear Regression")
print("=" * 55)
print("""
  WHAT IT DOES:
  → Fits a straight line through the data
  → Formula: AgeAtDeath = a*BMI + b*Sleep + c*Smoking + ...
  → Simple, fast, and easy to explain to anyone
  → Good baseline — if this scores well, data is clean

  EQUATION:
  Y = β₀ + β₁*Age + β₂*BMI + β₃*SleepHours + ... + ε
  where each β = how many years that feature adds/removes
""")

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
lr_pred = lr.predict(X_test_scaled)

lr_r2   = r2_score(y_test, lr_pred)
lr_mae  = mean_absolute_error(y_test, lr_pred)
lr_rmse = mean_squared_error(y_test, lr_pred) ** 0.5

print(f"  ✅ Training complete!")
print(f"  📊 R²   = {lr_r2:.4f}  → model explains {lr_r2*100:.1f}% of variance")
print(f"  📊 MAE  = {lr_mae:.2f} years  → avg prediction error")
print(f"  📊 RMSE = {lr_rmse:.2f} years  → error penalising big mistakes")

# Show top coefficients
coef_df = pd.DataFrame({
    'Feature': FEATURES,
    'Coefficient': lr.coef_
}).sort_values('Coefficient', key=abs, ascending=False)

print(f"\n  📋 Top 10 most impactful features (Linear Regression):")
print(f"  {'Feature':<22} {'Coefficient':>12}  Meaning")
print("  " + "-" * 55)
for _, row in coef_df.head(10).iterrows():
    direction = "↑ adds years" if row['Coefficient'] > 0 else "↓ removes years"
    print(f"  {row['Feature']:<22} {row['Coefficient']:>+12.3f}  {direction}")


# ═════════════════════════════════════════════════════════
# SECTION 6: TRAIN MODEL 2 — RANDOM FOREST
# ═════════════════════════════════════════════════════════

print("\n" + "=" * 55)
print("🌳 MODEL 2: Random Forest (200 Trees)")
print("=" * 55)
print("""
  WHAT IT DOES:
  → Builds 200 different decision trees
  → Each tree votes on the prediction
  → Final answer = average of all 200 votes
  → Much more powerful than a single decision tree
  → Handles non-linear relationships (BMI effect isn't linear!)
  → Does NOT need feature scaling

  WHY 200 TREES?
  → More trees = more stable, less overfitting
  → After ~200 trees, accuracy stops improving much
  → Balance between accuracy and speed
""")

from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(
    n_estimators=200,      # 200 trees in the forest
    max_depth=15,          # How deep each tree can grow
    min_samples_leaf=5,    # Min samples needed at each leaf
    max_features='sqrt',   # Features considered at each split
    random_state=42,       # Reproducible results
    n_jobs=-1,             # Use ALL CPU cores for speed
)

print("  ⏳ Training 200 trees (may take 10-30 seconds)...")
rf.fit(X_train, y_train)   # No scaling needed for Random Forest
rf_pred = rf.predict(X_test)

rf_r2   = r2_score(y_test, rf_pred)
rf_mae  = mean_absolute_error(y_test, rf_pred)
rf_rmse = mean_squared_error(y_test, rf_pred) ** 0.5

print(f"  ✅ Training complete!")
print(f"  📊 R²   = {rf_r2:.4f}  → model explains {rf_r2*100:.1f}% of variance")
print(f"  📊 MAE  = {rf_mae:.2f} years  → avg prediction error")
print(f"  📊 RMSE = {rf_rmse:.2f} years  → error penalising big mistakes")

# Feature importance from Random Forest
rf_importance = pd.DataFrame({
    'Feature'   : FEATURES,
    'Importance': rf.feature_importances_
}).sort_values('Importance', ascending=False)

print(f"\n  📋 Feature Importance (how much each habit affects lifespan):")
print(f"  {'Rank':<5} {'Feature':<22} {'Impact':>8}  Bar")
print("  " + "-" * 55)
for i, row in enumerate(rf_importance.itertuples(), 1):
    bar   = "█" * int(row.Importance * 200)
    tag   = " 😴" if row.Feature in sleep_cols else ""
    print(f"  {i:<5} {row.Feature:<22} {row.Importance:>8.4f}  {bar}{tag}")


# ═════════════════════════════════════════════════════════
# SECTION 7: TRAIN MODEL 3 — GRADIENT BOOSTING
# ═════════════════════════════════════════════════════════

print("\n" + "=" * 55)
print("🚀 MODEL 3: Gradient Boosting")
print("=" * 55)
print("""
  WHAT IT DOES:
  → Builds trees ONE AT A TIME (unlike Random Forest which builds in parallel)
  → Each new tree LEARNS FROM THE MISTAKES of the previous tree
  → Gradually gets better and better with each tree
  → Usually the most accurate model for tabular health data
  → Similar to XGBoost (famous in Kaggle competitions)

  SETTINGS:
  → 300 trees, learning rate 0.05 (slow and careful learning)
  → max_depth=5 (shallow trees prevent overfitting)
  → subsample=0.8 (uses 80% of data per tree = more robust)
""")

from sklearn.ensemble import GradientBoostingRegressor

gb = GradientBoostingRegressor(
    n_estimators=300,      # 300 trees (more than RF because trees are shallow)
    learning_rate=0.05,    # How fast to learn (lower = more careful, less overfitting)
    max_depth=5,           # Shallow trees = less overfitting
    subsample=0.8,         # Use 80% of training data per tree
    min_samples_leaf=5,
    random_state=42,
)

print("  ⏳ Training 300 boosting rounds (may take 30-60 seconds)...")
gb.fit(X_train, y_train)
gb_pred = gb.predict(X_test)

gb_r2   = r2_score(y_test, gb_pred)
gb_mae  = mean_absolute_error(y_test, gb_pred)
gb_rmse = mean_squared_error(y_test, gb_pred) ** 0.5

print(f"  ✅ Training complete!")
print(f"  📊 R²   = {gb_r2:.4f}  → model explains {gb_r2*100:.1f}% of variance")
print(f"  📊 MAE  = {gb_mae:.2f} years  → avg prediction error")
print(f"  📊 RMSE = {gb_rmse:.2f} years  → error penalising big mistakes")


# ═════════════════════════════════════════════════════════
# SECTION 8: MODEL COMPARISON
# ═════════════════════════════════════════════════════════

print("\n" + "=" * 55)
print("🏆 SECTION 8: Model Comparison")
print("=" * 55)

results = {
    'Linear Regression' : {'model': lr, 'R2': lr_r2, 'MAE': lr_mae, 'RMSE': lr_rmse, 'scaled': True},
    'Random Forest'     : {'model': rf, 'R2': rf_r2, 'MAE': rf_mae, 'RMSE': rf_rmse, 'scaled': False},
    'Gradient Boosting' : {'model': gb, 'R2': gb_r2, 'MAE': gb_mae, 'RMSE': gb_rmse, 'scaled': False},
}

best_name = max(results, key=lambda k: results[k]['R2'])

print(f"\n  {'Model':<22} {'R²':>8} {'MAE (yrs)':>12} {'RMSE (yrs)':>12}  Status")
print("  " + "-" * 65)
for name, m in results.items():
    medal = "🥇 BEST" if name == best_name else "      "
    print(f"  {name:<22} {m['R2']:>8.4f} {m['MAE']:>12.2f} {m['RMSE']:>12.2f}  {medal}")

print(f"""
  📖 HOW TO READ THESE NUMBERS:
  ─────────────────────────────────────────────────
  R²   → Closer to 1.0 = better
         0.90 = model explains 90% of lifespan differences
         Target for this project: R² > 0.70 ✅

  MAE  → Mean Absolute Error in YEARS
         MAE = 5.0 means predictions are off by ~5 years avg
         Lower is better

  RMSE → Root Mean Squared Error in YEARS
         Penalises BIG errors more than MAE
         Lower is better
  ─────────────────────────────────────────────────
""")

best_info  = results[best_name]
best_model = best_info['model']

print(f"  🥇 WINNER: {best_name}")
print(f"  📊 R² = {best_info['R2']:.4f} ({best_info['R2']*100:.1f}% variance explained)")
print(f"  📊 Predictions accurate to ±{best_info['MAE']:.1f} years on average")

if best_info['R2'] >= 0.80:
    print(f"  ✅ Excellent! R² > 0.80 — Very good for health prediction")
elif best_info['R2'] >= 0.70:
    print(f"  ✅ Good! R² > 0.70 — Meets project target")
elif best_info['R2'] >= 0.50:
    print(f"  ⚠  R² 0.50-0.70 — Acceptable for demo, improve with real data")
else:
    print(f"  ⚠  R² < 0.50 — Use real NHANES XPT data for better results")


# ═════════════════════════════════════════════════════════
# SECTION 9: CROSS VALIDATION
# ═════════════════════════════════════════════════════════

print("\n" + "=" * 55)
print("📊 SECTION 9: Cross Validation (Reliability Check)")
print("=" * 55)
print("""
  WHAT IS CROSS VALIDATION?
  → Split data into 5 equal parts (folds)
  → Train on 4 parts, test on 1 part
  → Repeat 5 times, each time a different part is the test
  → Average the 5 scores = true reliable accuracy
  → Prevents us from getting "lucky" with one split
""")

from sklearn.model_selection import cross_val_score

print("  ⏳ Running 5-fold cross validation on best model...")

cv_scores = cross_val_score(
    best_model, X, y,
    cv=5,
    scoring='r2',
    n_jobs=-1
)

print(f"\n  📊 Cross Validation R² scores (5 folds):")
for i, score in enumerate(cv_scores, 1):
    bar = "█" * int(score * 30)
    print(f"     Fold {i}: {score:.4f}  {bar}")

print(f"\n  📊 Mean CV R²  : {cv_scores.mean():.4f}")
print(f"  📊 Std  CV R²  : {cv_scores.std():.4f}")
print(f"  📊 Min  CV R²  : {cv_scores.min():.4f}")
print(f"  📊 Max  CV R²  : {cv_scores.max():.4f}")

if cv_scores.std() < 0.05:
    print(f"\n  ✅ Low variance — model is CONSISTENT across different data splits")
else:
    print(f"\n  ⚠  High variance — model results vary between splits")


# ═════════════════════════════════════════════════════════
# SECTION 10: RESIDUAL ANALYSIS
# ═════════════════════════════════════════════════════════

print("\n" + "=" * 55)
print("📉 SECTION 10: Residual Analysis")
print("=" * 55)
print("""
  WHAT ARE RESIDUALS?
  → Residual = Actual value − Predicted value
  → If model predicts 70 but real value is 75 → residual = +5
  → Good model: residuals randomly scattered around 0
  → Bad model: residuals show a pattern (model is missing something)
""")

# Use best model predictions
if best_name == 'Linear Regression':
    best_pred = lr_pred
else:
    best_pred = gb_pred if best_name == 'Gradient Boosting' else rf_pred

residuals = y_test.values - best_pred

print(f"  📊 Residual Statistics:")
print(f"     Mean residual  : {residuals.mean():+.3f} years  (close to 0 = unbiased)")
print(f"     Std residual   : {residuals.std():.3f} years")
print(f"     Min residual   : {residuals.min():.2f} years")
print(f"     Max residual   : {residuals.max():.2f} years")

# Residual distribution check
within_5  = np.mean(np.abs(residuals) <= 5) * 100
within_10 = np.mean(np.abs(residuals) <= 10) * 100
within_15 = np.mean(np.abs(residuals) <= 15) * 100

print(f"\n  📊 Prediction Accuracy:")
print(f"     Within ±5  years : {within_5:.1f}% of predictions")
print(f"     Within ±10 years : {within_10:.1f}% of predictions")
print(f"     Within ±15 years : {within_15:.1f}% of predictions")

if abs(residuals.mean()) < 1.0:
    print(f"\n  ✅ Mean residual near 0 — model is UNBIASED")
else:
    print(f"\n  ⚠  Mean residual not 0 — model may be slightly biased")


# ═════════════════════════════════════════════════════════
# SECTION 11: SHAP EXPLAINABILITY
# ═════════════════════════════════════════════════════════

print("\n" + "=" * 55)
print("🔍 SECTION 11: SHAP Explainability")
print("=" * 55)
print("""
  WHAT IS SHAP?
  → SHAP = SHapley Additive exPlanations
  → For each person, SHAP shows EXACTLY which habit
    added or removed years from their prediction
  → Example: "Your smoking removed 4.2 years"
             "Your sleep quality removed 1.8 years"
             "Your exercise added 2.1 years"
  → This is the core of Death Clock's Life Report Card!
""")

try:
    import shap
    print("  ⏳ Computing SHAP values (may take 20-40 seconds)...")

    # Use Random Forest for SHAP (TreeExplainer is fastest)
    rf_model   = results['Random Forest']['model']
    X_sample   = X_test.iloc[:min(300, len(X_test))]

    explainer   = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(X_sample)

    shap_importance = pd.DataFrame({
        'Feature'    : FEATURES,
        'SHAP_Impact': np.abs(shap_values).mean(axis=0)
    }).sort_values('SHAP_Impact', ascending=False)

    print(f"\n  📊 SHAP Feature Impact (years of life each habit affects):")
    print(f"  {'Rank':<5} {'Feature':<22} {'Avg Impact (yrs)':>18}  Bar")
    print("  " + "-" * 60)
    for i, row in enumerate(shap_importance.itertuples(), 1):
        bar = "█" * int(row.SHAP_Impact * 15)
        tag = " 😴" if row.Feature in sleep_cols else ""
        print(f"  {i:<5} {row.Feature:<22} {row.SHAP_Impact:>18.3f}  {bar}{tag}")

    # Save SHAP importance
    os.makedirs("deathclock_data/models", exist_ok=True)
    shap_importance.to_csv("deathclock_data/models/shap_importance.csv", index=False)
    print(f"\n  ✅ SHAP values saved → deathclock_data/models/shap_importance.csv")

except ImportError:
    print("  ⚠  SHAP not installed. Run: pip install shap")
    print("  🔧 Using Random Forest feature importance instead (already shown above)")
    shap_importance = rf_importance.rename(columns={'Importance': 'SHAP_Impact'})
    os.makedirs("deathclock_data/models", exist_ok=True)
    shap_importance.to_csv("deathclock_data/models/shap_importance.csv", index=False)


# ═════════════════════════════════════════════════════════
# SECTION 12: COUNTERFACTUAL ANALYSIS
# ═════════════════════════════════════════════════════════

print("\n" + "=" * 55)
print("💡 SECTION 12: Counterfactual Analysis (What-If)")
print("=" * 55)
print("""
  WHAT IS COUNTERFACTUAL ANALYSIS?
  → Take an average person
  → Change ONE bad habit to healthy
  → See how many years they gain
  → This is the "If you fix habit X → gain Y years" feature
    shown in the Death Clock Life Report Card
""")

# Build an "average person" from median values
avg_person = {col: float(X[col].median()) for col in FEATURES}
avg_df     = pd.DataFrame([avg_person])

# Predict baseline
if best_name == 'Linear Regression':
    baseline = float(lr.predict(scaler.transform(avg_df))[0])
else:
    baseline = float(best_model.predict(avg_df)[0])

print(f"  👤 Average person baseline prediction: {baseline:.1f} years\n")

# What-if scenarios — fix each bad habit
scenarios = {
    'Quit smoking (→ Never)'   : ('SmokingStatus',     0),
    'Sleep 7.5 hrs/night'      : ('SleepHours',        7.5),
    'Exercise 5 days/week'     : ('ExerciseDays',      5),
    'Healthy BMI (22)'         : ('BMI',               22.0),
    'Low alcohol (2/week)'     : ('AlcoholPerWeek',    2),
    'Low sugar (40g/day)'      : ('SugarGrams',        40),
    'No apnea (AHI=0)'         : ('AHI',               0),
    'Good oxygen (98.5%)'      : ('OxygenSaturation',  98.5),
    'Deep sleep 25%'           : ('DeepSleepPct',      25),
    'Low stress (2/10)'        : ('StressLevel',       2),
    'Normal BP (115 sys)'      : ('SystolicBP',        115),
}

print(f"  {'Scenario':<35} {'Ideal Value':>12} {'New Prediction':>15} {'Years Gained':>13}")
print("  " + "-" * 78)

cf_results = []
for scenario, (feature, ideal_val) in scenarios.items():
    if feature not in FEATURES:
        continue
    modified = avg_person.copy()
    modified[feature] = ideal_val
    mod_df = pd.DataFrame([modified])

    if best_name == 'Linear Regression':
        new_pred = float(lr.predict(scaler.transform(mod_df))[0])
    else:
        new_pred = float(best_model.predict(mod_df)[0])

    gain = new_pred - baseline
    emoji = "✅" if gain > 0 else "🔴"
    tag   = " 😴" if feature in sleep_cols else ""

    print(f"  {emoji} {scenario:<33} {ideal_val:>12.1f} "
          f"{new_pred:>15.1f} yrs  {gain:>+12.1f} yrs{tag}")

    cf_results.append({
        'Scenario'   : scenario,
        'Feature'    : feature,
        'IdealValue' : ideal_val,
        'NewLifespan': round(new_pred, 1),
        'YearsGained': round(gain, 2),
    })

# Best combo fix
print(f"\n  💡 BEST COMBO: Fix top 3 habits together:")
combo = avg_person.copy()
combo['SmokingStatus']   = 0     # Quit smoking
combo['SleepHours']      = 7.5   # Fix sleep
combo['ExerciseDays']    = 5     # Exercise
combo['AHI']             = 0     # Fix apnea
combo_df = pd.DataFrame([combo])
if best_name == 'Linear Regression':
    combo_pred = float(lr.predict(scaler.transform(combo_df))[0])
else:
    combo_pred = float(best_model.predict(combo_df)[0])
combo_gain = combo_pred - baseline
print(f"     Quit smoking + Fix sleep + Exercise 5x/week + No apnea")
print(f"     → Baseline: {baseline:.1f} yrs → New: {combo_pred:.1f} yrs → Gain: {combo_gain:+.1f} yrs")

# Save counterfactuals
pd.DataFrame(cf_results).to_csv(
    "deathclock_data/models/counterfactuals.csv", index=False
)


# ═════════════════════════════════════════════════════════
# SECTION 13: SAVE ALL MODELS
# ═════════════════════════════════════════════════════════

print("\n" + "=" * 55)
print("💾 SECTION 13: Saving All Models...")
print("=" * 55)

os.makedirs("deathclock_data/models", exist_ok=True)

# Save all 3 models
joblib.dump(lr,     "deathclock_data/models/model_linear.pkl")
joblib.dump(rf,     "deathclock_data/models/model_random_forest.pkl")
joblib.dump(gb,     "deathclock_data/models/model_gradient_boost.pkl")
joblib.dump(scaler, "deathclock_data/models/scaler.pkl")

# Save best model (web app uses this)
joblib.dump(best_model, "deathclock_data/models/best_model.pkl")

# Save feature list (web app must use same order!)
with open("deathclock_data/models/feature_columns.json", "w") as f:
    json.dump(FEATURES, f, indent=2)

# Save best model name (so web app knows which one)
with open("deathclock_data/models/best_model_name.txt", "w") as f:
    f.write(best_name)

# Save training summary
summary = {
    "best_model"      : best_name,
    "r2_score"        : round(best_info['R2'], 4),
    "mae_years"       : round(best_info['MAE'], 2),
    "rmse_years"      : round(best_info['RMSE'], 2),
    "cv_mean_r2"      : round(float(cv_scores.mean()), 4),
    "cv_std_r2"       : round(float(cv_scores.std()), 4),
    "training_rows"   : len(X_train),
    "test_rows"       : len(X_test),
    "features_used"   : FEATURES,
    "sleep_features"  : sleep_cols,
    "target"          : TARGET,
    "within_5yrs_pct" : round(within_5, 1),
    "within_10yrs_pct": round(within_10, 1),
}
with open("deathclock_data/models/training_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"""
  ✅ model_linear.pkl           ← Linear Regression
  ✅ model_random_forest.pkl    ← Random Forest (200 trees)
  ✅ model_gradient_boost.pkl   ← Gradient Boosting (300 rounds)
  ✅ best_model.pkl             ← {best_name} (winner)
  ✅ scaler.pkl                 ← StandardScaler (for web app)
  ✅ feature_columns.json       ← Feature order (for web app)
  ✅ best_model_name.txt        ← Which model won
  ✅ shap_importance.csv        ← SHAP feature impacts
  ✅ counterfactuals.csv        ← What-if analysis results
  ✅ training_summary.json      ← Full training report
""")


# ═════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═════════════════════════════════════════════════════════

print("=" * 55)
print("✅ STEP 3 COMPLETE — All Models Trained & Saved!")
print("=" * 55)
print(f"""
  ╔══════════════════════════════════════════════╗
  ║           TRAINING RESULTS SUMMARY           ║
  ╠══════════════════════════════════════════════╣
  ║  Best Model    : {best_name:<28}║
  ║  R² Score      : {best_info['R2']:.4f}  ({best_info['R2']*100:.1f}% explained)       ║
  ║  MAE           : {best_info['MAE']:.2f} years avg error              ║
  ║  RMSE          : {best_info['RMSE']:.2f} years                        ║
  ║  CV Mean R²    : {cv_scores.mean():.4f} (5-fold)                 ║
  ║  Training rows : {len(X_train):,}                            ║
  ║  Test rows     : {len(X_test):,}                             ║
  ║  Features used : {len(FEATURES)} (incl. {len([f for f in sleep_cols if f in FEATURES])} sleep features)         ║
  ║  Within ±5 yrs : {within_5:.1f}% of predictions             ║
  ╚══════════════════════════════════════════════╝

  📁 All files saved in: deathclock_data/models/

  ▶  NEXT STEP:
     streamlit run step4_app.py
     Opens Death Clock web app at: http://localhost:8501
""")
print("=" * 55 + "\n")