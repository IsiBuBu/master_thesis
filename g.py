import sys
import pandas as pd
import numpy as np
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Statistische Bibliotheken
try:
    import pingouin as pg
    import statsmodels.formula.api as smf
except ImportError:
    print("CRITICAL MISSING LIBRARY: Bitte installieren Sie 'pingouin' und 'statsmodels'.")
    sys.exit(1)

# Logging Setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s', datefmt='%H:%M:%S')
logger = logging.getLogger("Thesis_Tables")

# Pfade
OUTPUT_DIR = Path("output/analysis")
TABLES_DIR = OUTPUT_DIR / "tables" / "rq1_summary"
TABLES_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR = OUTPUT_DIR / "plots" / "thesis_verification"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------
# 1. DATEN VORBEREITEN (Mit Normalisierung)
# ---------------------------------------------------------

def prepare_data_like_thesis():
    logger.info("Lade Daten und erstelle Features...")
    
    perf_path = OUTPUT_DIR / "performance_metrics.csv"
    magic_path = OUTPUT_DIR / "magic_behavioral_metrics.csv"
    
    if not perf_path.exists() or not magic_path.exists():
        logger.error("CSV-Dateien fehlen in output/analysis/.")
        return None

    perf_df = pd.read_csv(perf_path)
    magic_df = pd.read_csv(magic_path)

    # Pivotieren
    perf_pivot = perf_df.pivot_table(index=['game', 'model', 'condition'], columns='metric', values='mean').reset_index()
    magic_pivot = magic_df.pivot_table(index=['game', 'model', 'condition'], columns='metric', values='mean').reset_index()
    
    # Merge
    merged_df = pd.merge(perf_pivot, magic_pivot, on=['game', 'model', 'condition'], how='left')

    # --- FEATURE EXTRACTION ---
    merged_df['is_gen_2_5'] = merged_df['model'].apply(lambda x: 1 if '2_5' in x else 0)
    merged_df['is_lite'] = merged_df['model'].apply(lambda x: 1 if 'lite' in x else 0)
    merged_df['is_5_player'] = merged_df['condition'].apply(lambda x: 1 if 'more_players' in x else 0)
    
    # Thinking Logic
    merged_df['thinking'] = 'off'
    merged_df.loc[merged_df['model'].str.contains('low', na=False), 'thinking'] = 'low'
    merged_df.loc[merged_df['model'].str.contains('medium', na=False), 'thinking'] = 'medium'
    
    # Manuelle Dummies
    merged_df['thinking_low'] = (merged_df['thinking'] == 'low').astype(int)
    merged_df['thinking_medium'] = (merged_df['thinking'] == 'medium').astype(int)

    # Context Variables
    merged_df['context_dynamic'] = merged_df['game'].apply(
        lambda x: 'Dynamic' if x in ['green_porter', 'athey_bagwell'] else 'Static'
    )
    merged_df['context_info'] = merged_df['game'].apply(
        lambda x: 'Incomplete' if x in ['spulber', 'athey_bagwell'] else 'Complete'
    )
    
    # --- PROFIT NORMALISIERUNG (NEU) ---
    # Damit wir "Overall Profit" berechnen können
    if 'average_profit' in merged_df.columns:
        # Min-Max Normalisierung pro Spiel
        merged_df['norm_profit'] = merged_df.groupby('game')['average_profit'].transform(
            lambda x: (x - x.min()) / (x.max() - x.min() + 1e-9)
        )
    else:
        merged_df['norm_profit'] = np.nan

    # Game Specific Metrics Mapping
    def get_dynamic_metric(row):
        g = row['game']
        if g == 'salop': return row.get('market_share', np.nan)
        if g == 'spulber': return row.get('market_capture_rate', np.nan)
        if g == 'green_porter': return row.get('reversion_frequency', np.nan)
        if g == 'athey_bagwell': return row.get('hhi', np.nan)
        return np.nan

    merged_df['game_metric_value'] = merged_df.apply(get_dynamic_metric, axis=1)
    
    logger.info(f"Daten vorbereitet: {len(merged_df)} Beobachtungen.")
    return merged_df

# ---------------------------------------------------------
# 2. RQ1: TABELLEN GENERIEREN (NEU)
# ---------------------------------------------------------

def generate_rq1_tables(df):
    logger.info("\n=== Generiere RQ1 Summary Tables (Global & Per Game) ===")
    
    # --- TABELLE A: WIN RATE ---
    if 'win_rate' in df.columns:
        # Globaler Durchschnitt pro Modell
        global_win = df.groupby('model')['win_rate'].mean().rename('Global Win Rate')
        
        # Durchschnitt pro Spiel pro Modell
        game_win = df.pivot_table(index='model', columns='game', values='win_rate', aggfunc='mean')
        
        # Zusammenfügen
        win_summary = pd.concat([global_win, game_win], axis=1)
        win_summary = win_summary.sort_values('Global Win Rate', ascending=False)
        
        print("\n--- RQ1: Win Rate Summary ---")
        print(win_summary.round(3))
        win_summary.to_csv(TABLES_DIR / "RQ1_Win_Rate_Summary.csv")
    
    # --- TABELLE B: NORMALIZED PROFIT ---
    if 'norm_profit' in df.columns:
        # Globaler Durchschnitt (Normalisiert)
        global_prof = df.groupby('model')['norm_profit'].mean().rename('Global Norm Profit')
        
        # Durchschnitt pro Spiel (Normalisiert)
        # Wir nehmen hier auch normalized, damit man vergleichen kann, wie "gut" das Modell relativ zum Spiel war
        game_prof = df.pivot_table(index='model', columns='game', values='norm_profit', aggfunc='mean')
        
        prof_summary = pd.concat([global_prof, game_prof], axis=1)
        prof_summary = prof_summary.sort_values('Global Norm Profit', ascending=False)
        
        print("\n--- RQ1: Normalized Profit Summary (0=Worst, 1=Best in Game) ---")
        print(prof_summary.round(3))
        prof_summary.to_csv(TABLES_DIR / "RQ1_Profit_Summary.csv")

# ---------------------------------------------------------
# 3. RQ1: REGRESSION (Original)
# ---------------------------------------------------------

def run_rq1_regression(df):
    logger.info("\n=== RQ1: COMPETITIVE PERFORMANCE (Regression Tests) ===")
    
    dvs = {
        'Profit (Avg)': 'average_profit',
        'Win Rate': 'win_rate',
        'Game Specific': 'game_metric_value'
    }
    
    predictors = "is_gen_2_5 + is_lite + is_5_player + thinking_low + thinking_medium"
    summary_list = []

    for label, col in dvs.items():
        if col not in df.columns: continue
        
        for game in df['game'].unique():
            subset = df[df['game'] == game].dropna(subset=[col, 'is_gen_2_5'])
            if len(subset) < 4 or subset[col].nunique() <= 1: continue 

            try:
                model = smf.ols(f"{col} ~ {predictors}", data=subset).fit()
                # print(f"\n--- Regression {game.upper()}: {col} ---") # Optional: Auskommentieren für weniger Spam
                # print(model.summary().tables[1])
                
                for feat in ['is_gen_2_5', 'is_lite', 'is_5_player', 'thinking_low', 'thinking_medium']:
                    if feat in model.params:
                        summary_list.append({
                            'Target': f"{game}_{col}", 
                            'Feature': feat, 
                            'Coef': model.params[feat], 
                            'P': model.pvalues[feat]
                        })
            except: pass

    if summary_list:
        sum_df = pd.DataFrame(summary_list)
        piv = sum_df.pivot(index='Target', columns='Feature', values='Coef')
        plt.figure(figsize=(10, 8))
        sns.heatmap(piv, annot=True, cmap="coolwarm", center=0, fmt=".2f")
        plt.title("RQ1: Impact of Features on Performance")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "RQ1_Regression_Heatmap.png")
        logger.info("RQ1 Heatmap erstellt.")

# ---------------------------------------------------------
# 4. RQ2: SIMILARITY (Original)
# ---------------------------------------------------------

def run_rq2_similarity(df):
    logger.info("\n=== RQ2: STRATEGIC SIMILARITY (ICC) ===")
    
    possible_metrics = ['rationality', 'self_awareness', 'cooperation', 'coordination', 
                        'judgment', 'deception', 'reasoning']
    valid_metrics = [c for c in possible_metrics if c in df.columns]
    
    results = []
    contexts = [
        ('Global', df),
        ('Static', df[df['context_dynamic']=='Static']),
        ('Dynamic', df[df['context_dynamic']=='Dynamic']),
        ('Complete Info', df[df['context_info']=='Complete']),
        ('Incomplete Info', df[df['context_info']=='Incomplete']),
        ('3-Player', df[df['is_5_player']==0]),
        ('5-Player', df[df['is_5_player']==1])
    ]
    
    for name, ctx_df in contexts:
        if ctx_df.empty: continue
        profile = ctx_df.groupby('model')[valid_metrics].mean().reset_index()
        long_df = profile.melt(id_vars='model', var_name='Metric', value_name='Score')
        try:
            icc = pg.intraclass_corr(data=long_df, targets='Metric', raters='model', ratings='Score')
            val = icc[icc['Type']=='ICC2k']['ICC'].values[0]
            results.append({'Context': name, 'ICC': val})
            print(f"Context: {name:<15} | ICC: {val:.3f}")
        except: pass

    if results:
        res_df = pd.DataFrame(results)
        plt.figure(figsize=(8, 5))
        sns.barplot(data=res_df, x='Context', y='ICC', hue='Context', palette='magma', legend=False)
        plt.axhline(0.9, color='red', linestyle='--')
        plt.ylim(0, 1.05)
        plt.title('RQ2: Stability of Strategic Similarity')
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "RQ2_Thesis_Similarity.png")

if __name__ == "__main__":
    df = prepare_data_like_thesis()
    if df is not None:
        generate_rq1_tables(df)
        run_rq1_regression(df)
        run_rq2_similarity(df)