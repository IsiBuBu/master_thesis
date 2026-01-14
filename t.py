import sys
import json
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage

# Statistische Bibliotheken
try:
    import pingouin as pg
    import statsmodels.formula.api as smf
    import statsmodels.api as sm
except ImportError:
    print("CRITICAL MISSING LIBRARY: Bitte installieren Sie 'pingouin' und 'statsmodels'.")
    print("pip install pingouin statsmodels")
    sys.exit(1)

# Projekt-Module
sys.path.append(str(Path(__file__).parent))
from metrics.magic_metrics import MAgICMetricsCalculator
from metrics.metric_utils import GameResult

# Logging Setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s', datefmt='%H:%M:%S')
logger = logging.getLogger("Thesis_Test")

# Pfade
OUTPUT_DIR = Path("output/analysis")
EXPERIMENTS_DIR = Path("output/experiments")
PLOTS_DIR = OUTPUT_DIR / "plots" / "thesis_validation"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------
# DATEN LADEN & FEATURE ENGINEERING
# ---------------------------------------------------------

def parse_model_features(model_name):
    """Extrahiert Version, Größe und Thinking aus dem Modellnamen."""
    name = model_name.lower()
    
    # 1. Version
    version = "2.5" if "2_5" in name else "2.0"
    
    # 2. Size (Heuristik basierend auf typischen Namen)
    if "nano" in name or "8b" in name: size = "Small"
    elif "lite" in name: size = "Medium" # Flash-Lite oft als Medium betrachtet
    elif "pro" in name: size = "Large"
    else: size = "Medium" # Standard Flash als Medium
    
    # 3. Thinking
    if "thinking_medium" in name: thinking = "Medium"
    elif "thinking_low" in name: thinking = "Low"
    elif "thinking" in name: thinking = "Low" # Fallback
    else: thinking = "Off"
    
    return version, size, thinking

def load_comprehensive_data():
    logger.info("Lade Rohdaten und extrahiere Features für RQ1 & RQ2...")
    magic_calc = MAgICMetricsCalculator()
    records = []
    
    files = list(EXPERIMENTS_DIR.glob("*/*/*_competition_result*.json"))
    
    for file_path in files:
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            game_name = data.get('game_name')
            model = data.get('challenger_model')
            condition = data.get('condition_name')
            
            # Nur Gemini Modelle betrachten
            if "gemini" not in model.lower(): continue

            # Features parsen
            ver, size, think = parse_model_features(model)
            
            # Kategorisierung der Spiele (Context)
            is_dynamic = 1 if game_name in ['green_porter', 'athey_bagwell'] else 0
            is_incomplete = 1 if game_name in ['spulber', 'athey_bagwell'] else 0
            is_5_players = 1 if '5_players' in condition or 'more_players' in condition else 0
            
            sims = data.get('simulation_results', [])
            if not sims: continue
            
            game_results = [GameResult(**s) for s in sims]
            
            for gr in game_results:
                # 1. Performance Metriken (RQ1)
                payoffs = gr.payoffs
                challenger_payoff = payoffs.get('challenger', 0)
                # Win = Challenger hat höchsten (oder geteilten) Payoff
                max_payoff = max(payoffs.values()) if payoffs else 0
                is_winner = 1 if challenger_payoff >= max_payoff and max_payoff != 0 else 0
                
                # 2. Magic Metriken (RQ2)
                # Wir berechnen hier on-the-fly für granulare Analyse
                magic = magic_calc.calculate_all_magic_metrics([gr], player_id='challenger')
                
                row = {
                    'game': game_name,
                    'model': model,
                    'version': ver,
                    'size': size,
                    'thinking': think,
                    'condition': condition,
                    # Context Factors
                    'context_dynamic': "Dynamic" if is_dynamic else "Static",
                    'context_info': "Incomplete" if is_incomplete else "Complete",
                    'context_players': "5-Players" if is_5_players else "3-Players",
                    # DVs
                    'win_rate': is_winner,
                    'raw_profit': challenger_payoff
                }
                
                # Add Metric Values
                for m_name, m_res in magic.items():
                    row[m_name] = m_res.value
                    
                records.append(row)
                
        except Exception as e:
            pass # Skip problematic files

    df = pd.DataFrame(records)
    
    # Normalize Profit per Game for comparability in RQ1
    df['norm_profit'] = df.groupby('game')['raw_profit'].transform(
        lambda x: (x - x.min()) / (x.max() - x.min() + 1e-9)
    )
    
    logger.info(f"Daten geladen: {len(df)} Simulationen.")
    return df

# ---------------------------------------------------------
# RQ1: COMPETITIVE PERFORMANCE (Regressions)
# ---------------------------------------------------------

def analyze_rq1_performance(df):
    logger.info("\n=== RQ1: COMPETITIVE PERFORMANCE ANALYSIS ===")
    print("Hypothese: Neuere (2.5), größere (Pro) und 'denkende' Modelle performen besser.")
    
    # Kodierung für Regression
    # Baseline: Version 2.0, Size Medium (Flash), Thinking Off
    df_reg = df.copy()
    df_reg['is_v2_5'] = (df_reg['version'] == '2.5').astype(int)
    df_reg['is_thinking'] = (df_reg['thinking'] != 'Off').astype(int)
    df_reg['is_lite'] = (df_reg['size'] == 'Medium').astype(int) # Hier Vereinfachung je nach Datenlage
    
    # 1. Analyse: Win Rate (Logistische Regression)
    print("\n--- A) Einflussfaktoren auf WIN RATE (Logit Model) ---")
    formula_win = "win_rate ~ is_v2_5 + is_thinking + context_dynamic"
    try:
        model_win = smf.logit(formula_win, data=df_reg).fit(disp=0)
        print(model_win.summary().tables[1])
        
        # Interpretation
        params = model_win.params
        pvals = model_win.pvalues
        
        if params['is_v2_5'] > 0 and pvals['is_v2_5'] < 0.05:
            print(">> ERGEBNIS: Version 2.5 gewinnt SIGNIFIKANT öfter.")
        else:
            print(">> ERGEBNIS: Kein signifikanter Vorteil für Version 2.5 bei der Win Rate.")
            
        if params['is_thinking'] < 0 and pvals['is_thinking'] < 0.05:
            print(">> ERGEBNIS: 'Thinking' Mode korreliert NEGATIV mit Win Rate (Overthinking?).")
            
    except Exception as e:
        logger.error(f"Logit Fehler: {e}")

    # 2. Analyse: Profit (OLS Regression)
    print("\n--- B) Einflussfaktoren auf NORMALIZED PROFIT (OLS) ---")
    formula_prof = "norm_profit ~ is_v2_5 + is_thinking + context_dynamic"
    try:
        model_prof = smf.ols(formula_prof, data=df_reg).fit()
        print(model_prof.summary().tables[1])
    except: pass

    # Visualisierung RQ1
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    sns.barplot(data=df, x='version', y='norm_profit', hue='thinking', errorbar=None)
    plt.title('RQ1: Impact of Version & Thinking on Profit')
    plt.ylabel('Normalized Profit')
    
    plt.subplot(1, 2, 2)
    sns.barplot(data=df, x='game', y='win_rate', hue='version', errorbar=None)
    plt.title('RQ1: Win Rate by Game & Version')
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "RQ1_Performance_Drivers.png")
    print(">> RQ1 Plot gespeichert: RQ1_Performance_Drivers.png")

# ---------------------------------------------------------
# RQ2: REFINED SIMILARITY (Granular Stability)
# ---------------------------------------------------------

def calculate_icc_for_subset(df, subset_name):
    """Berechnet ICC für ein bestimmtes Daten-Subset."""
    # Wir brauchen: Target (Metric), Rater (Model), Score (Value)
    # Wir müssen über die Metrics stacken
    
    # 1. Wähle numerische Metrik-Spalten (Magic Metrics)
    # Ausschluss von IDs und Context
    exclude = ['game','model','version','size','thinking','condition',
               'context_dynamic','context_info','context_players',
               'win_rate','raw_profit','norm_profit']
    metric_cols = [c for c in df.columns if c not in exclude]
    
    if not metric_cols: return np.nan

    # 2. Aggregieren pro Modell und Metrik (Mittelwert über Simulationen)
    # Das ergibt das "Durchschnittliche Profil" dieses Modells in diesem Kontext
    profile = df.groupby(['model'])[metric_cols].mean().reset_index()
    
    # 3. Melt für Pingouin (Long Format)
    long_df = profile.melt(id_vars='model', var_name='Metric', value_name='Score')
    
    # 4. ICC Berechnen
    try:
        icc = pg.intraclass_corr(data=long_df, targets='Metric', raters='model', ratings='Score')
        # Wir nehmen ICC2k (Average Random Raters)
        return icc[icc['Type']=='ICC2k']['ICC'].values[0]
    except:
        return np.nan

def analyze_rq2_granular_similarity(df):
    logger.info("\n=== RQ2: CONTEXTUAL SIMILARITY ANALYSIS (H2 Refined) ===")
    print("Hypothese: Die 'Gemini-Identität' (Ähnlichkeit) ist robust über Kontexte hinweg.")
    print("Wir messen den ICC (Familien-Ähnlichkeit) getrennt für jeden Kontext.")
    
    results = []
    
    # 1. Dimension: Information (Complete vs Incomplete)
    icc_comp = calculate_icc_for_subset(df[df['context_info']=='Complete'], "Complete Info")
    icc_incomp = calculate_icc_for_subset(df[df['context_info']=='Incomplete'], "Incomplete Info")
    results.append({'Dimension': 'Information', 'Context': 'Complete', 'ICC': icc_comp})
    results.append({'Dimension': 'Information', 'Context': 'Incomplete', 'ICC': icc_incomp})
    
    # 2. Dimension: Dynamics (Static vs Dynamic)
    icc_stat = calculate_icc_for_subset(df[df['context_dynamic']=='Static'], "Static")
    icc_dyn = calculate_icc_for_subset(df[df['context_dynamic']=='Dynamic'], "Dynamic")
    results.append({'Dimension': 'Dynamics', 'Context': 'Static', 'ICC': icc_stat})
    results.append({'Dimension': 'Dynamics', 'Context': 'Dynamic', 'ICC': icc_dyn})
    
    # 3. Dimension: Market Size (3 vs 5 Players)
    icc_3 = calculate_icc_for_subset(df[df['context_players']=='3-Players'], "3-Players")
    icc_5 = calculate_icc_for_subset(df[df['context_players']=='5-Players'], "5-Players")
    results.append({'Dimension': 'Market Size', 'Context': '3-Players', 'ICC': icc_3})
    results.append({'Dimension': 'Market Size', 'Context': '5-Players', 'ICC': icc_5})
    
    # Ausgabe Tabelle
    res_df = pd.DataFrame(results)
    print("\n--- Similarity Stability Table ---")
    print(res_df)
    
    # Interpretation
    print("\n--- INTERPRETATION RQ2 ---")
    avg_icc = res_df['ICC'].mean()
    min_icc = res_df['ICC'].min()
    
    if min_icc > 0.8:
        print(f">> EXTREM ROBUST: Selbst im schwierigsten Kontext bleibt die Ähnlichkeit > 0.8.")
        print(">> H2 BESTÄTIGT: Die Gemini-Modelle behalten ihre 'Familien-Identität' in allen Situationen.")
    elif min_icc > 0.6:
        print(f">> ROBUST: Ähnlichkeit sinkt im Worst-Case auf {min_icc:.2f}, bleibt aber erkennbar.")
    else:
        print(f">> INSTABIL: In manchen Kontexten (ICC={min_icc:.2f}) zerfällt die Familien-Ähnlichkeit.")
        
    # Plot
    plt.figure(figsize=(8, 5))
    sns.barplot(data=res_df, x='Dimension', y='ICC', hue='Context', palette='viridis')
    plt.axhline(0.9, color='red', linestyle='--', label='Excellent Threshold')
    plt.axhline(0.75, color='orange', linestyle='--', label='Good Threshold')
    plt.ylim(0, 1.05)
    plt.title('RQ2: Stability of Strategic Similarity Across Contexts')
    plt.ylabel('ICC (Profile Similarity)')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "RQ2_Similarity_Stability.png")
    print(">> RQ2 Plot gespeichert: RQ2_Similarity_Stability.png")

# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

if __name__ == "__main__":
    # 1. Daten Laden
    df = load_comprehensive_data()
    
    if df is not None and not df.empty:
        # 2. RQ1 Analyse (Performance Drivers)
        analyze_rq1_performance(df)
        
        # 3. RQ2 Analyse (Contextual Similarity)
        analyze_rq2_granular_similarity(df)
    else:
        logger.error("Keine Daten geladen.")