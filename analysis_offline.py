# -*- coding: utf-8 -*-
"""
Analyse offline des trades depuis un fichier CSV.
Même logique que server.py mais en mode batch — utile pour rejouer
un historique ou déboguer sans le serveur WebSocket.

Usage : python analysis_offline.py
Le fichier CSV attendu est 'trades.csv' (généré par bot.py).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CSV_FILE = "trades.csv"   # fichier produit par bot.py
CLIENT_A_ANALYSER = "CLT-001"  # modifie cet identifiant


# ─────────────────────────────────────────────────────────────
# Utilitaire : loss streak
# ─────────────────────────────────────────────────────────────

def calcul_loss_streak(win_series: pd.Series) -> pd.Series:
    streak, result = 0, []
    for w in win_series:
        result.append(streak)
        streak = streak + 1 if w == 0 else 0
    return pd.Series(result, index=win_series.index)


# ─────────────────────────────────────────────────────────────
# Chargement & préparation
# ─────────────────────────────────────────────────────────────

df = pd.read_csv(CSV_FILE)

df["client_id"] = df["Trade ID"].str.split("_").str[0] if "Trade ID" in df.columns else df["Client"].astype(str)
df["Horo1"]     = pd.to_datetime(df.get("Horo1", df.get("ExitHoro", df.get("Horo"))), errors="coerce")
df["PnL"]       = pd.to_numeric(df["PnL"], errors="coerce")

df["hour"]    = df["Horo1"].dt.hour
df["weekday"] = df["Horo1"].dt.day_name()
JOURS_ORDRE   = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

df = df.sort_values(["client_id", "Horo1"])


# ─────────────────────────────────────────────────────────────
# Stats par client
# ─────────────────────────────────────────────────────────────

stats = df.groupby("client_id")["PnL"].agg(["sum", "mean", "count"])

df["win"]             = (df["PnL"] > 0).astype(int)
stats["winrate (%)"]  = df.groupby("client_id")["win"].mean() * 100

df["loss_streak_before"] = (
    df.groupby("client_id")["win"]
      .apply(calcul_loss_streak)
      .reset_index(level=0, drop=True)
)

# Drawdown
df["pnl_cum"]     = df.groupby("client_id")["PnL"].cumsum()
df["pnl_peak"]    = df.groupby("client_id")["pnl_cum"].cummax()
df["drawdown"]    = df["pnl_cum"] - df["pnl_peak"]
stats["max_drawdown"] = df.groupby("client_id")["drawdown"].min()

# Gain / perte moyens
stats["avg_gain_if_win"]  = df[df["PnL"] > 0].groupby("client_id")["PnL"].mean()
stats["avg_loss_if_loss"] = df[df["PnL"] < 0].groupby("client_id")["PnL"].mean()

# Volatilité & Sharpe
stats["volatilite"] = df.groupby("client_id")["PnL"].std()
stats["Sharpe"]     = stats["mean"] / stats["volatilite"]

# VaR 95%
stats["VaR_95"] = df.groupby("client_id")["PnL"].quantile(0.05)

# Profit factor
stats["profit_factor"] = (
    df[df["PnL"] > 0].groupby("client_id")["PnL"].sum()
    / df[df["PnL"] < 0].groupby("client_id")["PnL"].sum().abs()
)

# Expectancy
p_g = stats["winrate (%)"] / 100
stats["expectancy"] = p_g * stats["avg_gain_if_win"] - (1 - p_g) * stats["avg_loss_if_loss"].abs()

# Impact modif SL
if "Modif SL" in df.columns:
    df["modif_sl_flag"]        = pd.to_numeric(df["Modif SL"], errors="coerce").gt(0).astype(int)
elif "ModifSL" in df.columns:
    df["modif_sl_flag"]        = pd.to_numeric(df["ModifSL"], errors="coerce").gt(0).astype(int)
else:
    df["modif_sl_flag"] = 0

stats["modif_rate (%)"]    = df.groupby("client_id")["modif_sl_flag"].mean() * 100
stats["mean_pnl_modif"]    = df[df["modif_sl_flag"] == 1].groupby("client_id")["PnL"].mean()
stats["mean_pnl_nonmodif"] = df[df["modif_sl_flag"] == 0].groupby("client_id")["PnL"].mean()
stats["delta_modif"]       = stats["mean_pnl_modif"] - stats["mean_pnl_nonmodif"]

# Psychologie
df["prev_win"]    = df.groupby("client_id")["win"].shift(1)
df["prev_volume"] = df.groupby("client_id")["Volume"].shift(1)

df.loc[df["prev_win"] == 0, "ratio_after_loss"] = df["Volume"] / df["prev_volume"]
df["increase_after_loss"] = np.nan
df.loc[(df["prev_win"] == 0) & (df["Volume"] >  df["prev_volume"]), "increase_after_loss"] = True
df.loc[(df["prev_win"] == 0) & (df["Volume"] <= df["prev_volume"]), "increase_after_loss"] = False

df.loc[df["prev_win"] == 1, "ratio_after_win"] = df["Volume"] / df["prev_volume"]
df["increase_after_win"] = np.nan
df.loc[(df["prev_win"] == 1) & (df["Volume"] >  df["prev_volume"]), "increase_after_win"] = True
df.loc[(df["prev_win"] == 1) & (df["Volume"] <= df["prev_volume"]), "increase_after_win"] = False

stats["ratio_after_loss_mean"]    = df.groupby("client_id")["ratio_after_loss"].mean()
stats["prob_increase_after_loss"] = df.groupby("client_id")["increase_after_loss"].mean()
stats["ratio_after_win_mean"]     = df.groupby("client_id")["ratio_after_win"].mean()
stats["prob_increase_after_win"]  = df.groupby("client_id")["increase_after_win"].mean()

# Profil agressivité
vol_s = df.groupby("client_id")["Volume"].agg(avg_volume="mean", max_volume="max")
vol_s["aggro_score"] = vol_s["max_volume"] / vol_s["avg_volume"]
stats[["avg_volume", "max_volume", "aggro_score"]] = vol_s

# Biais directionnel
n_total = df.groupby("client_id").size()
n_long  = df[df["Sens"] == "LONG"].groupby("client_id").size().reindex(n_total.index, fill_value=0)
stats["long_ratio"]      = n_long / n_total
stats["nb_trades_total"] = n_total
stats["nb_trades_long"]  = n_long
stats["nb_trades_short"] = n_total - n_long
stats["winrate_long"]    = df[df["Sens"] == "LONG"].groupby("client_id")["win"].mean().reindex(stats.index) * 100
stats["winrate_short"]   = df[df["Sens"] == "SHORT"].groupby("client_id")["win"].mean().reindex(stats.index) * 100
stats["pnl_long_total"]  = df[df["Sens"] == "LONG"].groupby("client_id")["PnL"].sum().reindex(stats.index, fill_value=0)
stats["pnl_short_total"] = df[df["Sens"] == "SHORT"].groupby("client_id")["PnL"].sum().reindex(stats.index, fill_value=0)

# Concentration top 5
def concentration(d):
    total = d["PnL"].sum()
    return np.nan if total == 0 else d["PnL"].sort_values(ascending=False).head(5).sum() / total
stats["pnl_concentration_top5"] = df.groupby("client_id").apply(concentration)

# Winrate 1ère / 2ème moitié
df["trade_rank"]      = df.groupby("client_id").cumcount()
df["n_trades_client"] = df.groupby("client_id")["trade_rank"].transform("max") + 1
df["is_first_half"]   = df["trade_rank"] < (df["n_trades_client"] / 2)
wh = (df.groupby(["client_id", "is_first_half"])["win"]
        .mean().unstack() * 100
        .rename(columns={False: "winrate_second_half", True: "winrate_first_half"}))
stats["winrate_first_half"]  = wh.get("winrate_first_half")
stats["winrate_second_half"] = wh.get("winrate_second_half")

# Filtres Bot 2
stats["bot2_ok"] = (
    (stats["count"] >= 30) &
    (stats["winrate (%)"] >= 60) &
    (stats["profit_factor"] > 1) &
    (stats["expectancy"] > 0)
)

# Export global
stats.to_excel("stats_clients.xlsx", index=True)
print(f"Export Excel : stats_clients.xlsx ({len(stats)} clients)")


# ─────────────────────────────────────────────────────────────
# Analyse détaillée d'un client
# ─────────────────────────────────────────────────────────────

def analyser_client(client_id: str):
    client_id = str(client_id)
    d = df[df["client_id"] == client_id].copy()
    if d.empty:
        print(f"Client {client_id} : aucun trade trouvé.")
        return

    print("\n" + "=" * 60)
    print(f"=== Analyse du client {client_id} ===")
    print("=" * 60)

    if client_id in stats.index:
        s = stats.loc[client_id]
        print("\n--- Performance générale ---")
        print(f"PnL total              : {s['sum']:.2f}")
        print(f"PnL moyen / trade      : {s['mean']:.2f}")
        print(f"Nombre de trades       : {int(s['count'])}")
        print(f"Winrate global         : {s['winrate (%)']:.2f}%")
        print(f"Expectancy             : {s['expectancy']:.2f}")
        print(f"Profit factor          : {s['profit_factor']:.2f}")

        print("\n--- Risque ---")
        print(f"Max drawdown           : {s['max_drawdown']:.2f}")
        print(f"VaR 95%                : {s['VaR_95']:.2f}")
        print(f"Sharpe                 : {s['Sharpe']:.3f}")

        print("\n--- Psychologie ---")
        print(f"Ratio vol après PERTE  : {s['ratio_after_loss_mean']:.3f}")
        print(f"Proba augm après PERTE : {s['prob_increase_after_loss']:.3f}")
        print(f"Ratio vol après GAIN   : {s['ratio_after_win_mean']:.3f}")
        print(f"Proba augm après GAIN  : {s['prob_increase_after_win']:.3f}")

        print("\n--- Biais directionnel ---")
        print(f"Part LONG              : {s['long_ratio'] * 100:.2f}%")
        print(f"Winrate LONG           : {s['winrate_long']:.2f}%")
        print(f"Winrate SHORT          : {s['winrate_short']:.2f}%")
        print(f"Passe filtres Bot 2    : {bool(s['bot2_ok'])}")

    print("\nProbabilité de gain après k pertes :")
    for k in [1, 2, 3, 5, 10]:
        sous = d[d["loss_streak_before"] == k]
        if sous.empty:
            print(f"  après {k} pertes : données insuffisantes")
        else:
            print(f"  après {k} pertes : {sous['win'].mean() * 100:.2f}%")

    # Courbe PnL cumulé
    plt.figure(figsize=(10, 4))
    plt.plot(d["Horo1"], d["pnl_cum"], linewidth=1.5)
    plt.title(f"Valeur liquidative — client {client_id}")
    plt.xlabel("Temps")
    plt.ylabel("PnL cumulé (€)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Export Excel individuel
    stats_client = pd.DataFrame(stats.loc[client_id]).T
    stats_client.to_excel(f"client_{client_id}.xlsx", index=False)
    print(f"Fichier Excel : client_{client_id}.xlsx")


analyser_client(CLIENT_A_ANALYSER)
