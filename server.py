# -*- coding: utf-8 -*-
"""
Serveur FastAPI WebSocket — réception et analyse live des trades.

Endpoints :
  WS  /trades            reçoit les trades JSON depuis bot.py
  GET /analyse/{id}      retourne l'analyse complète d'un client
  GET /stats             retourne le tableau stats de tous les clients (JSON)
  GET /                  healthcheck

Lancement : uvicorn server:app --reload --port 8000
"""

import io
import json
import sys

import numpy as np
import pandas as pd
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, PlainTextResponse

app = FastAPI(title="Trading Bot Server")


# ─────────────────────────────────────────────────────────────
# 1) DataFrame live
# ─────────────────────────────────────────────────────────────

COLUMNS = [
    "ClientId", "TradeId", "Actif", "Sens", "Volume",
    "EntryPrice", "ExitPrice", "Spread", "SL", "TP", "ModifSL",
    "EntryHoro", "ExitHoro", "ExitCom", "PnL", "Duration",
]

df_live = pd.DataFrame(columns=COLUMNS)

JOURS_ORDRE    = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
PRINT_EVERY    = 20   # résumé live toutes les N transactions
EXPORT_EVERY   = 200  # export Excel toutes les N transactions


# ─────────────────────────────────────────────────────────────
# 2) Utilitaire : loss streak
# ─────────────────────────────────────────────────────────────

def calcul_loss_streak(win_series: pd.Series) -> pd.Series:
    """Pour chaque trade, compte les pertes consécutives qui le précèdent."""
    streak, result = 0, []
    for w in win_series:
        result.append(streak)
        streak = streak + 1 if w == 0 else 0
    return pd.Series(result, index=win_series.index)


# ─────────────────────────────────────────────────────────────
# 3) Préparation du DataFrame
# ─────────────────────────────────────────────────────────────

def prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ClientId"]  = df["ClientId"].astype(str)
    df["TradeId"]   = pd.to_numeric(df["TradeId"],  errors="coerce")
    df["PnL"]       = pd.to_numeric(df["PnL"],      errors="coerce")
    df["Volume"]    = pd.to_numeric(df["Volume"],    errors="coerce")
    df["Spread"]    = pd.to_numeric(df["Spread"],    errors="coerce")
    df["ModifSL"]   = pd.to_numeric(df["ModifSL"],  errors="coerce").fillna(0)
    df["ExitHoro"]  = pd.to_datetime(df["ExitHoro"], errors="coerce")
    df["EntryHoro"] = pd.to_datetime(df["EntryHoro"], errors="coerce")

    df["client_id"] = df["ClientId"]
    df["win"]       = (df["PnL"] > 0).astype(int)
    df["hour"]      = df["ExitHoro"].dt.hour
    df["weekday"]   = df["ExitHoro"].dt.day_name()

    return df.sort_values(["client_id", "ExitHoro"])


# ─────────────────────────────────────────────────────────────
# 4) Calcul de toutes les stats par client
# ─────────────────────────────────────────────────────────────

def compute_stats(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retourne (stats, df_enrichi). Miroir exact de analysis_offline.py."""
    df = prepare_df(df_raw)
    if df.empty:
        return pd.DataFrame(), df

    stats = df.groupby("client_id")["PnL"].agg(["sum", "mean", "count"])
    stats["winrate (%)"] = df.groupby("client_id")["win"].mean() * 100

    df["loss_streak_before"] = (
        df.groupby("client_id")["win"]
          .apply(calcul_loss_streak)
          .reset_index(level=0, drop=True)
    )

    # Drawdown
    df["pnl_cum"]  = df.groupby("client_id")["PnL"].cumsum()
    df["pnl_peak"] = df.groupby("client_id")["pnl_cum"].cummax()
    df["drawdown"] = df["pnl_cum"] - df["pnl_peak"]
    stats["max_drawdown"] = df.groupby("client_id")["drawdown"].min()

    # Gain / perte moyens
    stats["avg_gain_if_win"]  = df[df["PnL"] > 0].groupby("client_id")["PnL"].mean()
    stats["avg_loss_if_loss"] = df[df["PnL"] < 0].groupby("client_id")["PnL"].mean()

    # Volatilité & Sharpe
    stats["volatilite"] = df.groupby("client_id")["PnL"].std()
    stats["Sharpe"]     = stats["mean"] / stats["volatilite"]

    # VaR 95 %
    stats["VaR_95"] = df.groupby("client_id")["PnL"].quantile(0.05)

    # Profit factor
    gains = df[df["PnL"] > 0].groupby("client_id")["PnL"].sum()
    pertes = df[df["PnL"] < 0].groupby("client_id")["PnL"].sum()
    stats["profit_factor"] = gains / pertes.abs()

    # Expectancy
    p_g = stats["winrate (%)"] / 100
    stats["expectancy"] = p_g * stats["avg_gain_if_win"] - (1 - p_g) * stats["avg_loss_if_loss"].abs()

    # Impact modif SL
    df["modif_sl_flag"]       = (df["ModifSL"] > 0).astype(int)
    stats["modif_rate (%)"]   = df.groupby("client_id")["modif_sl_flag"].mean() * 100
    stats["mean_pnl_modif"]   = df[df["modif_sl_flag"] == 1].groupby("client_id")["PnL"].mean()
    stats["mean_pnl_nonmodif"]= df[df["modif_sl_flag"] == 0].groupby("client_id")["PnL"].mean()
    stats["delta_modif"]      = stats["mean_pnl_modif"] - stats["mean_pnl_nonmodif"]

    # Psychologie (ratio volume après perte / gain)
    df = df.sort_values(["client_id", "ExitHoro"])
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

    # Aggro score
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
    wh = (df.groupby(["client_id", "is_first_half"])["win"].mean().unstack() * 100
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

    return stats, df


# ─────────────────────────────────────────────────────────────
# 5) Analyse détaillée d'un client (texte)
# ─────────────────────────────────────────────────────────────

def analyser_client(stats: pd.DataFrame, df: pd.DataFrame, client_id: str):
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
        print(f"Winrate 1ère moitié    : {s.get('winrate_first_half', float('nan')):.2f}%")
        print(f"Winrate 2ème moitié    : {s.get('winrate_second_half', float('nan')):.2f}%")
        print(f"Expectancy             : {s['expectancy']:.2f}")
        print(f"Profit factor          : {s['profit_factor']:.2f}")

        print("\n--- Risque & stabilité ---")
        print(f"Volatilité PnL         : {s['volatilite']:.2f}")
        print(f"Max drawdown           : {s['max_drawdown']:.2f}")
        print(f"VaR 95%                : {s['VaR_95']:.2f}")
        print(f"Sharpe                 : {s['Sharpe']:.3f}")
        print(f"Concentration top 5   : {s['pnl_concentration_top5']:.2f}")

        print("\n--- Taille & agressivité ---")
        print(f"Volume moyen           : {s['avg_volume']:.2f}")
        print(f"Volume max             : {s['max_volume']:.2f}")
        print(f"Aggro score            : {s['aggro_score']:.2f}")
        print(f"Gain moyen si gagnant  : {s['avg_gain_if_win']:.2f}")
        print(f"Perte moy si perdant   : {s['avg_loss_if_loss']:.2f}")

        print("\n--- Stop-loss ---")
        print(f"% trades modif SL      : {s['modif_rate (%)']:.2f}%")
        print(f"PnL moyen modifié      : {s['mean_pnl_modif']:.2f}")
        print(f"PnL moyen non modifié  : {s['mean_pnl_nonmodif']:.2f}")
        print(f"Delta (modif - non)    : {s['delta_modif']:.2f}")

        print("\n--- Psychologie ---")
        print(f"Ratio vol après PERTE  : {s['ratio_after_loss_mean']:.3f}")
        print(f"Proba augm après PERTE : {s['prob_increase_after_loss']:.3f}")
        print(f"Ratio vol après GAIN   : {s['ratio_after_win_mean']:.3f}")
        print(f"Proba augm après GAIN  : {s['prob_increase_after_win']:.3f}")

        print("\n--- Biais directionnel ---")
        print(f"Part LONG              : {s['long_ratio'] * 100:.2f}%")
        print(f"Trades : total={int(s['nb_trades_total'])} long={int(s['nb_trades_long'])} short={int(s['nb_trades_short'])}")
        print(f"Winrate LONG           : {s['winrate_long']:.2f}%")
        print(f"Winrate SHORT          : {s['winrate_short']:.2f}%")
        print(f"PnL LONG total         : {s['pnl_long_total']:.2f}")
        print(f"PnL SHORT total        : {s['pnl_short_total']:.2f}")

        print(f"\nPasse filtres Bot 2    : {bool(s['bot2_ok'])}")

    print("\nPnL par actif :")
    ac = d.groupby("Actif")["PnL"].agg(["count", "mean", "sum"]).rename(
        columns={"count": "nb", "mean": "pnl_moy", "sum": "pnl_total"})
    ac["winrate (%)"] = d.groupby("Actif")["win"].mean() * 100
    print(ac.sort_values("pnl_total", ascending=False))

    print("\nPnL moyen par heure :")
    print(d.groupby("hour")["PnL"].mean().sort_values(ascending=False))

    print("\nProbabilité de gain après k pertes :")
    for k in [1, 2, 3, 5, 10]:
        sous = d[d["loss_streak_before"] == k]
        if sous.empty:
            print(f"  après {k} pertes : données insuffisantes")
        else:
            print(f"  après {k} pertes : {sous['win'].mean() * 100:.2f}%")


# ─────────────────────────────────────────────────────────────
# 6) Endpoints
# ─────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "ok", "trades_reçus": len(df_live)}


@app.websocket("/trades")
async def ws_trades(ws: WebSocket):
    """Reçoit les trades JSON depuis bot.py et met à jour df_live."""
    global df_live
    await ws.accept()
    print("✅ Bot connecté")
    try:
        while True:
            msg   = await ws.receive_text()
            trade = json.loads(msg)
            row   = {col: trade.get(col) for col in COLUMNS}
            df_live.loc[len(df_live)] = row

            n = len(df_live)
            if n % PRINT_EVERY == 0:
                stats, df_e = compute_stats(df_live)
                pnl_total   = df_e["PnL"].sum()
                print(f"\n=== LIVE — {n} trades | PnL total : {pnl_total:.2f} ===")
                if not stats.empty:
                    top5 = stats.sort_values("sum", ascending=False).head(5)[
                        ["sum", "winrate (%)", "profit_factor", "expectancy"]]
                    print("TOP 5 clients :\n", top5)

            if n % EXPORT_EVERY == 0:
                stats, _ = compute_stats(df_live)
                if not stats.empty:
                    stats.to_excel("stats_clients.xlsx", index=True)
                    print("✅ Export Excel : stats_clients.xlsx")

    except WebSocketDisconnect:
        print("❌ Bot déconnecté")


@app.get("/analyse/{client_id}", response_class=PlainTextResponse)
def analyse(client_id: str):
    """Retourne l'analyse complète d'un client sous forme de texte."""
    if df_live.empty:
        return "Aucun trade reçu pour l'instant."
    stats, df_e = compute_stats(df_live)
    if client_id not in stats.index:
        return f"Client '{client_id}' introuvable (aucun trade enregistré)."

    buf        = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = buf
    try:
        analyser_client(stats, df_e, client_id)
    finally:
        sys.stdout = old_stdout
    return buf.getvalue()


@app.get("/stats")
def get_stats():
    """Retourne le tableau des stats de tous les clients en JSON."""
    if df_live.empty:
        return JSONResponse({"error": "Aucun trade reçu."}, status_code=404)
    stats, _ = compute_stats(df_live)
    return JSONResponse(stats.reset_index().to_dict(orient="records"))
