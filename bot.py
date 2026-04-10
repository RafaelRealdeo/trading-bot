# -*- coding: utf-8 -*-
"""
Bot de trading — simulation multi-clients / multi-trades.
Chaque client reçoit un profil de risque et un profil temporel.
Chaque trade est exécuté dans un thread dédié avec données de marché réelles.
Les trades clôturés sont envoyés en temps réel au serveur FastAPI (WebSocket)
et exportés en CSV en fin de session.

Lancement : python bot.py
Prérequis  : server.py doit tourner sur ws://localhost:8000/trades
"""

import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import pandas as pd
import requests
import websocket  # pip install websocket-client
from bs4 import BeautifulSoup

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)

# --- configuration ---

WS_SERVER = "ws://localhost:8000/trades"  # adresse du serveur FastAPI

N_CLIENTS  = 10    # nombre de clients à simuler
MAX_WORKERS = 10   # threads simultanés
MAX_TRADE_DURATION = 15 * 60  # durée max d'un trade en secondes (15 min)


# ─────────────────────────────────────────────────────────────
# WebSocket : envoi d'un trade clôturé au serveur
# ─────────────────────────────────────────────────────────────

def send_trade_ws(payload: dict):
    """Envoie un trade clôturé au serveur FastAPI via WebSocket.
    Si le serveur est injoignable, l'erreur est logguée sans interrompre le bot.
    """
    try:
        ws = websocket.create_connection(WS_SERVER, timeout=3)
        ws.send(json.dumps(payload, default=str))
        ws.close()
    except Exception as e:
        print(f"[WS] Envoi échoué (serveur injoignable ?) : {e}")


# ─────────────────────────────────────────────────────────────
# Helpers scraping HTML
# ─────────────────────────────────────────────────────────────

def _get_text_by_id(soup, element_id, label_err):
    el = soup.find(id=element_id)
    if el is None:
        raise ValueError(f"Sélecteur introuvable : {label_err} (id='{element_id}')")
    return el.text.strip()


def _get_text_by_field(soup, field_name):
    el = soup.find(attrs={"data-field": field_name})
    if el is None:
        raise ValueError(f"Champ data-field='{field_name}' introuvable.")
    return el.text.strip()


# ─────────────────────────────────────────────────────────────
# Données de marché : volatilité (myfxbook) et cours (IG)
# ─────────────────────────────────────────────────────────────

def vol_provider(actif: str, profil: str) -> float:
    """Récupère la volatilité en pips depuis myfxbook selon le profil client."""
    url = f"https://www.myfxbook.com/forex-market/volatility?rand={random.random()}"
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0", "DNT": "1"}, timeout=8)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    scale = {"HF": "5", "DAY": "1440", "SWING": "43200"}[profil]
    ids   = {"EURUSD": f"EURUSDTimeScale{scale}",
             "EURGBP": f"EURGBPTimeScale{scale}",
             "GBPUSD": f"GBPUSDTimeScale{scale}"}

    if actif not in ids:
        raise ValueError(f"Actif inconnu : {actif}")
    return float(_get_text_by_id(soup, ids[actif], f"myfxbook {profil} {actif}"))


def spot_provider(actif: str, data: str) -> float:
    """Récupère le cours ask, bid ou spread depuis IG Markets."""
    urls = {
        "EURUSD": "https://www.ig.com/fr/forex/marches-forex/spot-eur-usd",
        "EURGBP": "https://www.ig.com/fr/forex/marches-forex/spot-eur-gbp",
        "GBPUSD": "https://www.ig.com/fr/forex/marches-forex/spot-gbp-usd",
    }
    if actif not in urls:
        raise ValueError(f"Actif inconnu pour IG : {actif}")

    resp = requests.get(
        f"{urls[actif]}?rand={random.random()}",
        headers={"User-Agent": "Mozilla/5.0", "DNT": "1"},
        timeout=8,
    )
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    ask = float(_get_text_by_field(soup, "OFR"))
    bid = float(_get_text_by_field(soup, "BID"))

    if data == "cours_achat":
        return ask
    if data == "cours_vente":
        return bid
    if data == "spread":
        return round((ask - bid) * 1e4, 1)
    raise ValueError(f"Type de data IG inconnu : {data}")


# ─────────────────────────────────────────────────────────────
# Mid prices initiaux (pour conversion PnL en EUR)
# ─────────────────────────────────────────────────────────────

ask_EURUSD = spot_provider("EURUSD", "cours_achat")
bid_EURUSD = spot_provider("EURUSD", "cours_vente")
mid_EURUSD = (ask_EURUSD + bid_EURUSD) / 2

ask_EURGBP = spot_provider("EURGBP", "cours_achat")
bid_EURGBP = spot_provider("EURGBP", "cours_vente")
mid_EURGBP = (ask_EURGBP + bid_EURGBP) / 2

ask_GBPUSD = spot_provider("GBPUSD", "cours_achat")
bid_GBPUSD = spot_provider("GBPUSD", "cours_vente")
mid_GBPUSD = (ask_GBPUSD + bid_GBPUSD) / 2


# ─────────────────────────────────────────────────────────────
# Calcul PnL en EUR
# ─────────────────────────────────────────────────────────────

def compute_pnl(sens: str, p1: float, p2: float, actif: str, nb_lots: float) -> float:
    """Calcule le PnL en EUR d'un trade clôturé."""
    pips = round((p2 - p1) * 1e4, 1) if sens == "LONG" else round((p1 - p2) * 1e4, 1)
    pnl_ccy2 = pips * 10 * nb_lots

    if actif in ("EURUSD", "GBPUSD"):
        return round(pnl_ccy2 / mid_EURUSD, 2)
    if actif == "EURGBP":
        return round(pnl_ccy2 / mid_EURGBP, 2)
    raise ValueError(f"Actif non géré pour conversion PnL : {actif}")


# ─────────────────────────────────────────────────────────────
# Fabrique de clients
# ─────────────────────────────────────────────────────────────

def make_client(id_client: int) -> dict:
    """Génère un client avec un profil de risque et temporel aléatoires."""
    return {
        "id":      f"CLT-{id_client:03d}",
        "risque":  random.choice(["TOCARD", "TOC-TRADER", "TRADER"]),
        "profil":  random.choices(["HF", "DAY", "SWING"], weights=[0.1, 0.4, 0.5], k=1)[0],
        "capital": round(random.uniform(200, 10_000), 2),
    }


# ─────────────────────────────────────────────────────────────
# Exécution d'un trade
# ─────────────────────────────────────────────────────────────

def run_trade(actif: str, profil_client: str, risque_client: str,
              capital: float, id_client: str) -> pd.DataFrame | None:
    """Lance, suit et clôture un trade. Envoie le résultat au serveur WebSocket."""
    print(f"\n[{id_client}] Lancement trade {actif}")
    time.sleep(1)

    # Money management
    mm_client = random.choice(["FIXE", "VARIABLE"])
    ratios = {"TOCARD": (1.0, 0.7, 1.0), "TOC-TRADER": (0.2, 0.1, 0.3), "TRADER": (0.1, 0.05, 0.15)}
    r_fix, r_lo, r_hi = ratios[risque_client]
    montant = round(r_fix * capital, 2) if mm_client == "FIXE" else round(random.uniform(r_lo, r_hi) * capital, 2)

    levier    = 100
    taille_pos = montant * levier
    volume    = round(taille_pos / 100_000, 2)

    sl_modif_compteur = 0
    sens = random.choice(["LONG", "SHORT"])

    entry_price = spot_provider(actif, "cours_achat" if sens == "LONG" else "cours_vente")
    spread      = spot_provider(actif, "spread")

    vol = vol_provider(actif, profil_client) / 1e4  # pips → prix

    # Probabilités SL/TP selon profil de risque
    P_sltp, P_modif = {"TOCARD": (0.2, 0.8), "TOC-TRADER": (0.7, 0.5), "TRADER": (1.0, 0.05)}[risque_client]

    sl, tp = None, None
    if random.uniform(0, 1) <= P_sltp:
        r3 = round(random.uniform(1, 3), 2)
        if sens == "LONG":
            tp = round(entry_price + vol * r3, 5)
            sl_offset = random.uniform(0.1, 0.8) if random.uniform(0, 1) <= P_modif else 1.0
            sl = round(entry_price - sl_offset * vol, 5)
            if sl_offset != 1.0:
                sl_modif_compteur += 1
        else:
            tp = round(entry_price - vol * r3, 5)
            sl_offset = random.uniform(0.1, 0.8) if random.uniform(0, 1) <= P_modif else 1.0
            sl = round(entry_price + sl_offset * vol, 5)
            if sl_offset != 1.0:
                sl_modif_compteur += 1

    # Timeframe de sortie (si pas de SL/TP)
    if sl is None:
        timeframe = {"HF": random.uniform(0, 5), "DAY": random.uniform(5, 10), "SWING": random.uniform(5, 10)}[profil_client]
    else:
        timeframe = {"HF": 5, "DAY": 1440, "SWING": 43200}[profil_client]

    # ── Boucle de suivi du trade ──
    entry_horo = pd.Timestamp.now().floor("s")
    start_time = time.time()
    price      = entry_price
    comment    = ""

    while True:
        if time.time() - start_time > MAX_TRADE_DURATION:
            comment = "Temps maximum atteint"
            break

        price = spot_provider(actif, "cours_vente" if sens == "LONG" else "cours_achat")

        if sl is not None and tp is not None:
            if sens == "LONG":
                if price <= sl: comment = "SL touché"; break
                if price >= tp: comment = "TP touché"; break
            else:
                if price >= sl: comment = "SL touché"; break
                if price <= tp: comment = "TP touché"; break

        duration = (pd.Timestamp.now().floor("s") - entry_horo).total_seconds() / 60.0
        if duration >= timeframe:
            comment = "Timeframe atteint"
            break

        pnl_latent  = compute_pnl(sens, entry_price, price, actif, volume)
        vl          = round(capital + pnl_latent, 2)
        used_margin = round(taille_pos / levier, 2)
        nv_marge    = round((vl / used_margin) * 100) if used_margin else 9999
        if nv_marge < 120:
            comment = "Niveau de marge minimum atteint"
            break

        time.sleep(1)

    # ── Clôture ──
    exit_horo    = pd.Timestamp.now().floor("s")
    exit_price   = price
    pnl_final    = compute_pnl(sens, entry_price, exit_price, actif, volume)
    pips_final   = round((exit_price - entry_price) * 1e3, 1) if sens == "LONG" else round((entry_price - exit_price) * 1e3, 1)
    trade_id     = f"{id_client}-{actif}-{int(time.time())}"
    duration_min = round((exit_horo - entry_horo).total_seconds() / 60.0, 2)

    # ── Envoi WebSocket ──
    payload = {
        "ClientId":   str(id_client),
        "TradeId":    int(time.time() * 1000),
        "Actif":      actif,
        "Sens":       sens,
        "Volume":     volume,
        "EntryPrice": entry_price,
        "ExitPrice":  exit_price,
        "Spread":     spread,
        "SL":         sl,
        "TP":         tp,
        "ModifSL":    sl_modif_compteur,
        "EntryHoro":  entry_horo.isoformat(),
        "ExitHoro":   exit_horo.isoformat(),
        "ExitCom":    comment,
        "PnL":        pnl_final,
        "Duration":   duration_min,
    }
    send_trade_ws(payload)

    # ── Relevé CSV ──
    trade_df = pd.DataFrame({
        "TradeID":     [trade_id, trade_id],
        "Client":      [id_client, id_client],
        "Profil":      [profil_client, ""],
        "Volume":      [volume, ""],
        "Horo":        [entry_horo, exit_horo],
        "Actif":       [actif, ""],
        "Sens":        [sens, ""],
        "Entrée":      [entry_price, ""],
        "Sortie":      ["", exit_price],
        "PIPS":        ["", pips_final],
        "PNL":         ["", pnl_final],
        "Commentaire": ["", comment],
    })
    print(f"[{id_client}] Trade clôturé — {comment} | PnL {pnl_final:+.2f} EUR")
    return trade_df


# ─────────────────────────────────────────────────────────────
# Worker threadé : 1 thread = 1 trade (client × actif)
# ─────────────────────────────────────────────────────────────

def job_trade(client: dict, actif: str) -> pd.DataFrame | None:
    print(datetime.now().strftime("%H:%M:%S"), "START", client["id"], actif)
    time.sleep(random.uniform(0, 0.3))  # jitter anti-rafale
    try:
        result = run_trade(
            actif         = actif,
            profil_client = client["profil"],
            risque_client = client["risque"],
            capital       = client["capital"],
            id_client     = client["id"],
        )
        print(datetime.now().strftime("%H:%M:%S"), "END  ", client["id"], actif)
        return result
    except Exception as e:
        print(datetime.now().strftime("%H:%M:%S"), "ERR  ", client["id"], actif, repr(e))
        return None


# ─────────────────────────────────────────────────────────────
# Point d'entrée
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Démarrage de la simulation de trading\n")

    clients = [make_client(i + 1) for i in range(N_CLIENTS)]
    devises = ["EURUSD", "EURGBP", "GBPUSD"]

    jobs = []
    for cl in clients:
        print(f"  {cl['id']} | risque={cl['risque']} | profil={cl['profil']} | capital={cl['capital']:.0f} €")
        actifs = random.sample(devises, random.randint(1, len(devises)))
        for a in actifs:
            jobs.append((cl, a))

    print(f"\nNombre de trades à lancer : {len(jobs)}\n")

    résumés = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [pool.submit(job_trade, cl, a) for cl, a in jobs]
        for f in as_completed(futures):
            try:
                df_trade = f.result()
                if df_trade is not None:
                    résumés.append(df_trade)
            except Exception as e:
                print("ERREUR future:", repr(e))

    if résumés:
        full = pd.concat(résumés, ignore_index=True)
        full.to_csv("trades.csv", index=False, encoding="utf-8-sig")
        print(f"\nExport CSV : trades.csv ({len(résumés)} trades)")
    else:
        print("\nAucun trade complété.")
