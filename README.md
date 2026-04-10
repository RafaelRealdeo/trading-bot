# Trading Bot

Simulation multi-clients de trading Forex avec analyse statistique en temps réel et machine learning.

## Architecture

```
trading-bot/
├── bot.py               # Simulation des trades (multi-thread, scraping marché)
├── server.py            # Serveur FastAPI — réception WebSocket + analyse live
├── analysis_offline.py  # Analyse batch depuis un fichier CSV (sans serveur)
├── ml_analysis.py       # Modèles ML : Régression logistique & Random Forest
└── requirements.txt
```

## Fonctionnement

### 1. Serveur (`server.py`)

Lance le serveur FastAPI avant le bot :

```bash
uvicorn server:app --reload
```

Endpoints disponibles :

| Endpoint | Description |
|---|---|
| `GET /` | Healthcheck — nombre de trades reçus |
| `WS /trades` | Réception des trades en temps réel |
| `GET /analyse/{client_id}` | Stats complètes d'un client |
| `GET /stats` | Export JSON de tous les clients |

### 2. Bot (`bot.py`)

Simule N clients, chacun avec un profil de risque et temporel aléatoire. Chaque trade est exécuté dans un thread dédié avec données de marché réelles.

```bash
python bot.py
```

Configuration en haut du fichier :

```python
N_CLIENTS          = 10       # nombre de clients à simuler
MAX_WORKERS        = 10       # threads simultanés
MAX_TRADE_DURATION = 15 * 60  # durée max d'un trade (secondes)
WS_SERVER          = "ws://localhost:8000/trades"
```

Actifs supportés : `EURUSD`, `EURGBP`, `GBPUSD`

Profils clients :

| Profil risque | Levier utilisé | Modif SL |
|---|---|---|
| `TOCARD` | 100 % du capital | Fréquent |
| `TOC-TRADER` | 10–30 % | Modéré |
| `TRADER` | 5–15 % | Rare |

| Profil temporel | Timeframe |
|---|---|
| `HF` | 5 min |
| `DAY` | 1 440 min |
| `SWING` | 43 200 min |

### 3. Analyse offline (`analysis_offline.py`)

Analyse `trades.csv` sans lancer le serveur. Utile pour rejouer un historique.

```bash
python analysis_offline.py
```

Configurer le client à analyser en haut du fichier :

```python
CLIENT_A_ANALYSER = "CLT-001"
```

### 4. Machine Learning (`ml_analysis.py`)

Entraîne deux classifieurs sur les trades pour prédire la probabilité de gain.

```bash
python ml_analysis.py
```

Features utilisées : `Actif`, `Sens`, `Volume`, `durée du trade`

Modèles : Régression logistique et Random Forest (avec visualisation des frontières de décision).

## Métriques calculées

Pour chaque client :

- PnL total, moyen, winrate, expectancy, profit factor
- Max drawdown, VaR 95 %, Sharpe
- Psychologie : ratio volume après gain/perte, probabilité d'augmentation
- Biais directionnel (LONG vs SHORT)
- Score d'agressivité (volume max / volume moyen)
- Winrate 1ère vs 2ème moitié de session
- Filtres Bot 2 : ≥ 30 trades, winrate ≥ 60 %, profit factor > 1, expectancy > 0

## Installation

```bash
pip install -r requirements.txt
```

## Données de marché

- **Volatilité** : scrapée depuis [myfxbook.com](https://www.myfxbook.com/forex-market/volatility) selon le profil temporel
- **Cours** : scrapés depuis [IG Markets](https://www.ig.com/fr/forex) (ask, bid, spread)
