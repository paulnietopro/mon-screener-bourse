import json
import math
from datetime import datetime, timezone
import pandas as pd
import yfinance as yf

# 1. Votre liste d'actions à suivre (.PA pour Euronext Paris, rien pour les US)
TICKERS = [
    "MC.PA",   # LVMH
    "TTE.PA",  # TotalEnergies
    "AI.PA",   # Air Liquide
    "SU.PA",   # Schneider Electric
    "SAN.PA",  # Sanofi
    "AAPL",    # Apple
    "MSFT",    # Microsoft
    "NVDA",    # Nvidia
]

def clean_val(val, decimals=2):
    """Sécurise les valeurs numériques pour le JSON (évite NaN / Infinity)."""
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, decimals)
    except (ValueError, TypeError):
        return None

def compute_rsi(series, period=14):
    """Calcule le RSI (méthode de Wilder)."""
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))
    return clean_val(rsi.iloc[-1], 1)

def compute_score(price, ma50, ma200, rsi, pe, roe, div_yield):
    """
    Moteur de scoring simple sur 100 :
    - Technique / Tendance : 40 pts
    - Fondamentaux : 40 pts
    - Timing (RSI) : 20 pts
    """
    score = 0
    signals = []

    # --- Tendance (40 pts) ---
    if price and ma200:
        if price > ma200:
            score += 25
            signals.append("Tendance long terme haussière")
        else:
            signals.append("Sous la MM200")
    if price and ma50 and price > ma50:
        score += 15

    # --- Timing RSI (20 pts) ---
    if rsi is not None:
        if rsi < 35:
            score += 20
            signals.append("Zone de survente (opportunité)")
        elif 35 <= rsi <= 60:
            score += 15
        elif 60 < rsi <= 70:
            score += 8
        else:
            signals.append("Zone de surachat (prudence)")

    # --- Fondamentaux (40 pts) ---
    if pe is not None and pe > 0:
        if pe < 15:
            score += 20
            signals.append("Valorisation attractive")
        elif pe <= 25:
            score += 12
        elif pe <= 35:
            score += 6
    if roe is not None:
        if roe > 0.15:
            score += 15
        elif roe > 0.08:
            score += 8
    if div_yield is not None and div_yield > 0.02:
        score += 5

    return min(100, int(score)), signals

def main():
    results = []

    for symbol in TICKERS:
        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period="1y")
            if hist.empty or len(hist) < 20:
                print(f"Données insuffisantes pour {symbol}")
                continue

            info = ticker.info or {}
            close = hist["Close"]

            price = clean_val(close.iloc[-1])
            prev_close = clean_val(close.iloc[-2]) if len(close) >= 2 else price
            change_pct = clean_val(((price - prev_close) / prev_close) * 100) if prev_close else 0

            ma50 = clean_val(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else None
            ma200 = clean_val(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None
            rsi = compute_rsi(close)

            high_52w = clean_val(close.max())
            dist_high = clean_val(((price - high_52w) / high_52w) * 100) if high_52w else None

            pe = clean_val(info.get("trailingPE"))
            roe = info.get("returnOnEquity")
            div_yield = info.get("dividendYield")
            # yfinance renvoie parfois dividendYield en % (ex: 3.5) ou en ratio (0.035) selon les versions
            if div_yield is not None and div_yield > 1:
                div_yield = div_yield / 100.0

            score, signals = compute_score(price, ma50, ma200, rsi, pe, roe, div_yield)

            results.append({
                "symbol": symbol,
                "name": info.get("shortName") or symbol,
                "sector": info.get("sector") or "Non classé",
                "currency": info.get("currency") or "",
                "price": price,
                "change_pct": change_pct,
                "ma50": ma50,
                "ma200": ma200,
                "rsi": rsi,
                "dist_high_52w": dist_high,
                "pe": pe,
                "roe_pct": clean_val(roe * 100, 1) if roe is not None else None,
                "dividend_pct": clean_val(div_yield * 100, 2) if div_yield is not None else None,
                "score": score,
                "signals": signals,
            })
            print(f"OK : {symbol} -> Score {score}/100")

        except Exception as e:
            print(f"Erreur sur {symbol} : {e}")

    # Tri par score décroissant
    results.sort(key=lambda x: x["score"], reverse=True)

    payload = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "count": len(results),
        "stocks": results,
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
