"""
Prediction Market Divergence Scanner
Compares Polymarket vs Kalshi implied probabilities and flags divergences.
"""
 
import requests
import json
import pandas as pd
import numpy as np
import re
import os
from datetime import datetime, date
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import hstack
import plotly.graph_objects as go
import plotly.offline as pyo



# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)
 
POLYMARKET_RAW   = OUTPUT_DIR / "polymarket_raw.json"
KALSHI_RAW       = OUTPUT_DIR / "kalshi_raw.json"
REPORT_MD        = OUTPUT_DIR / "divergence_report.md"
DASHBOARD_HTML   = OUTPUT_DIR / "dashboard.html"
 
SIMILARITY_THRESHOLD = 0.10
DIVERGENCE_THRESHOLD = 0.05          # 5 percentage points
MIN_VOLUME_USD       = 10_000        # $10k 24h volume on each side
 
TODAY = date.today().strftime("%B %d, %Y")

# ─────────────────────────────────────────────
# STEP 1 — PULL RAW MARKETS
# ─────────────────────────────────────────────
 
def fetch_polymarket(limit: int = 100) -> list[dict]:
    """
    Pull top markets from Polymarket CLOB API sorted by 24h volume.
    Endpoint: GET https://clob.polymarket.com/markets
    """
    print("\n═══ STEP 1a: Fetching Polymarket markets ═══")
    url = "https://clob.polymarket.com/markets"
    headers = {"Accept": "application/json"}
    all_markets = []
    next_cursor = None
 
    # Paginate until we have enough
    while len(all_markets) < limit * 3:   # fetch extra, filter later
        params = {"limit": 100}
        if next_cursor:
            params["next_cursor"] = next_cursor
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=15)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            print(f"  [WARN] Polymarket fetch error: {e}")
            break
 
        markets = data.get("data", [])
        if not markets:
            break
        all_markets.extend(markets)
        next_cursor = data.get("next_cursor")
        if not next_cursor or next_cursor == "LTE=":
            break
 
    print(f"  Fetched {len(all_markets)} total Polymarket markets")
 
    # Sort by volume_24h descending, keep top `limit`
    def vol(m):
        try:
            return float(m.get("volume_24hr", 0) or 0)
        except (TypeError, ValueError):
            return 0.0
 
    all_markets.sort(key=vol, reverse=True)
    top = all_markets[:limit]
    print(f"  Keeping top {len(top)} by 24h volume")
    return top
 
 
def fetch_kalshi(limit: int = 100) -> list[dict]:
    """
    Pull top markets from Kalshi public REST API.
    Endpoint: GET https://api.elections.kalshi.com/trade-api/v2/markets
    """
    print("\n═══ STEP 1b: Fetching Kalshi markets ═══")
    base = "https://api.elections.kalshi.com/trade-api/v2/markets"
    headers = {"Accept": "application/json"}
    all_markets = []
    cursor = None
 
    while len(all_markets) < limit * 3:
        params = {"limit": 100, "status": "open"}
        if cursor:
            params["cursor"] = cursor
        try:
            resp = requests.get(base, params=params, headers=headers, timeout=15)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            print(f"  [WARN] Kalshi fetch error: {e}")
            break
 
        markets = data.get("markets", [])
        if not markets:
            break
        all_markets.extend(markets)
        cursor = data.get("cursor")
        if not cursor:
            break
 
    print(f"  Fetched {len(all_markets)} total Kalshi markets")
 
    def vol(m):
        try:
            return float(m.get("volume_24h", 0) or 0)
        except (TypeError, ValueError):
            return 0.0
 
    all_markets.sort(key=vol, reverse=True)
    top = all_markets[:limit]
    print(f"  Keeping top {len(top)} by 24h volume")
    return top


# ─────────────────────────────────────────────
# STEP 2 — NORMALIZE
# ─────────────────────────────────────────────
 
def normalize_polymarket(raw: list[dict]) -> pd.DataFrame:
    """
    Extract unified fields from Polymarket raw market objects.
    YES prob = mid of best_ask and best_bid for the YES token.
    """
    print("\n═══ STEP 2a: Normalising Polymarket data ═══")
    rows = []
    for m in raw:
        try:
            question = m.get("question", "").strip()
            if not question:
                continue
 
            # Volume
            volume_24h = float(m.get("volume_24hr", 0) or 0)
 
            # Resolution date
            end_date = m.get("end_date_iso") or m.get("game_start_time") or ""
            try:
                res_date = pd.to_datetime(end_date).date().isoformat() if end_date else None
            except Exception:
                res_date = None
 
            # YES probability — from tokens list
            yes_prob = None
            tokens = m.get("tokens", [])
            for tok in tokens:
                if str(tok.get("outcome", "")).upper() == "YES":
                    bid = float(tok.get("price", 0) or 0)
                    # CLOB price is already the mid price for that token
                    yes_prob = bid
                    break
 
            # Fallback: some markets use best_bid / best_ask at top level
            if yes_prob is None:
                best_bid = m.get("best_bid")
                best_ask = m.get("best_ask")
                if best_bid is not None and best_ask is not None:
                    yes_prob = (float(best_bid) + float(best_ask)) / 2
 
            if yes_prob is None:
                continue
            if not (0 < yes_prob < 1):
                yes_prob = yes_prob / 100 if yes_prob > 1 else None
            if yes_prob is None:
                continue
 
            rows.append({
                "platform": "Polymarket",
                "question": question,
                "yes_prob": round(yes_prob, 4),
                "volume_24h": volume_24h,
                "resolution_date": res_date,
                "market_id": m.get("condition_id", m.get("id", "")),
            })
        except Exception as e:
            continue
 
    df = pd.DataFrame(rows)
    print(f"  Normalised {len(df)} Polymarket markets with valid YES prob")
    return df
 
 
def normalize_kalshi(raw: list[dict]) -> pd.DataFrame:
    """
    Extract unified fields from Kalshi raw market objects.
    YES prob = (yes_bid + yes_ask) / 2, expressed as 0-1.
    """
    print("\n═══ STEP 2b: Normalising Kalshi data ═══")
    rows = []
    for m in raw:
        try:
            question = m.get("title", m.get("question", "")).strip()
            if not question:
                continue
 
            volume_24h = float(m.get("volume_24h", 0) or 0)
 
            end_date = m.get("close_time") or m.get("expiration_time") or ""
            try:
                res_date = pd.to_datetime(end_date).date().isoformat() if end_date else None
            except Exception:
                res_date = None
 
            # yes_bid / yes_ask are in cents (0–100)
            yes_bid = m.get("yes_bid")
            yes_ask = m.get("yes_ask")
            if yes_bid is not None and yes_ask is not None:
                yes_prob = (float(yes_bid) + float(yes_ask)) / 2 / 100
            else:
                last = m.get("last_price")
                if last is not None:
                    yes_prob = float(last) / 100
                else:
                    continue
 
            if not (0 < yes_prob < 1):
                continue
 
            rows.append({
                "platform": "Kalshi",
                "question": question,
                "yes_prob": round(yes_prob, 4),
                "volume_24h": volume_24h,
                "resolution_date": res_date,
                "market_id": m.get("ticker", m.get("id", "")),
            })
        except Exception:
            continue
 
    df = pd.DataFrame(rows)
    print(f"  Normalised {len(df)} Kalshi markets with valid YES prob")
    return df


# ─────────────────────────────────────────────
# STEP 3 — SEMANTIC MATCHING
# ─────────────────────────────────────────────
 
def _preprocess_question(text: str) -> str:
    """Normalise question text for better TF-IDF matching."""
    ABBREV = {
        r"\bbtc\b": "bitcoin", r"\beth\b": "ethereum", r"\bnvda\b": "nvidia",
        r"\bfomc\b": "federal open market committee",
        r"\bfed\b": "federal reserve", r"\bgdp\b": "gross domestic product",
        r"\bus\b": "united states", r"\buk\b": "united kingdom",
        r"\bsp500\b": "s p 500", r"\bs&p\b": "s p",
    }
    t = text.lower().strip()
    t = re.sub(r"^(will\s+|can\s+|would\s+|is\s+|are\s+)", "", t)
    t = re.sub(r"[?!.,]", " ", t)
    for pat, repl in ABBREV.items():
        t = re.sub(pat, repl, t)
    # Double-weight years so 2026 vs 2027 doesn't get confused
    t = re.sub(r"\b(20\d\d)\b", r"\1 \1", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t
 
 
def match_markets(poly_df: pd.DataFrame, kalshi_df: pd.DataFrame,
                  threshold: float = SIMILARITY_THRESHOLD) -> pd.DataFrame:
    """
    For each Polymarket question find the best-matching Kalshi question
    using TF-IDF (word n-grams + character n-grams) cosine similarity.
    No external model downloads required.
    Only keep pairs above `threshold`.
    """
    print(f"\n═══ STEP 3: Semantic matching (TF-IDF hybrid, threshold={threshold}) ═══")

 
    poly_questions   = poly_df["question"].tolist()
    kalshi_questions = kalshi_df["question"].tolist()
 
    pq1 = [_preprocess_question(q) for q in poly_questions]
    pq2 = [_preprocess_question(q) for q in kalshi_questions]
    all_q = pq1 + pq2
    n = len(pq1)
 
    print(f"  Building TF-IDF vectors for {n} Polymarket + {len(pq2)} Kalshi questions…")
    w_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, analyzer="word")
    c_vec = TfidfVectorizer(ngram_range=(3, 5), sublinear_tf=True, analyzer="char_wb")
    wt = w_vec.fit_transform(all_q)
    ct = c_vec.fit_transform(all_q)
    combo = hstack([wt * 0.6, ct * 0.4])
 
    e1 = combo[:n]
    e2 = combo[n:]
 
    # Cosine similarity matrix: (n_poly, n_kalshi)
    sim_matrix = cosine_similarity(e1, e2)
 
    matches = []
    for i, poly_row in poly_df.iterrows():
        best_j   = int(np.argmax(sim_matrix[poly_df.index.get_loc(i)]))
        best_sim = float(sim_matrix[poly_df.index.get_loc(i), best_j])
        if best_sim >= threshold:
            kalshi_row = kalshi_df.iloc[best_j]
            matches.append({
                "poly_question":    poly_row["question"],
                "kalshi_question":  kalshi_row["question"],
                "similarity":       round(best_sim, 3),
                "poly_yes_prob":    poly_row["yes_prob"],
                "kalshi_yes_prob":  kalshi_row["yes_prob"],
                "poly_volume_24h":  poly_row["volume_24h"],
                "kalshi_volume_24h":kalshi_row["volume_24h"],
                "poly_res_date":    poly_row["resolution_date"],
                "kalshi_res_date":  kalshi_row["resolution_date"],
                "poly_market_id":   poly_row["market_id"],
                "kalshi_market_id": kalshi_row["market_id"],
            })
 
    df = pd.DataFrame(matches).sort_values("similarity", ascending=False).reset_index(drop=True)
    print(f"  Found {len(df)} matched pairs above threshold {threshold}")
    return df

# ─────────────────────────────────────────────
# STEP 4 — COMPUTE DIVERGENCE & FLAG
# ─────────────────────────────────────────────
 
def compute_divergence(matches_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add divergence column; flag pairs where divergence > 5pp
    AND both sides have ≥ $10k 24h volume.
    """
    print("\n═══ STEP 4: Computing divergence ═══")
    df = matches_df.copy()
    df["divergence_pp"] = ((df["poly_yes_prob"] - df["kalshi_yes_prob"]).abs() * 100).round(2)
 
    liquid = (df["poly_volume_24h"] >= MIN_VOLUME_USD) & (df["kalshi_volume_24h"] >= MIN_VOLUME_USD)
    significant = df["divergence_pp"] > (DIVERGENCE_THRESHOLD * 100)
    df["flagged"] = liquid & significant
 
    flagged = df[df["flagged"]].sort_values("divergence_pp", ascending=False).reset_index(drop=True)
    print(f"  Total matched pairs   : {len(df)}")
    print(f"  Flagged divergences   : {len(flagged)}  (>{DIVERGENCE_THRESHOLD*100:.0f}pp & ≥${MIN_VOLUME_USD:,} both sides)")
    return df, flagged
 
 
# ─────────────────────────────────────────────
# STEP 5 — MARKDOWN REPORT
# ─────────────────────────────────────────────
 
def write_markdown_report(flagged_df: pd.DataFrame, all_df: pd.DataFrame) -> None:
    print("\n═══ STEP 5: Writing Markdown report ═══")
 
    lines = [
        f"# Prediction Market Divergence Report — {TODAY}",
        "",
        f"> **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S ET')}  ",
        f"> **Divergence threshold:** >{DIVERGENCE_THRESHOLD*100:.0f} percentage points  ",
        f"> **Liquidity filter:** ≥${MIN_VOLUME_USD:,.0f} 24h volume on both sides  ",
        f"> **Semantic match threshold:** cosine similarity ≥{SIMILARITY_THRESHOLD}  ",
        "",
        "---",
        "",
        f"## Summary",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Polymarket markets pulled | {len(all_df[all_df['poly_question'].notna()].drop_duplicates('poly_question'))} |" if not all_df.empty else "| Markets pulled | N/A |",
        f"| Matched pairs (similarity ≥{SIMILARITY_THRESHOLD}) | {len(all_df)} |",
        f"| Flagged divergences | {len(flagged_df)} |",
        "",
        "---",
        "",
    ]
 
    if flagged_df.empty:
        lines += [
            "## Flagged Divergences",
            "",
            "_No significant divergences found today. Either the markets are in agreement, or liquidity was insufficient._",
            "",
        ]
    else:
        lines += [
            "## Flagged Divergences (ranked by divergence)",
            "",
        ]
        for rank, (_, row) in enumerate(flagged_df.iterrows(), 1):
            poly_pct   = f"{row['poly_yes_prob']*100:.1f}%"
            kalshi_pct = f"{row['kalshi_yes_prob']*100:.1f}%"
            higher     = "Polymarket" if row["poly_yes_prob"] > row["kalshi_yes_prob"] else "Kalshi"
            lines += [
                f"### #{rank} — Divergence: **{row['divergence_pp']:.1f} pp** (higher on {higher})",
                "",
                f"| Field | Polymarket | Kalshi |",
                f"|-------|-----------|--------|",
                f"| Question | {row['poly_question']} | {row['kalshi_question']} |",
                f"| YES Probability | {poly_pct} | {kalshi_pct} |",
                f"| 24h Volume | ${row['poly_volume_24h']:,.0f} | ${row['kalshi_volume_24h']:,.0f} |",
                f"| Resolution Date | {row['poly_res_date'] or 'N/A'} | {row['kalshi_res_date'] or 'N/A'} |",
                f"| Similarity Score | {row['similarity']:.3f} | — |",
                "",
            ]
 
    lines += [
        "---",
        "",
        "## All Matched Pairs",
        "",
        "| Polymarket Question | Kalshi Question | Similarity | PM Prob | KL Prob | Divergence (pp) | Flagged |",
        "|---------------------|-----------------|------------|---------|---------|-----------------|---------|",
    ]
    for _, row in all_df.iterrows():
        flag_icon = "🚨" if row.get("flagged") else "—"
        lines.append(
            f"| {row['poly_question'][:60]}… | {row['kalshi_question'][:60]}… "
            f"| {row['similarity']:.3f} | {row['poly_yes_prob']*100:.1f}% "
            f"| {row['kalshi_yes_prob']*100:.1f}% | {row['divergence_pp']:.1f} | {flag_icon} |"
        )
 
    lines += ["", "---", "", "_This report is for research purposes only. Not financial advice._", ""]
 
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved: {REPORT_MD}")
 
 
# ─────────────────────────────────────────────
# STEP 6 — HTML DASHBOARD
# ─────────────────────────────────────────────
 
def build_dashboard(flagged_df: pd.DataFrame, all_df: pd.DataFrame) -> None:
    print("\n═══ STEP 6: Building HTML dashboard ═══")

    # ── Scatter plot ──
    fig = go.Figure()
 
    # Diagonal reference line
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1,
                  line=dict(color="#888", width=1.5, dash="dash"),
                  name="Parity")
 
    # All matched pairs (grey)
    if not all_df.empty:
        non_flagged = all_df[~all_df["flagged"]]
        if not non_flagged.empty:
            fig.add_trace(go.Scatter(
                x=non_flagged["poly_yes_prob"],
                y=non_flagged["kalshi_yes_prob"],
                mode="markers",
                name="Matched (not flagged)",
                marker=dict(color="#94a3b8", size=8, opacity=0.6),
                text=non_flagged.apply(
                    lambda r: f"PM: {r['poly_question'][:50]}…<br>KL: {r['kalshi_question'][:50]}…<br>"
                              f"Similarity: {r['similarity']:.3f}<br>"
                              f"Divergence: {r['divergence_pp']:.1f} pp", axis=1),
                hovertemplate="%{text}<extra></extra>",
            ))
 
    # Flagged pairs (red/orange)
    if not flagged_df.empty:
        fig.add_trace(go.Scatter(
            x=flagged_df["poly_yes_prob"],
            y=flagged_df["kalshi_yes_prob"],
            mode="markers+text",
            name="🚨 Flagged divergence",
            marker=dict(color="#ef4444", size=14, symbol="diamond",
                        line=dict(color="#991b1b", width=1.5)),
            text=[f"#{i+1}" for i in range(len(flagged_df))],
            textposition="top center",
            textfont=dict(size=10, color="#991b1b"),
            hovertemplate=(
                "<b>PM:</b> %{customdata[0]}<br>"
                "<b>KL:</b> %{customdata[1]}<br>"
                "<b>PM Prob:</b> %{x:.1%}<br>"
                "<b>KL Prob:</b> %{y:.1%}<br>"
                "<b>Divergence:</b> %{customdata[2]:.1f} pp<extra></extra>"
            ),
            customdata=flagged_df[["poly_question", "kalshi_question", "divergence_pp"]].values,
        ))
 
    fig.update_layout(
        title=dict(text=f"Polymarket vs Kalshi Implied Probabilities — {TODAY}",
                   font=dict(size=18)),
        xaxis=dict(title="Polymarket YES Probability", tickformat=".0%", range=[-0.05, 1.05],
                   gridcolor="#e2e8f0"),
        yaxis=dict(title="Kalshi YES Probability", tickformat=".0%", range=[-0.05, 1.05],
                   gridcolor="#e2e8f0"),
        plot_bgcolor="white", paper_bgcolor="white",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        width=800, height=600,
    )
 
    scatter_html = pyo.plot(fig, include_plotlyjs=True, output_type="div")
 
    # ── Sortable table ──
    def table_rows(df):
        if df.empty:
            return "<tr><td colspan='8' style='text-align:center;color:#64748b'>No flagged divergences found</td></tr>"
        rows = []
        for i, (_, r) in enumerate(df.iterrows(), 1):
            highlight = "background:#fef2f2;" if r.get("flagged") else ""
            rows.append(f"""
            <tr style="{highlight}">
              <td style="font-weight:600">{i}</td>
              <td title="{r['poly_question']}">{r['poly_question'][:70]}{'…' if len(r['poly_question'])>70 else ''}</td>
              <td title="{r['kalshi_question']}">{r['kalshi_question'][:70]}{'…' if len(r['kalshi_question'])>70 else ''}</td>
              <td style="text-align:center">{r['similarity']:.3f}</td>
              <td style="text-align:center;font-weight:600">{r['poly_yes_prob']*100:.1f}%</td>
              <td style="text-align:center;font-weight:600">{r['kalshi_yes_prob']*100:.1f}%</td>
              <td style="text-align:center;color:#dc2626;font-weight:700">{r['divergence_pp']:.1f}</td>
              <td style="text-align:right">${r['poly_volume_24h']:,.0f}</td>
              <td style="text-align:right">${r['kalshi_volume_24h']:,.0f}</td>
            </tr>""")
        return "\n".join(rows)
 
    all_df_display = all_df.sort_values("divergence_pp", ascending=False) if not all_df.empty else all_df
 
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Prediction Market Divergence Scanner — {TODAY}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
          background: #f8fafc; color: #1e293b; padding: 24px; }}
  header {{ background: linear-gradient(135deg, #1e3a5f 0%, #2563eb 100%);
            color: white; border-radius: 12px; padding: 28px 32px; margin-bottom: 24px; }}
  header h1 {{ font-size: 1.6rem; font-weight: 700; letter-spacing: -0.02em; }}
  header p  {{ opacity: 0.8; margin-top: 6px; font-size: 0.9rem; }}
  .stats {{ display: flex; gap: 16px; margin-bottom: 24px; flex-wrap: wrap; }}
  .stat-card {{ background: white; border-radius: 10px; padding: 18px 24px;
                flex: 1; min-width: 160px; border: 1px solid #e2e8f0;
                box-shadow: 0 1px 3px rgba(0,0,0,.06); }}
  .stat-card .label {{ font-size: 0.78rem; color: #64748b; text-transform: uppercase;
                       letter-spacing: .05em; margin-bottom: 6px; }}
  .stat-card .value {{ font-size: 1.8rem; font-weight: 700; color: #1e293b; }}
  .stat-card.alert .value {{ color: #dc2626; }}
  .card {{ background: white; border-radius: 10px; padding: 24px;
           border: 1px solid #e2e8f0; box-shadow: 0 1px 3px rgba(0,0,0,.06);
           margin-bottom: 24px; }}
  .card h2 {{ font-size: 1.1rem; font-weight: 600; margin-bottom: 16px;
              color: #1e293b; border-bottom: 2px solid #e2e8f0; padding-bottom: 10px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; }}
  th {{ background: #f1f5f9; padding: 10px 12px; text-align: left; font-weight: 600;
        color: #475569; cursor: pointer; user-select: none; white-space: nowrap;
        border-bottom: 2px solid #e2e8f0; }}
  th:hover {{ background: #e2e8f0; }}
  th::after {{ content: ' ↕'; opacity: .4; font-size: 0.75em; }}
  td {{ padding: 10px 12px; border-bottom: 1px solid #f1f5f9; vertical-align: top; }}
  tr:hover td {{ background: #f8fafc; }}
  .badge-flag {{ display: inline-block; background: #fef2f2; color: #dc2626;
                 border: 1px solid #fca5a5; border-radius: 4px; padding: 2px 7px;
                 font-size: 0.75rem; font-weight: 600; }}
  .scatter-wrap {{ display: flex; justify-content: center; }}
  footer {{ text-align: center; color: #94a3b8; font-size: 0.78rem; margin-top: 24px; }}
</style>
</head>
<body>
 
<header>
  <h1>📊 Prediction Market Divergence Scanner</h1>
  <p>Polymarket vs Kalshi · {TODAY} · Research use only — not financial advice</p>
</header>
 
<div class="stats">
  <div class="stat-card">
    <div class="label">Matched Pairs</div>
    <div class="value">{len(all_df)}</div>
  </div>
  <div class="stat-card alert">
    <div class="label">Flagged Divergences</div>
    <div class="value">{len(flagged_df)}</div>
  </div>
  <div class="stat-card">
    <div class="label">Divergence Threshold</div>
    <div class="value">&gt;{DIVERGENCE_THRESHOLD*100:.0f} pp</div>
  </div>
  <div class="stat-card">
    <div class="label">Min Liquidity</div>
    <div class="value">${MIN_VOLUME_USD//1000}k</div>
  </div>
</div>
 
<div class="card">
  <h2>🔴 Flagged Divergences (both sides &gt;5pp & ≥$10k volume)</h2>
  <table id="flagged-table">
    <thead>
      <tr>
        <th>#</th>
        <th>Polymarket Question</th>
        <th>Kalshi Question</th>
        <th>Similarity</th>
        <th>PM Prob</th>
        <th>KL Prob</th>
        <th>Δ (pp)</th>
        <th>PM Vol 24h</th>
        <th>KL Vol 24h</th>
      </tr>
    </thead>
    <tbody>
      {table_rows(flagged_df if not flagged_df.empty else pd.DataFrame())}
    </tbody>
  </table>
</div>
 
<div class="card">
  <h2>📈 Probability Scatter Plot — Points off the diagonal are interesting</h2>
  <div class="scatter-wrap">
    {scatter_html}
  </div>
</div>
 
<div class="card">
  <h2>📋 All Matched Pairs</h2>
  <table id="all-table">
    <thead>
      <tr>
        <th>#</th>
        <th>Polymarket Question</th>
        <th>Kalshi Question</th>
        <th>Similarity</th>
        <th>PM Prob</th>
        <th>KL Prob</th>
        <th>Δ (pp)</th>
        <th>PM Vol 24h</th>
        <th>KL Vol 24h</th>
      </tr>
    </thead>
    <tbody>
      {table_rows(all_df_display)}
    </tbody>
  </table>
</div>
 
<footer>Generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} · Semantic threshold ≥{SIMILARITY_THRESHOLD} · For research only</footer>
 
<script>
// Simple column sorter
function sortTable(tableId, col) {{
  const tbl = document.getElementById(tableId);
  const rows = Array.from(tbl.querySelectorAll('tbody tr'));
  const asc = tbl.dataset['sort_col'] == col && tbl.dataset['sort_dir'] == 'asc';
  rows.sort((a, b) => {{
    const av = a.cells[col]?.innerText.replace(/[$,%]/g,'') || '';
    const bv = b.cells[col]?.innerText.replace(/[$,%]/g,'') || '';
    const an = parseFloat(av), bn = parseFloat(bv);
    if (!isNaN(an) && !isNaN(bn)) return asc ? bn - an : an - bn;
    return asc ? bv.localeCompare(av) : av.localeCompare(bv);
  }});
  const tbody = tbl.querySelector('tbody');
  rows.forEach(r => tbody.appendChild(r));
  tbl.dataset['sort_col'] = col;
  tbl.dataset['sort_dir'] = asc ? 'desc' : 'asc';
}}
['flagged-table','all-table'].forEach(id => {{
  const tbl = document.getElementById(id);
  if (!tbl) return;
  tbl.querySelectorAll('th').forEach((th, i) => {{
    th.addEventListener('click', () => sortTable(id, i));
  }});
}});
</script>
</body>
</html>"""
 
    DASHBOARD_HTML.write_text(html, encoding="utf-8")
    print(f"  Saved: {DASHBOARD_HTML}")
 
 
# ─────────────────────────────────────────────
# STEP 7 — SCHEDULER SCRIPT
# ─────────────────────────────────────────────
 
def write_scheduler() -> None:
    print("\n═══ STEP 7: Writing scheduler script ═══")
    scheduler_path = OUTPUT_DIR / "run_scanner.sh"
    cron_comment = "# Add to crontab with: crontab -e\n# 0 8 * * * /bin/bash " + str(scheduler_path)
 
    script = f"""#!/bin/bash
{cron_comment}
# Runs divergence_scanner.py every day at 8am ET
 
cd {Path('/home/claude').resolve()}
python3 divergence_scanner.py >> {OUTPUT_DIR}/scanner.log 2>&1
echo "Scan complete: $(date)" >> {OUTPUT_DIR}/scanner.log
"""
    scheduler_path.write_text(script)
    print(f"  Saved scheduler script: {scheduler_path}")
    print(f"  To schedule: crontab -e  →  0 8 * * * /bin/bash {scheduler_path}")
    print("  Note: Notion integration requires a connected Notion MCP — see dashboard for manual export option.")
 
 
# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
 
def main():
    print("╔══════════════════════════════════════════════════════╗")
    print("║  PREDICTION MARKET DIVERGENCE SCANNER                ║")
    print(f"║  {TODAY:<50}║")
    print("╚══════════════════════════════════════════════════════╝")
 
    # ── Step 1: Fetch ──
    poly_raw   = fetch_polymarket(limit=100)
    kalshi_raw = fetch_kalshi(limit=100)
 
    BACKUP_PM = OUTPUT_DIR / "_backup_polymarket_raw.json"
    BACKUP_KL = OUTPUT_DIR / "_backup_kalshi_raw.json"
 
    if not poly_raw and BACKUP_PM.exists():
        print("  [INFO] Live API blocked — loading backup polymarket data")
        poly_raw = json.loads(BACKUP_PM.read_text())
    if not kalshi_raw and BACKUP_KL.exists():
        print("  [INFO] Live API blocked — loading backup kalshi data")
        kalshi_raw = json.loads(BACKUP_KL.read_text())
 
    if poly_raw:
        POLYMARKET_RAW.write_text(json.dumps(poly_raw, indent=2), encoding="utf-8")
        BACKUP_PM.write_text(json.dumps(poly_raw, indent=2), encoding="utf-8")
    if kalshi_raw:
        KALSHI_RAW.write_text(json.dumps(kalshi_raw, indent=2), encoding="utf-8")
        BACKUP_KL.write_text(json.dumps(kalshi_raw, indent=2), encoding="utf-8")
    print(f"\n  Raw data: {len(poly_raw)} Polymarket, {len(kalshi_raw)} Kalshi markets")
 
    # ── Step 2: Normalise ──
    poly_df   = normalize_polymarket(poly_raw)
    kalshi_df = normalize_kalshi(kalshi_raw)
 
    if poly_df.empty or kalshi_df.empty:
        print("\n[WARN] One or both platforms returned no usable data. Generating empty report.")
        poly_df   = pd.DataFrame(columns=["platform","question","yes_prob","volume_24h","resolution_date","market_id"])
        kalshi_df = pd.DataFrame(columns=["platform","question","yes_prob","volume_24h","resolution_date","market_id"])
 
    print("\n  Sample Polymarket (top 5):")
    print(poly_df[["question","yes_prob","volume_24h"]].head().to_string(index=False))
    print("\n  Sample Kalshi (top 5):")
    print(kalshi_df[["question","yes_prob","volume_24h"]].head().to_string(index=False))
 
    # ── Step 3: Match ──
    if poly_df.empty or kalshi_df.empty:
        matches_df = pd.DataFrame()
    else:
        matches_df = match_markets(poly_df, kalshi_df, threshold=SIMILARITY_THRESHOLD)
 
    print("\n  Proposed matches (top 15 by similarity):")
    if not matches_df.empty:
        preview = matches_df[["poly_question","kalshi_question","similarity","poly_yes_prob","kalshi_yes_prob"]].head(15)
        preview = preview.copy()
        preview["poly_question"]   = preview["poly_question"].str[:55]
        preview["kalshi_question"] = preview["kalshi_question"].str[:55]
        print(preview.to_string(index=False))
    else:
        print("  (no matches found)")
 
    # ── Step 4: Divergence ──
    if matches_df.empty:
        all_df     = pd.DataFrame()
        flagged_df = pd.DataFrame()
        print("\n  No matches to compute divergence on.")
    else:
        all_df, flagged_df = compute_divergence(matches_df)
        if not flagged_df.empty:
            print("\n  🚨 Flagged divergences:")
            print(flagged_df[["poly_question","kalshi_question","poly_yes_prob",
                               "kalshi_yes_prob","divergence_pp"]].to_string(index=False))
        else:
            print("\n  No pairs met the divergence + liquidity thresholds today.")
 
    # ── Step 5: Markdown report ──
    write_markdown_report(flagged_df, all_df if not all_df.empty else pd.DataFrame())
 
    # ── Step 6: Dashboard ──
    build_dashboard(flagged_df, all_df if not all_df.empty else pd.DataFrame())
 
    # ── Step 7: Scheduler ──
    write_scheduler()
 
    print("\n╔══════════════════════════════════════════════════════╗")
    print("║  DONE — Output files:                                ║")
    print(f"║  • {str(POLYMARKET_RAW):<50}║")
    print(f"║  • {str(KALSHI_RAW):<50}║")
    print(f"║  • {str(REPORT_MD):<50}║")
    print(f"║  • {str(DASHBOARD_HTML):<50}║")
    print("╚══════════════════════════════════════════════════════╝")
 
 
if __name__ == "__main__":
    main()

#print("Scanner initialized...")