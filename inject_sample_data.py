"""
Injects realistic synthetic market data so the full pipeline can run
in environments where clob.polymarket.com / api.elections.kalshi.com
are blocked. Replace this with actual API calls in production.
"""
import json, random
from pathlib import Path

random.seed(42)
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

# ── Realistic paired market topics ──────────────────────────────────────────
TOPICS = [
    # (polymarket phrasing, kalshi phrasing, true_prob_center, vol_pm, vol_kl)
    ("Will the Federal Reserve cut rates in June 2026?",
     "Fed rate cut at June 2026 FOMC meeting?", 0.62, 340_000, 280_000),
    ("Will Joe Biden endorse a 2026 Senate candidate before June 30?",
     "Biden endorses Democratic Senate candidate by end of June 2026?", 0.28, 95_000, 42_000),
    ("Will the S&P 500 close above 5800 on May 31, 2026?",
     "S&P 500 above 5,800 on May 31st 2026?", 0.54, 520_000, 490_000),
    ("Will NVIDIA's stock price exceed $200 by end of May 2026?",
     "NVDA share price over $200 at May 2026 close?", 0.71, 180_000, 160_000),
    ("Will the UK general election result in a Labour majority?",
     "Labour Party wins outright majority in UK election?", 0.81, 230_000, 215_000),
    ("Will Bitcoin exceed $100,000 before July 2026?",
     "BTC/USD above $100k before July 2026?", 0.44, 890_000, 820_000),
    ("Will SpaceX successfully land Starship on the Moon in 2026?",
     "Starship lunar landing mission success in 2026?", 0.18, 67_000, 55_000),
    ("Will Donald Trump sign an executive order on AI regulation in Q2 2026?",
     "Trump signs AI executive order Q2 2026?", 0.37, 140_000, 120_000),
    ("Will the Eurozone enter a technical recession by Q3 2026?",
     "Eurozone GDP contracts two consecutive quarters by Q3 2026?", 0.29, 88_000, 76_000),
    ("Will Apple announce a foldable iPhone at WWDC 2026?",
     "Apple reveals foldable iPhone model at WWDC 2026?", 0.22, 210_000, 195_000),
    ("Will Elon Musk remain CEO of Tesla through December 2026?",
     "Elon Musk serves as Tesla CEO for full year 2026?", 0.74, 175_000, 160_000),
    ("Will the US unemployment rate exceed 5% in 2026?",
     "US unemployment rises above 5 percent in calendar year 2026?", 0.31, 115_000, 98_000),
    ("Will OpenAI release GPT-5 before August 2026?",
     "OpenAI GPT-5 launch before August 2026?", 0.57, 300_000, 270_000),
    ("Will India overtake China in nominal GDP by 2030?",
     "India GDP surpasses China nominal GDP before 2031?", 0.14, 45_000, 38_000),
    ("Will the 2026 FIFA World Cup host country win the tournament?",
     "Host nation wins 2026 FIFA World Cup?", 0.11, 420_000, 390_000),
    # Pairs with intentional divergences (to trigger flags)
    ("Will the US enter a recession in 2026?",
     "US economy in recession during 2026?", None, 650_000, 580_000),   # big divergence
    ("Will Ethereum hit $5,000 before July 2026?",
     "ETH above $5,000 before July 2026 end?", None, 410_000, 380_000), # big divergence
    ("Will there be a ceasefire in Ukraine by end of 2026?",
     "Ukraine-Russia ceasefire agreement in 2026?", None, 730_000, 690_000), # divergence
    ("Will Meta's stock price double from Jan 2026 to Jan 2027?",
     "META shares 2x within 2026 calendar year?", None, 98_000, 88_000),
    ("Will the 2026 midterms flip the Senate to Republican control?",
     "Republicans take Senate majority in 2026 midterm elections?", None, 860_000, 790_000),
]

# Divergence pairs: polymarket and kalshi have meaningfully different probs
DIVERGENCE_OVERRIDES = {
    "Will the US enter a recession in 2026?":        (0.68, 0.51),  # 17pp gap
    "Will Ethereum hit $5,000 before July 2026?":    (0.39, 0.58),  # 19pp gap
    "Will there be a ceasefire in Ukraine by end of 2026?": (0.41, 0.27),  # 14pp gap
    "Meta's stock price double from Jan 2026 to Jan 2027?": (0.21, 0.19),  # small, won't flag
    "Will the 2026 midterms flip the Senate to Republican control?": (0.55, 0.47), # 8pp
}

def make_polymarket_market(question, yes_prob, volume, mid_id):
    noise = random.gauss(0, 0.015)
    p = max(0.02, min(0.98, yes_prob + noise))
    no_p = 1 - p
    return {
        "condition_id": f"0x{mid_id:040x}",
        "question": question,
        "tokens": [
            {"outcome": "YES", "price": round(p, 4)},
            {"outcome": "NO",  "price": round(no_p, 4)},
        ],
        "volume_24hr": round(volume * random.uniform(0.85, 1.15)),
        "end_date_iso": "2026-12-31T00:00:00Z",
        "active": True,
        "closed": False,
    }

def make_kalshi_market(question, yes_prob, volume, mid_id):
    noise = random.gauss(0, 0.015)
    p = max(0.02, min(0.98, yes_prob + noise))
    yes_bid = int((p - 0.02) * 100)
    yes_ask = int((p + 0.02) * 100)
    return {
        "ticker": f"KL-{mid_id:06d}",
        "title": question,
        "yes_bid": yes_bid,
        "yes_ask": yes_ask,
        "last_price": int(p * 100),
        "volume_24h": round(volume * random.uniform(0.85, 1.15)),
        "close_time": "2026-12-31T00:00:00Z",
        "status": "open",
    }

poly_markets = []
kalshi_markets = []

for i, (pm_q, kl_q, true_p, vol_pm, vol_kl) in enumerate(TOPICS):
    if pm_q in DIVERGENCE_OVERRIDES:
        pm_p, kl_p = DIVERGENCE_OVERRIDES[pm_q]
    else:
        center = true_p if true_p is not None else 0.5
        pm_p = center
        kl_p = center

    poly_markets.append(make_polymarket_market(pm_q, pm_p, vol_pm, i + 1))
    kalshi_markets.append(make_kalshi_market(kl_q, kl_p, vol_kl, i + 1))

# Add some extra noise markets to simulate real API volume
NOISE_PM = [
    ("Will the MLB season be shortened due to a strike?", 0.08, 22_000),
    ("Will TikTok be banned in the US permanently?", 0.33, 145_000),
    ("Will the US Supreme Court overturn Chevron deference fully?", 0.19, 34_000),
    ("Will gold exceed $3,000/oz in 2026?", 0.61, 88_000),
    ("Will Taylor Swift break the Grammy record for most wins?", 0.47, 56_000),
]
NOISE_KL = [
    ("MLB work stoppage leads to season cancellation 2026?", 0.07, 18_000),
    ("Permanent TikTok ban enacted in United States 2026?", 0.31, 130_000),
    ("Gold price exceeds three thousand dollars per ounce 2026?", 0.59, 79_000),
    ("Supreme Court eliminates Chevron deference doctrine fully?", 0.20, 29_000),
    ("Grammy Awards 2026 record broken?", 0.44, 48_000),
]

for i, (q, p, v) in enumerate(NOISE_PM, start=100):
    poly_markets.append(make_polymarket_market(q, p, v, i))
for i, (q, p, v) in enumerate(NOISE_KL, start=100):
    kalshi_markets.append(make_kalshi_market(q, p, v, i))

(OUTPUT_DIR / "polymarket_raw.json").write_text(json.dumps(poly_markets, indent=2))
(OUTPUT_DIR / "kalshi_raw.json").write_text(json.dumps(kalshi_markets, indent=2))
(OUTPUT_DIR / "_backup_polymarket_raw.json").write_text(json.dumps(poly_markets, indent=2))
(OUTPUT_DIR / "_backup_kalshi_raw.json").write_text(json.dumps(kalshi_markets, indent=2))

print(f"✓ Wrote {len(poly_markets)} Polymarket markets")
print(f"✓ Wrote {len(kalshi_markets)} Kalshi markets")
print("  Intentional divergences planted:")
for q, (pm, kl) in DIVERGENCE_OVERRIDES.items():
    print(f"    {q[:60]}… | PM={pm:.0%} KL={kl:.0%} Δ={abs(pm-kl)*100:.0f}pp")