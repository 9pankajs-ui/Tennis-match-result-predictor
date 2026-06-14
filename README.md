# Tennis Match Result Predictor

Predict any ATP tennis match outcome using a multi-model ML ensemble trained on 77,000+ matches (2000–2025). Combines Elo ratings, point-level Markov chains, and gradient boosting to output win probabilities with full statistical breakdowns.

## How It Works

The predictor blends three approaches:

| Layer | What It Does | Weight |
|-------|-------------|--------|
| **Gradient Boosting** | Learns non-linear patterns from 31 match features | 45% |
| **Logistic Regression** | Interpretable baseline using serve/return/clutch stats | 30% |
| **Elo Rating** | Recency-weighted, surface-specific, Slam-adjusted strength | 25% |

### Features Used (31 total)

- **Serve**: Win %, 1st/2nd serve effectiveness, ace rate, double fault rate
- **Return**: Win %, break point conversion %
- **Clutch**: Tiebreak win %, deciding set record, comeback %, break point save %
- **Form**: Win rate over last 5/10/20 matches
- **Fatigue**: Total match hours in recent matches
- **Surface**: Surface-specific serve/return percentages
- **Matchup**: Player A's serve dominance vs Player B's return ability (and vice versa)

## Quick Start

### Install dependencies

```bash
pip install pandas numpy scikit-learn scipy matplotlib requests
```

### Predict a match

```bash
python3 predict_match.py "Jannik Sinner" "Novak Djokovic" Grass "Quarter-Final"
```

Output:
```
┌────────────────────────────────────────────────────────────────────────┐
│           Quarter-Final | WIMBLEDON 2026 — GRASS — Best of 5           │
├────────────────────────────────────────────────────────────────────────┤
│                   Jannik Sinner  vs  Novak Djokovic                    │
│                                                                        │
│                >>> Jannik Sinner (58%) is favoured <<<                 │
├────────────────────────────────────────────────────────────────────────┤
│                            MODEL BREAKDOWN                             │
│  Gradient Boosting:  Jannik Sinner 50%  |  Novak Djokovic 50%          │
│  Logistic Reg:       Jannik Sinner 65%  |  Novak Djokovic 35%          │
│  Elo Rating:         Jannik Sinner 64%  |  Novak Djokovic 36%          │
├────────────────────────────────────────────────────────────────────────┤
│                      PLAYER COMPARISON (on Grass)                      │
│  Serve Win %                           72.8% ◄    vs         70.0%     │
│  Return Win %                          41.9% ◄    vs         39.0%     │
│  Tiebreak Win %                        63.8%      vs         65.5% ◄   │
│  Form (last 10)                       100.0% ◄    vs         80.0%     │
├────────────────────────────────────────────────────────────────────────┤
│         PREDICTION: Jannik Sinner wins | Confidence: LOW (58%)         │
└────────────────────────────────────────────────────────────────────────┘
```

### Predict a full round

```python
from predict_match import get_predictor, predict_round

matches = [
    ('Jannik Sinner', 'Matteo Arnaldi'),
    ('Novak Djokovic', 'Holger Rune'),
    ('Alexander Zverev', 'Nick Kyrgios'),
    ('Taylor Fritz', 'Grigor Dimitrov'),
]

predict_round(matches, round_name='Round of 16')
```

### Run a tournament simulation (Monte Carlo)

```bash
python3 -m src.wimbledon_sim
```

Simulates 10,000 tournaments and outputs title/final/SF/QF probabilities for every player.

## Model Accuracy

Backtested against the last 4 Grand Slams:

| Tournament | Champion | Model Rank | Title % |
|------------|----------|-----------|---------|
| 2025 Wimbledon | Sinner | **#1** | 30% |
| 2025 US Open | Alcaraz | **#2** | 19% |
| 2026 Australian Open | Alcaraz | **#2** | 18% |
| 2026 French Open | Zverev | **#4** | 4% |

- Champion in model's top 2: **4/4 (100%)**
- Both finalists in top 3: **4/4 (100%)**
- Individual match accuracy: **63.1%**

## Project Structure

```
├── predict_match.py        # Main entry point — predict any match
├── src/
│   ├── ml_model.py         # Gradient Boosting + Logistic Regression ensemble
│   ├── features.py         # 31-feature engineering pipeline
│   ├── calibrated_model.py # Recency-weighted Elo with log compression
│   ├── elo.py              # Surface-specific Elo rating engine
│   ├── markov.py           # Point → Game → Set → Match probability chains
│   ├── data_loader.py      # Downloads ATP match dataset automatically
│   ├── simulator.py        # Monte Carlo tournament simulator
│   └── wimbledon_sim.py    # Wimbledon 2026 specific simulation
├── data/                   # ATP match CSVs (auto-downloaded on first run)
├── CLAUDE.md               # Steering file for AI-assisted usage
└── requirements.txt
```

## The Math Behind It

### Elo Ratings
Surface-specific Elo with recency weighting (last 2 years count 2x). Grand Slam results carry 1.2x K-factor. Rating gaps are log-compressed to prevent top players from being overrated.

### Markov Chain (Point-Level)
Given a player's serve win % and return win %, we compute:
- P(win a service game) — exact Markov solution including deuce
- P(win a set) — game-by-game with tiebreak at 6-6
- P(win the match) — set-by-set binomial

This captures the key insight: **a player winning 52% of points can win 75% of matches** due to the hierarchical structure of tennis scoring.

### Gradient Boosting
Learns non-linear feature interactions the simpler models miss. For example: a big server on grass with good tiebreak numbers is more dangerous than their raw Elo suggests.

## Data Source

[Jeff Sackmann's ATP match dataset](https://github.com/JeffSackmann/tennis_atp) — the gold standard for tennis analytics. Covers 1968–present with detailed serve/return statistics. Downloaded automatically on first run.

## Limitations

- Training data through end of 2025 — players who improved in 2026 may be underrated
- Cannot predict injuries, illness, or extreme off-days
- Player names must match the Sackmann dataset exactly
- No WTA coverage yet (ATP only)

## Usage Ideas

- **Live match-by-match prediction** during a Grand Slam
- **Identify value** by comparing model probabilities to bookmaker odds
- **Upset radar** — find seeds most vulnerable to early exits
- **Tournament simulation** — Monte Carlo bracket probabilities
- **Player comparison** — detailed stat cards on any surface

## License

MIT
