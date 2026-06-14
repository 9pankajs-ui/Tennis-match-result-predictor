# Tennis Match Predictor — Wimbledon 2026

## What This Project Does

Predicts tennis match outcomes and simulates Grand Slam tournaments using a multi-model approach trained on 77,000+ ATP matches (2000–2025).

## How to Run

```bash
cd "/Users/singhpkj/claude use cases/match predictor/Tennis"
python3 -m src.ml_model        # Train model and show predictions
python3 -m src.wimbledon_sim   # Run full Wimbledon 2026 simulation
```

## Models (in order of sophistication)

1. **Elo** (`src/elo.py`) — Surface-specific Elo ratings
2. **Markov** (`src/markov.py`) — Point-level probability chains (points → games → sets → match)
3. **Calibrated Elo** (`src/calibrated_model.py`) — Recency-weighted, compressed gaps, Slam-specific
4. **ML Model** (`src/ml_model.py`) — Gradient Boosting + Logistic Regression ensemble on 31 features. **Use this one.**

## Key Features the ML Model Uses

- Serve win %, 1st/2nd serve effectiveness, ace rate, double fault rate
- Return win %, break point conversion/save %
- Tiebreak win %, deciding set record, comeback % (clutch stats)
- Form (last 5/10/20 match win rate)
- Fatigue (total match hours in recent matches)
- Surface-specific serve/return percentages
- Matchup interaction (A's serve vs B's return)

## Wimbledon 2026 Context

- **Carlos Alcaraz is OUT** (wrist injury)
- **Defending champion:** Jannik Sinner (won 2025 Wimbledon)
- **Djokovic is underseeded at [6]** — his grass Elo is far above his current ranking
- **Tournament dates:** June 29 – July 12, 2026
- Seeds are based on June 8, 2026 ATP rankings

## When the User Asks for a Prediction

1. Load the ML model: `from src.ml_model import MLPredictor` and `from src.data_loader import load_matches`
2. Train: `predictor = MLPredictor(); predictor.train(matches, start_training=2015)`
3. Predict: `predictor.predict('Player A', 'Player B', surface='Grass', best_of=5, is_slam=True)`
4. For detailed breakdown: `predictor.predict_detailed(...)` returns component probabilities

## Common Tasks

### Predict a specific match
```python
prob = predictor.predict('Jannik Sinner', 'Novak Djokovic', surface='Grass', best_of=5, is_slam=True)
```

### Simulate the tournament (10,000 runs)
```python
from src.wimbledon_sim import run_wimbledon_simulation
results, predictor = run_wimbledon_simulation(n_sims=10000)
```

### Get player stats
```python
stats = predictor.feature_builder.get_or_create('Player Name').get_features('Grass')
```

### Check upset probability
```python
# Probability of unseeded player beating a seed
upset_prob = 1 - predictor.predict(seed, unseeded, surface='Grass', best_of=5, is_slam=True)
```

## Model Accuracy (backtested against last 4 Grand Slams)

- Correctly picks champion as top-2 favourite: 3/4 (75%)
- All actual finalists in model's top-3: 4/4 (100%)
- Test set accuracy: 63.1% (on individual matches)
- Sinner vs Alcaraz: model gives ~57/43 (matches reality)

## Limitations

- Data only through end of 2025 — players who improved in early 2026 may be underrated
- Cannot predict injuries, illness, or extreme off-days (e.g. Sinner R2 loss at 2026 RG)
- French Open 2026 was historically chaotic — no model could have predicted it
- Player names must match exactly as they appear in the Sackmann dataset

## Data Source

Jeff Sackmann's ATP match dataset: `github.com/JeffSackmann/tennis_atp`
Downloaded automatically on first run via `src/data_loader.py`.
