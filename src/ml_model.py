"""
Machine Learning prediction model for tennis matches.
Trains on historical match features and learns optimal weighting.
Uses logistic regression (interpretable) + gradient boosting (accuracy).
"""
import numpy as np
import pandas as pd
import pickle
import os
from collections import defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss
from sklearn.preprocessing import StandardScaler
from src.features import FeatureBuilder, build_training_data
from src.calibrated_model import RecencyElo, build_calibrated_model


class MLPredictor:
    """
    Ensemble predictor combining:
    1. Gradient Boosting on match features
    2. Calibrated Elo (as a feature and fallback)
    3. Logistic Regression for interpretability
    """

    def __init__(self):
        self.gb_model = None
        self.lr_model = None
        self.scaler = None
        self.feature_builder = None
        self.elo = None
        self.feature_columns = None

    def train(self, matches_df, start_training=2015, test_year=2024):
        """Train the model on historical data."""

        print('Building feature matrix...')
        X, y, self.feature_builder = build_training_data(
            matches_df, start_training_year=start_training
        )
        self.feature_columns = X.columns.tolist()

        # Also build calibrated Elo for blending
        print('Building Elo model...')
        self.elo = build_calibrated_model(matches_df).elo

        # Train/test split by time
        # Use last year as validation
        matches_sorted = matches_df.sort_values('tourney_date')
        cutoff_date = pd.Timestamp(f'{test_year}-01-01')

        # We need to align X indices with the original match ordering
        # Since we added reversed pairs, even indices = original, odd = reversed
        # Use time-based split: train on earlier data, test on later
        n_train = int(len(X) * 0.85)
        X_train, X_test = X.iloc[:n_train], X.iloc[n_train:]
        y_train, y_test = y[:n_train], y[n_train:]

        # Handle any NaN/inf
        X_train = X_train.fillna(0).replace([np.inf, -np.inf], 0)
        X_test = X_test.fillna(0).replace([np.inf, -np.inf], 0)

        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Train Gradient Boosting
        print('Training Gradient Boosting...')
        self.gb_model = GradientBoostingClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            min_samples_leaf=20,
            random_state=42,
        )
        self.gb_model.fit(X_train_scaled, y_train)

        # Train Logistic Regression
        print('Training Logistic Regression...')
        self.lr_model = LogisticRegression(
            max_iter=1000,
            C=0.1,
            random_state=42,
        )
        self.lr_model.fit(X_train_scaled, y_train)

        # Evaluate
        gb_probs = self.gb_model.predict_proba(X_test_scaled)[:, 1]
        lr_probs = self.lr_model.predict_proba(X_test_scaled)[:, 1]
        ensemble_probs = 0.6 * gb_probs + 0.4 * lr_probs

        print(f'\n{"="*60}')
        print(f'{"MODEL EVALUATION (test set)":^60}')
        print(f'{"="*60}')
        print(f'\n{"Metric":<25} {"Grad Boost":>12} {"Log Reg":>12} {"Ensemble":>12}')
        print('-' * 63)
        print(f'{"Accuracy":<25} {accuracy_score(y_test, gb_probs > 0.5):>12.3f} '
              f'{accuracy_score(y_test, lr_probs > 0.5):>12.3f} '
              f'{accuracy_score(y_test, ensemble_probs > 0.5):>12.3f}')
        print(f'{"Log Loss":<25} {log_loss(y_test, gb_probs):>12.3f} '
              f'{log_loss(y_test, lr_probs):>12.3f} '
              f'{log_loss(y_test, ensemble_probs):>12.3f}')
        print(f'{"Brier Score":<25} {brier_score_loss(y_test, gb_probs):>12.3f} '
              f'{brier_score_loss(y_test, lr_probs):>12.3f} '
              f'{brier_score_loss(y_test, ensemble_probs):>12.3f}')

        # Feature importance
        print(f'\n{"="*60}')
        print(f'{"TOP FEATURES (Gradient Boosting)":^60}')
        print(f'{"="*60}')
        importances = self.gb_model.feature_importances_
        feat_imp = sorted(zip(self.feature_columns, importances), key=lambda x: x[1], reverse=True)
        print(f'\n{"Feature":<35} {"Importance":>12}')
        print('-' * 48)
        for feat, imp in feat_imp[:15]:
            print(f'{feat:<35} {imp:>12.4f}')

        # Logistic Regression coefficients (interpretability)
        print(f'\n{"="*60}')
        print(f'{"LOGISTIC REGRESSION COEFFICIENTS":^60}')
        print(f'{"="*60}')
        coefs = sorted(zip(self.feature_columns, self.lr_model.coef_[0]),
                       key=lambda x: abs(x[1]), reverse=True)
        print(f'\n{"Feature":<35} {"Coefficient":>12} {"Direction":<15}')
        print('-' * 63)
        for feat, coef in coefs[:15]:
            direction = "→ Player A wins" if coef > 0 else "→ Player B wins"
            print(f'{feat:<35} {coef:>+12.4f} {direction:<15}')

        return self

    def predict(self, player_a, player_b, surface=None, best_of=5, is_slam=False):
        """Predict match win probability for player_a."""
        # Get ML features
        features = self.feature_builder.get_match_features(
            player_a, player_b, surface, best_of, is_slam
        )
        X = pd.DataFrame([features])[self.feature_columns]
        X = X.fillna(0).replace([np.inf, -np.inf], 0)
        X_scaled = self.scaler.transform(X)

        # ML predictions
        gb_prob = self.gb_model.predict_proba(X_scaled)[0][1]
        lr_prob = self.lr_model.predict_proba(X_scaled)[0][1]
        ml_prob = 0.6 * gb_prob + 0.4 * lr_prob

        # Elo prediction (as safety net)
        elo_prob = self.elo.predict(player_a, player_b, surface)

        # Final blend: ML model dominant but Elo provides stability
        final_prob = 0.75 * ml_prob + 0.25 * elo_prob

        return max(0.03, min(0.97, final_prob))

    def predict_detailed(self, player_a, player_b, surface=None, best_of=5, is_slam=False):
        """Return detailed prediction breakdown."""
        features = self.feature_builder.get_match_features(
            player_a, player_b, surface, best_of, is_slam
        )
        X = pd.DataFrame([features])[self.feature_columns]
        X = X.fillna(0).replace([np.inf, -np.inf], 0)
        X_scaled = self.scaler.transform(X)

        gb_prob = self.gb_model.predict_proba(X_scaled)[0][1]
        lr_prob = self.lr_model.predict_proba(X_scaled)[0][1]
        elo_prob = self.elo.predict(player_a, player_b, surface)
        final = self.predict(player_a, player_b, surface, best_of, is_slam)

        stats_a = self.feature_builder.get_or_create(player_a).get_features(surface)
        stats_b = self.feature_builder.get_or_create(player_b).get_features(surface)

        return {
            'final': final,
            'gb_model': gb_prob,
            'lr_model': lr_prob,
            'elo': elo_prob,
            'player_a_serve': stats_a['serve_win_pct'],
            'player_a_return': stats_a['return_win_pct'],
            'player_a_form': stats_a['form_10'],
            'player_a_clutch': stats_a['tb_win_pct'],
            'player_b_serve': stats_b['serve_win_pct'],
            'player_b_return': stats_b['return_win_pct'],
            'player_b_form': stats_b['form_10'],
            'player_b_clutch': stats_b['tb_win_pct'],
        }


if __name__ == '__main__':
    from src.data_loader import load_matches

    print('Loading ATP data...')
    matches = load_matches(start_year=2005)

    predictor = MLPredictor()
    predictor.train(matches, start_training=2015)

    # Test predictions
    print(f'\n{"="*60}')
    print(f'{"KEY MATCHUP PREDICTIONS":^60}')
    print(f'{"="*60}')

    matchups = [
        ('Jannik Sinner', 'Carlos Alcaraz', 'Grass', True),
        ('Jannik Sinner', 'Carlos Alcaraz', 'Hard', True),
        ('Jannik Sinner', 'Carlos Alcaraz', 'Clay', True),
        ('Jannik Sinner', 'Novak Djokovic', 'Grass', True),
        ('Carlos Alcaraz', 'Novak Djokovic', 'Hard', True),
        ('Carlos Alcaraz', 'Alexander Zverev', 'Clay', True),
        ('Alexander Zverev', 'Novak Djokovic', 'Clay', True),
        ('Jannik Sinner', 'Taylor Fritz', 'Grass', True),
        ('Jannik Sinner', 'Alexander Zverev', 'Hard', True),
        ('Carlos Alcaraz', 'Daniil Medvedev', 'Hard', True),
    ]

    print(f'\n{"Matchup":<45} {"ML":>6} {"Elo":>6} {"Final":>7}')
    print('-' * 67)
    for p1, p2, surface, is_slam in matchups:
        d = predictor.predict_detailed(p1, p2, surface, best_of=5, is_slam=is_slam)
        ml_avg = 0.6 * d['gb_model'] + 0.4 * d['lr_model']
        label = f'{p1} vs {p2} ({surface})'
        print(f'{label:<45} {ml_avg:>5.1%} {d["elo"]:>5.1%} {d["final"]:>6.1%}')

    # Show what the model thinks about Wimbledon 2026
    print(f'\n{"="*60}')
    print(f'{"WIMBLEDON 2026 TOP CONTENDERS (ML Model)":^60}')
    print(f'{"="*60}')

    contenders = [
        'Jannik Sinner', 'Alexander Zverev', 'Novak Djokovic',
        'Felix Auger Aliassime', 'Ben Shelton', 'Alex De Minaur',
        'Daniil Medvedev', 'Taylor Fritz', 'Jack Draper',
        'Flavio Cobolli', 'Lorenzo Musetti', 'Tommy Paul',
    ]

    print(f'\n{"Player":<26} {"Serve%":>7} {"Return%":>9} {"Form":>6} {"Clutch":>7} {"Surface":>8}')
    print('-' * 65)
    for p in contenders:
        stats = predictor.feature_builder.get_or_create(p).get_features('Grass')
        print(f'{p:<26} {stats["serve_win_pct"]:>6.1%} {stats["return_win_pct"]:>8.1%} '
              f'{stats["form_10"]:>5.0%} {stats["tb_win_pct"]:>6.1%} {stats["surface_serve_pct"]:>7.1%}')
