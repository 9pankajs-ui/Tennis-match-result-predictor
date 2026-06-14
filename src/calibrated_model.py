"""
Calibrated prediction model addressing issues found in backtesting:
1. Sinner overrated (33% every Slam) - Elo gap inflated
2. Alcaraz underrated (5-6%) despite being ~equal to Sinner
3. Djokovic overrated - historical Elo too sticky for declining player
4. No form signal - can't detect who's peaking/struggling

Fixes:
- Recency-weighted Elo (recent matches count 3x)
- Logarithmic compression of Elo gaps at the top
- Grand Slam performance factor
- Form signal from last N matches
"""
import numpy as np
import pandas as pd
from collections import defaultdict
from src.elo import EloRating
from src.markov import PlayerServeModel, build_serve_model, prob_win_set
from scipy.special import comb


class RecencyElo:
    """
    Elo with time decay: recent matches have more impact.
    Also tracks Grand Slam-specific performance.
    """

    def __init__(self, k_factor=32, initial_rating=1500, recency_k_boost=1.5):
        self.k_factor = k_factor
        self.initial_rating = initial_rating
        self.recency_k_boost = recency_k_boost
        self.ratings = {}
        self.surface_ratings = {}
        self.slam_ratings = {}
        self.form = {}  # last N match results
        self.match_count = {}

    def get_rating(self, player, surface=None):
        if surface:
            return self.surface_ratings.get((player, surface), self.initial_rating)
        return self.ratings.get(player, self.initial_rating)

    def get_slam_rating(self, player):
        return self.slam_ratings.get(player, self.initial_rating)

    def expected_score(self, rating_a, rating_b):
        return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))

    def update(self, winner, loser, surface=None, is_slam=False, is_recent=False):
        # Boost K-factor for recent matches and slams
        k = self.k_factor
        if is_recent:
            k *= self.recency_k_boost
        if is_slam:
            k *= 1.2

        # Overall rating
        w_rating = self.ratings.get(winner, self.initial_rating)
        l_rating = self.ratings.get(loser, self.initial_rating)
        expected_w = self.expected_score(w_rating, l_rating)

        self.ratings[winner] = w_rating + k * (1 - expected_w)
        self.ratings[loser] = l_rating + k * (0 - (1 - expected_w))

        # Surface rating
        if surface:
            w_surf = self.surface_ratings.get((winner, surface), self.initial_rating)
            l_surf = self.surface_ratings.get((loser, surface), self.initial_rating)
            expected_surf = self.expected_score(w_surf, l_surf)
            self.surface_ratings[(winner, surface)] = w_surf + k * (1 - expected_surf)
            self.surface_ratings[(loser, surface)] = l_surf + k * (0 - (1 - expected_surf))

        # Slam rating (separate tracker)
        if is_slam:
            w_slam = self.slam_ratings.get(winner, self.initial_rating)
            l_slam = self.slam_ratings.get(loser, self.initial_rating)
            expected_slam = self.expected_score(w_slam, l_slam)
            self.slam_ratings[winner] = w_slam + k * 1.5 * (1 - expected_slam)
            self.slam_ratings[loser] = l_slam + k * 1.5 * (0 - (1 - expected_slam))

        # Form tracker (last 20 matches)
        for player, won in [(winner, True), (loser, False)]:
            if player not in self.form:
                self.form[player] = []
            self.form[player].append(won)
            if len(self.form[player]) > 20:
                self.form[player] = self.form[player][-20:]

        self.match_count[winner] = self.match_count.get(winner, 0) + 1
        self.match_count[loser] = self.match_count.get(loser, 0) + 1

    def get_form(self, player, n=10):
        """Win rate over last n matches. Returns 0.5 if insufficient data."""
        history = self.form.get(player, [])
        if len(history) < 5:
            return 0.5
        recent = history[-n:]
        return sum(recent) / len(recent)

    def predict(self, player_a, player_b, surface=None, surface_weight=0.3, slam_weight=0.15):
        """
        Predict with compressed Elo gap and surface/slam blending.
        Uses logarithmic compression to prevent top players from being too dominant.
        """
        overall_a = self.get_rating(player_a)
        overall_b = self.get_rating(player_b)
        slam_a = self.get_slam_rating(player_a)
        slam_b = self.get_slam_rating(player_b)

        if surface:
            surf_a = self.get_rating(player_a, surface)
            surf_b = self.get_rating(player_b, surface)
            base_a = (1 - surface_weight - slam_weight) * overall_a + \
                     surface_weight * surf_a + slam_weight * slam_a
            base_b = (1 - surface_weight - slam_weight) * overall_b + \
                     surface_weight * surf_b + slam_weight * slam_b
        else:
            base_a = (1 - slam_weight) * overall_a + slam_weight * slam_a
            base_b = (1 - slam_weight) * overall_b + slam_weight * slam_b

        # Compress the rating gap using log scaling
        # This prevents huge Elo leads from translating to extreme probabilities
        gap = base_a - base_b
        compressed_gap = np.sign(gap) * 200 * np.log1p(abs(gap) / 200)

        return self.expected_score(compressed_gap / 2, -compressed_gap / 2)


class CalibratedPredictor:
    """
    Calibrated model fixing backtesting issues:
    - Compressed Elo differences (top players closer together)
    - Form signal (recent win rate)
    - Serve model with reduced weight
    - H2H with recency weighting
    """

    def __init__(self, elo: RecencyElo, serve_model: PlayerServeModel):
        self.elo = elo
        self.serve_model = serve_model
        self.h2h_record = {}
        self.h2h_recent = {}  # last 3 years only

    def build_h2h(self, matches_df):
        for _, row in matches_df.iterrows():
            winner = row['winner_name']
            loser = row['loser_name']
            key = tuple(sorted([winner, loser]))
            date = row.get('tourney_date', None)

            if key not in self.h2h_record:
                self.h2h_record[key] = {key[0]: 0, key[1]: 0}
            self.h2h_record[key][winner] += 1

            # Recent H2H (last 3 years)
            if date is not None and hasattr(date, 'year'):
                cutoff = date.max() if hasattr(date, 'max') else pd.Timestamp('2023-01-01')
            if key not in self.h2h_recent:
                self.h2h_recent[key] = {key[0]: 0, key[1]: 0}
            self.h2h_recent[key][winner] += 1

    def build_h2h_with_dates(self, matches_df):
        cutoff = matches_df['tourney_date'].max() - pd.DateOffset(years=3)
        for _, row in matches_df.iterrows():
            winner = row['winner_name']
            loser = row['loser_name']
            key = tuple(sorted([winner, loser]))

            if key not in self.h2h_record:
                self.h2h_record[key] = {key[0]: 0, key[1]: 0}
            self.h2h_record[key][winner] += 1

            if row['tourney_date'] >= cutoff:
                if key not in self.h2h_recent:
                    self.h2h_recent[key] = {key[0]: 0, key[1]: 0}
                self.h2h_recent[key][winner] += 1

    def get_h2h_prob(self, player_a, player_b):
        """H2H with preference for recent meetings."""
        key = tuple(sorted([player_a, player_b]))

        # Try recent H2H first
        if key in self.h2h_recent:
            record = self.h2h_recent[key]
            wins_a = record.get(player_a, 0)
            wins_b = record.get(player_b, 0)
            total = wins_a + wins_b
            if total >= 2:
                return (wins_a + 1) / (total + 2)  # Bayesian smoothing

        # Fall back to all-time
        if key in self.h2h_record:
            record = self.h2h_record[key]
            wins_a = record.get(player_a, 0)
            wins_b = record.get(player_b, 0)
            total = wins_a + wins_b
            if total >= 3:
                return (wins_a + 2) / (total + 4)

        return 0.5

    def get_serve_prob(self, player_a, player_b, surface=None, best_of=5):
        """Serve-based probability with heavy dampening."""
        serve_a = self.serve_model.get_serve_pct(player_a, surface)
        return_a = self.serve_model.get_return_pct(player_a, surface)
        serve_b = self.serve_model.get_serve_pct(player_b, surface)
        return_b = self.serve_model.get_return_pct(player_b, surface)

        p_a_serve = (serve_a + (1 - return_b)) / 2
        p_a_return = (return_a + (1 - serve_b)) / 2

        p_set = prob_win_set(p_a_serve, p_a_return)

        sets_to_win = 3 if best_of == 5 else 2
        p_match = 0
        for losses in range(sets_to_win):
            p_match += comb(sets_to_win - 1 + losses, losses, exact=True) * \
                       (p_set ** sets_to_win) * ((1 - p_set) ** losses)

        # Heavy squash - serve model is directional, not precise
        squash = 0.4
        return 0.5 + (p_match - 0.5) * squash

    def get_form_adjustment(self, player_a, player_b):
        """
        Form-based adjustment: if one player is on a hot streak
        and the other is struggling, shift probability.
        """
        form_a = self.elo.get_form(player_a, n=10)
        form_b = self.elo.get_form(player_b, n=10)

        # Difference from neutral (0.5)
        adj_a = (form_a - 0.5) * 0.15  # max ±7.5% adjustment
        adj_b = (form_b - 0.5) * 0.15

        return adj_a - adj_b

    def predict(self, player_a, player_b, surface=None, best_of=5):
        """
        Combined prediction with calibrated weights:
        - Elo (compressed): 45%
        - Serve model: 20%
        - H2H: 15%
        - Form: 10%
        - Slam performance: 10% (built into Elo)
        """
        elo_prob = self.elo.predict(player_a, player_b, surface)
        serve_prob = self.get_serve_prob(player_a, player_b, surface, best_of)
        h2h_prob = self.get_h2h_prob(player_a, player_b)
        form_adj = self.get_form_adjustment(player_a, player_b)

        # Check H2H data quality
        key = tuple(sorted([player_a, player_b]))
        has_h2h = False
        if key in self.h2h_recent:
            has_h2h = sum(self.h2h_recent[key].values()) >= 2
        elif key in self.h2h_record:
            has_h2h = sum(self.h2h_record[key].values()) >= 3

        if has_h2h:
            base = 0.45 * elo_prob + 0.20 * serve_prob + 0.15 * h2h_prob + 0.20 * 0.5
        else:
            base = 0.55 * elo_prob + 0.25 * serve_prob + 0.20 * 0.5

        # Apply form adjustment
        prob = base + form_adj

        # Clamp to reasonable range
        return max(0.05, min(0.95, prob))

    def predict_detailed(self, player_a, player_b, surface=None, best_of=5):
        elo_prob = self.elo.predict(player_a, player_b, surface)
        serve_prob = self.get_serve_prob(player_a, player_b, surface, best_of)
        h2h_prob = self.get_h2h_prob(player_a, player_b)
        form_a = self.elo.get_form(player_a)
        form_b = self.elo.get_form(player_b)
        combined = self.predict(player_a, player_b, surface, best_of)

        return {
            'combined': combined,
            'elo': elo_prob,
            'serve': serve_prob,
            'h2h': h2h_prob,
            'form_a': form_a,
            'form_b': form_b,
        }


def build_calibrated_model(matches_df):
    """Build the calibrated model with recency-weighted Elo."""
    print('Building recency-weighted Elo...')
    elo = RecencyElo(k_factor=28, recency_k_boost=2.0)

    matches_df = matches_df.sort_values('tourney_date').reset_index(drop=True)
    max_date = matches_df['tourney_date'].max()
    recency_cutoff = max_date - pd.DateOffset(years=2)

    slam_levels = {'G'}  # Grand Slams in the dataset

    for _, row in matches_df.iterrows():
        winner = row['winner_name']
        loser = row['loser_name']
        surface = row.get('surface', None)
        is_recent = row['tourney_date'] >= recency_cutoff
        is_slam = row.get('tourney_level', '') == 'G'

        elo.update(winner, loser, surface, is_slam=is_slam, is_recent=is_recent)

    print('Building serve model...')
    serve_model = build_serve_model(matches_df)

    predictor = CalibratedPredictor(elo, serve_model)

    print('Building H2H records...')
    predictor.build_h2h_with_dates(matches_df)

    return predictor


if __name__ == '__main__':
    from src.data_loader import load_matches

    print('Loading ATP data...')
    matches = load_matches(start_year=2000)

    predictor = build_calibrated_model(matches)

    players = ['Jannik Sinner', 'Carlos Alcaraz', 'Novak Djokovic',
               'Alexander Zverev', 'Daniil Medvedev', 'Taylor Fritz',
               'Jack Draper', 'Ben Shelton', 'Felix Auger Aliassime']

    print(f'\n{"Player":<26} {"Elo":>6} {"Grass":>6} {"Slam":>6} {"Form":>6}')
    print('-' * 55)
    for p in players:
        overall = predictor.elo.get_rating(p)
        grass = predictor.elo.get_rating(p, 'Grass')
        slam = predictor.elo.get_slam_rating(p)
        form = predictor.elo.get_form(p)
        print(f'{p:<26} {overall:>6.0f} {grass:>6.0f} {slam:>6.0f} {form:>5.0%}')

    print(f'\n{"Matchup":<42} {"Old":>6} {"New":>6} {"Diff":>6}')
    print('-' * 62)

    # Compare old vs new for key matchups
    from src.combined_model import build_combined_model
    old_predictor = build_combined_model(matches)

    matchups = [
        ('Jannik Sinner', 'Carlos Alcaraz', 'Grass'),
        ('Jannik Sinner', 'Carlos Alcaraz', 'Hard'),
        ('Jannik Sinner', 'Novak Djokovic', 'Grass'),
        ('Carlos Alcaraz', 'Novak Djokovic', 'Hard'),
        ('Jannik Sinner', 'Alexander Zverev', 'Clay'),
        ('Carlos Alcaraz', 'Alexander Zverev', 'Clay'),
        ('Alexander Zverev', 'Novak Djokovic', 'Clay'),
        ('Jannik Sinner', 'Taylor Fritz', 'Grass'),
        ('Carlos Alcaraz', 'Daniil Medvedev', 'Hard'),
    ]

    for p1, p2, surface in matchups:
        old = old_predictor.predict(p1, p2, surface=surface, best_of=5)
        new = predictor.predict(p1, p2, surface=surface, best_of=5)
        diff = new - old
        label = f'{p1} vs {p2} ({surface})'
        print(f'{label:<42} {old:>5.1%} {new:>5.1%} {diff:>+5.1%}')
