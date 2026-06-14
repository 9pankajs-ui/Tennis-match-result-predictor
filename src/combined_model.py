import numpy as np
import pandas as pd
from src.elo import EloRating, build_elo_from_matches
from src.markov import prob_win_match, PlayerServeModel, build_serve_model


class CombinedPredictor:
    """
    Combines Elo ratings with serve/return Markov model.

    The Markov model overpredicts because it assumes point independence.
    In reality, momentum, nerves, and tactical adjustments create variance.
    We use the Markov output as a feature blended with Elo.
    """

    def __init__(self, elo: EloRating, serve_model: PlayerServeModel,
                 elo_weight=0.5, markov_weight=0.3, h2h_weight=0.2):
        self.elo = elo
        self.serve_model = serve_model
        self.elo_weight = elo_weight
        self.markov_weight = markov_weight
        self.h2h_weight = h2h_weight
        self.h2h_record = {}

    def build_h2h(self, matches_df):
        """Build head-to-head records from match data."""
        for _, row in matches_df.iterrows():
            winner = row['winner_name']
            loser = row['loser_name']
            key = tuple(sorted([winner, loser]))

            if key not in self.h2h_record:
                self.h2h_record[key] = {key[0]: 0, key[1]: 0}

            self.h2h_record[key][winner] += 1

    def get_h2h_prob(self, player_a, player_b):
        """Get win probability from H2H record. Returns 0.5 if insufficient data."""
        key = tuple(sorted([player_a, player_b]))
        if key not in self.h2h_record:
            return 0.5

        record = self.h2h_record[key]
        wins_a = record.get(player_a, 0)
        wins_b = record.get(player_b, 0)
        total = wins_a + wins_b

        if total < 3:
            return 0.5

        # Regress toward 0.5 for small samples
        return (wins_a + 2) / (total + 4)

    def get_markov_prob(self, player_a, player_b, surface=None, best_of=5):
        """
        Get Markov chain probability with dampening.
        Regresses serve/return stats toward tour average to reduce overconfidence.
        """
        # Get raw stats
        serve_a = self.serve_model.get_serve_pct(player_a, surface)
        return_a = self.serve_model.get_return_pct(player_a, surface)
        serve_b = self.serve_model.get_serve_pct(player_b, surface)
        return_b = self.serve_model.get_return_pct(player_b, surface)

        # Matchup-adjusted: A's serve effectiveness vs B's return
        p_a_serve = (serve_a + (1 - return_b)) / 2
        p_a_return = (return_a + (1 - serve_b)) / 2

        # The raw Markov model overpredicts because it assumes point independence.
        # In reality, variance from momentum/nerves/tactics compresses outcomes.
        # We compute at the SET level (less compounding) then use a logistic
        # squash to keep predictions in a realistic range.
        from src.markov import prob_win_set
        p_set = prob_win_set(p_a_serve, p_a_return)

        # Convert set win probability to match probability using binomial
        # but cap at realistic levels
        sets_to_win = 3 if best_of == 5 else 2
        total_sets = best_of

        # Simple binomial expansion for sets
        from scipy.special import comb
        p_match = 0
        for losses in range(sets_to_win):
            p_match += comb(sets_to_win - 1 + losses, losses, exact=True) * \
                       (p_set ** sets_to_win) * ((1 - p_set) ** losses)

        # Squash toward 0.5 to account for real-world variance
        # This models the "anything can happen" factor in tennis
        squash = 0.6  # 1.0 = no squash, 0.0 = always 50/50
        p_match = 0.5 + (p_match - 0.5) * squash

        return p_match

    def predict(self, player_a, player_b, surface=None, best_of=5):
        """Combined prediction blending Elo, Markov, and H2H."""
        elo_prob = self.elo.predict(player_a, player_b, surface)
        markov_prob = self.get_markov_prob(player_a, player_b, surface, best_of)
        h2h_prob = self.get_h2h_prob(player_a, player_b)

        # Check if H2H has enough data
        key = tuple(sorted([player_a, player_b]))
        h2h_total = 0
        if key in self.h2h_record:
            h2h_total = sum(self.h2h_record[key].values())

        if h2h_total < 3:
            # Not enough H2H, redistribute weight
            adjusted_elo_w = self.elo_weight + self.h2h_weight * 0.6
            adjusted_markov_w = self.markov_weight + self.h2h_weight * 0.4
            prob = adjusted_elo_w * elo_prob + adjusted_markov_w * markov_prob
        else:
            prob = (self.elo_weight * elo_prob +
                    self.markov_weight * markov_prob +
                    self.h2h_weight * h2h_prob)

        return prob

    def predict_detailed(self, player_a, player_b, surface=None, best_of=5):
        """Return prediction with component breakdown."""
        elo_prob = self.elo.predict(player_a, player_b, surface)
        markov_prob = self.get_markov_prob(player_a, player_b, surface, best_of)
        h2h_prob = self.get_h2h_prob(player_a, player_b)
        combined = self.predict(player_a, player_b, surface, best_of)

        return {
            'player_a': player_a,
            'player_b': player_b,
            'combined': combined,
            'elo': elo_prob,
            'markov': markov_prob,
            'h2h': h2h_prob,
            'serve_a': self.serve_model.get_serve_pct(player_a, surface),
            'return_a': self.serve_model.get_return_pct(player_a, surface),
            'serve_b': self.serve_model.get_serve_pct(player_b, surface),
            'return_b': self.serve_model.get_return_pct(player_b, surface),
        }


def build_combined_model(matches_df):
    """Build the full combined model from match data."""
    print('Building Elo ratings...')
    elo = build_elo_from_matches(matches_df)

    print('Building serve/return model...')
    serve_model = build_serve_model(matches_df)

    predictor = CombinedPredictor(elo, serve_model)

    print('Building H2H records...')
    predictor.build_h2h(matches_df)

    return predictor


if __name__ == '__main__':
    from src.data_loader import load_matches

    print('Loading ATP data...')
    matches = load_matches(start_year=2000)

    predictor = build_combined_model(matches)

    players = ['Jannik Sinner', 'Carlos Alcaraz', 'Novak Djokovic',
               'Alexander Zverev', 'Daniil Medvedev', 'Jack Draper', 'Taylor Fritz']

    print(f'\n{"Matchup":<45} {"Combined":>9} {"Elo":>7} {"Markov":>8} {"H2H":>7}')
    print('-' * 80)

    for i, p1 in enumerate(players):
        for p2 in players[i+1:]:
            d = predictor.predict_detailed(p1, p2, surface='Grass', best_of=5)
            label = f'{p1} vs {p2}'
            print(f'{label:<45} {d["combined"]:>8.1%} {d["elo"]:>7.1%} {d["markov"]:>7.1%} {d["h2h"]:>7.1%}')

    print(f'\n=== Player Serve/Return Stats on Grass ===')
    print(f'{"Player":<25} {"Serve%":<9} {"Return%":<10}')
    print('-' * 45)
    for p in players:
        s = predictor.serve_model.get_serve_pct(p, 'Grass')
        r = predictor.serve_model.get_return_pct(p, 'Grass')
        print(f'{p:<25} {s:<9.1%} {r:<10.1%}')
