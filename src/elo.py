import pandas as pd
import numpy as np


class EloRating:
    def __init__(self, k_factor=32, initial_rating=1500):
        self.k_factor = k_factor
        self.initial_rating = initial_rating
        self.ratings = {}
        self.surface_ratings = {}

    def get_rating(self, player, surface=None):
        if surface:
            key = (player, surface)
            return self.surface_ratings.get(key, self.initial_rating)
        return self.ratings.get(player, self.initial_rating)

    def expected_score(self, rating_a, rating_b):
        return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))

    def update(self, winner, loser, surface=None):
        winner_rating = self.get_rating(winner)
        loser_rating = self.get_rating(loser)

        expected_win = self.expected_score(winner_rating, loser_rating)

        self.ratings[winner] = winner_rating + self.k_factor * (1 - expected_win)
        self.ratings[loser] = loser_rating + self.k_factor * (0 - (1 - expected_win))

        if surface:
            w_surf = self.get_rating(winner, surface)
            l_surf = self.get_rating(loser, surface)
            expected_surf = self.expected_score(w_surf, l_surf)
            self.surface_ratings[(winner, surface)] = w_surf + self.k_factor * (1 - expected_surf)
            self.surface_ratings[(loser, surface)] = l_surf + self.k_factor * (0 - (1 - expected_surf))

    def predict(self, player_a, player_b, surface=None, surface_weight=0.3):
        overall_a = self.get_rating(player_a)
        overall_b = self.get_rating(player_b)

        if surface:
            surf_a = self.get_rating(player_a, surface)
            surf_b = self.get_rating(player_b, surface)
            blended_a = (1 - surface_weight) * overall_a + surface_weight * surf_a
            blended_b = (1 - surface_weight) * overall_b + surface_weight * surf_b
        else:
            blended_a = overall_a
            blended_b = overall_b

        return self.expected_score(blended_a, blended_b)

    def get_top_players(self, n=20, surface=None):
        if surface:
            filtered = {k: v for k, v in self.surface_ratings.items() if k[1] == surface}
            sorted_players = sorted(filtered.items(), key=lambda x: x[1], reverse=True)
            return [(player, rating) for (player, _), rating in sorted_players[:n]]
        else:
            sorted_players = sorted(self.ratings.items(), key=lambda x: x[1], reverse=True)
            return sorted_players[:n]


def build_elo_from_matches(matches_df, surface_col='surface'):
    elo = EloRating()

    matches_df = matches_df.sort_values(['tourney_date', 'round']).reset_index(drop=True)

    for _, row in matches_df.iterrows():
        winner = row['winner_name']
        loser = row['loser_name']
        surface = row.get(surface_col, None)
        elo.update(winner, loser, surface)

    return elo


if __name__ == '__main__':
    elo = EloRating()

    test_matches = [
        ('Djokovic', 'Alcaraz', 'Grass'),
        ('Alcaraz', 'Sinner', 'Grass'),
        ('Sinner', 'Djokovic', 'Hard'),
        ('Alcaraz', 'Djokovic', 'Grass'),
        ('Sinner', 'Alcaraz', 'Hard'),
    ]

    for winner, loser, surface in test_matches:
        elo.update(winner, loser, surface)

    print("=== Overall Ratings ===")
    for player, rating in elo.get_top_players():
        print(f"  {player}: {rating:.1f}")

    print("\n=== Grass Court Ratings ===")
    for player, rating in elo.get_top_players(surface='Grass'):
        print(f"  {player}: {rating:.1f}")

    print("\n=== Predictions (Grass) ===")
    players = ['Djokovic', 'Alcaraz', 'Sinner']
    for i, p1 in enumerate(players):
        for p2 in players[i+1:]:
            prob = elo.predict(p1, p2, surface='Grass')
            print(f"  {p1} vs {p2}: {p1} wins {prob:.1%}")
