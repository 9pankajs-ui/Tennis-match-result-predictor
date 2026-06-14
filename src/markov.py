import numpy as np
import pandas as pd
from scipy.special import comb


def prob_win_game_on_serve(p):
    """
    Probability of winning a service game given point win probability p.
    Uses the exact Markov chain solution for a tennis game (deuce modeled).
    """
    # Probability of reaching deuce from 0-0
    # Player needs to win 3 of first 6 points symmetrically with opponent
    # States: points won by server vs returner

    # Direct wins without deuce: win 4 points, opponent wins 0,1,2,3
    q = 1 - p
    prob_no_deuce_win = 0
    for i in range(4):  # opponent wins i points before server wins 4
        prob_no_deuce_win += comb(3 + i, i, exact=True) * (p ** 4) * (q ** i)

    # Probability of reaching deuce (3-3 in points before either gets to 4)
    prob_deuce = comb(6, 3, exact=True) * (p ** 3) * (q ** 3)

    # Probability of winning from deuce
    prob_win_deuce = (p ** 2) / (p ** 2 + q ** 2)

    return prob_no_deuce_win + prob_deuce * prob_win_deuce


def prob_win_tiebreak(p_serve, p_return):
    """
    Probability of winning a tiebreak (first to 7, win by 2).
    Player A serves first point, then service alternates every 2 points.
    At 6-6+ it cycles with period 4 points (2 each), solve deuce analytically.
    """

    def who_serves(total_points):
        if total_points == 0:
            return True
        return ((total_points - 1) // 2) % 2 == 0

    # At 6-6 in tiebreak, serves cycle: A, B, A, B (period 2 each = 4 points)
    # Probability of winning a "deuce cycle" of 2 points:
    # Point 1: A serves (at total_points=12, who_serves(12) )
    # After 6-6, total points is 12. who_serves(12): ((12-1)//2)%2 = (5)%2 = 1 -> False (B serves)
    # Actually let's compute: at 6-6 we've played 12 points.
    # Point 13 (total=12): ((12-1)//2)%2 = (5)%2 = 1 -> B serves first in deuce
    # Point 14 (total=13): ((13-1)//2)%2 = (6)%2 = 0 -> A serves
    # So at deuce: B serves, then A serves
    p_deuce_point1 = p_return  # B is serving, A wins return point
    p_deuce_point2 = p_serve   # A is serving, A wins serve point

    # P(A wins from deuce) = P(win both) / (P(win both) + P(lose both))
    # Because if they split, we're back at deuce
    p_win_both = p_deuce_point1 * p_deuce_point2
    p_lose_both = (1 - p_deuce_point1) * (1 - p_deuce_point2)
    p_deuce_win = p_win_both / (p_win_both + p_lose_both) if (p_win_both + p_lose_both) > 0 else 0.5

    # Build up from scores (a, b) where a, b in [0..6]
    # At (6, 6) -> use deuce formula
    prob = {}
    prob[(6, 6)] = p_deuce_win

    # Fill all terminal states where one player has won
    for a in range(7):
        for b in range(7):
            if a == 7 or b == 7:
                continue
            if (a, b) in prob:
                continue
            # Will be filled below
            pass

    # Work backwards from (6,6) through all scores
    # Process by total points descending
    for total in range(11, -1, -1):
        for a in range(min(total, 6), -1, -1):
            b = total - a
            if b < 0 or b > 6:
                continue
            if (a, b) in prob:
                continue

            points_played = a + b
            serving = who_serves(points_played)
            p_point = p_serve if serving else p_return

            # Next states
            p_a_plus = _get_or_terminal(prob, a + 1, b, p_deuce_win)
            p_b_plus = _get_or_terminal(prob, a, b + 1, p_deuce_win)

            prob[(a, b)] = p_point * p_a_plus + (1 - p_point) * p_b_plus

    return prob[(0, 0)]


def _get_or_terminal(prob, a, b, p_deuce_win):
    """Get probability from table, handling terminal tiebreak states."""
    if (a, b) in prob:
        return prob[(a, b)]
    # Terminal: someone reached 7 with lead >= 2
    if a == 7 and b <= 5:
        return 1.0
    if b == 7 and a <= 5:
        return 0.0
    # 7-6 or 6-7 shouldn't happen in standard path (6-6 goes to deuce)
    # But (7, b<6) or (a<6, 7) are wins/losses
    if a == 7:
        return 1.0
    if b == 7:
        return 0.0
    return prob.get((a, b), 0.5)


def prob_win_set(p_serve, p_return):
    """
    Probability of winning a set given serve/return point win probabilities.
    Models game-by-game with tiebreak at 6-6.
    """
    p_hold = prob_win_game_on_serve(p_serve)
    p_break = prob_win_game_on_serve(p_return)

    # Build bottom-up for all reachable set scores
    # Scores go from (0,0) to max (7,6) or (6,7) via tiebreak
    # Only (6,6) leads to tiebreak; all other wins are at 6 with 2+ gap or 7-5

    prob = {}

    # Terminal states
    for a in range(8):
        for b in range(8):
            if a == 6 and b == 6:
                prob[(a, b)] = prob_win_tiebreak(p_serve, p_return)
            elif a >= 6 and b <= a - 2 and b <= 6:
                prob[(a, b)] = 1.0
            elif b >= 6 and a <= b - 2 and a <= 6:
                prob[(a, b)] = 0.0

    # Fill backwards from high scores to (0,0)
    # Process in reverse order of total games
    for total in range(11, -1, -1):
        for a in range(min(total, 6), -1, -1):
            b = total - a
            if b < 0 or b > 6:
                continue
            if (a, b) in prob:
                continue

            total_games = a + b
            if total_games % 2 == 0:
                p_win_game = p_hold
            else:
                p_win_game = p_break

            prob[(a, b)] = p_win_game * prob[(a + 1, b)] + (1 - p_win_game) * prob[(a, b + 1)]

    return prob[(0, 0)]


def prob_win_match(p_serve, p_return, best_of=5):
    """
    Probability of winning a best-of-3 or best-of-5 match.
    """
    p_set = prob_win_set(p_serve, p_return)
    sets_to_win = 3 if best_of == 5 else 2

    # Binomial-like: win sets_to_win before opponent does
    memo = {}

    def _prob(a, b):
        if a == sets_to_win:
            return 1.0
        if b == sets_to_win:
            return 0.0

        key = (a, b)
        if key in memo:
            return memo[key]

        result = p_set * _prob(a + 1, b) + (1 - p_set) * _prob(a, b + 1)
        memo[key] = result
        return result

    return _prob(0, 0)


class PlayerServeModel:
    """
    Estimates player serve/return effectiveness from match-level stats.
    Maintains running averages with recency weighting.
    """

    def __init__(self, decay=0.95):
        self.decay = decay
        self.serve_won = {}     # player -> weighted serve points won
        self.serve_total = {}   # player -> weighted serve points played
        self.return_won = {}
        self.return_total = {}
        self.surface_serve_won = {}
        self.surface_serve_total = {}
        self.surface_return_won = {}
        self.surface_return_total = {}

    def update(self, player, serve_won, serve_total, return_won, return_total, surface=None):
        if serve_total == 0 or return_total == 0:
            return

        # Decay existing stats
        if player in self.serve_won:
            self.serve_won[player] *= self.decay
            self.serve_total[player] *= self.decay
            self.return_won[player] *= self.decay
            self.return_total[player] *= self.decay

        self.serve_won[player] = self.serve_won.get(player, 0) + serve_won
        self.serve_total[player] = self.serve_total.get(player, 0) + serve_total
        self.return_won[player] = self.return_won.get(player, 0) + return_won
        self.return_total[player] = self.return_total.get(player, 0) + return_total

        if surface:
            key = (player, surface)
            if key in self.surface_serve_won:
                self.surface_serve_won[key] *= self.decay
                self.surface_serve_total[key] *= self.decay
                self.surface_return_won[key] *= self.decay
                self.surface_return_total[key] *= self.decay

            self.surface_serve_won[key] = self.surface_serve_won.get(key, 0) + serve_won
            self.surface_serve_total[key] = self.surface_serve_total.get(key, 0) + serve_total
            self.surface_return_won[key] = self.surface_return_won.get(key, 0) + return_won
            self.surface_return_total[key] = self.surface_return_total.get(key, 0) + return_total

    def get_serve_pct(self, player, surface=None, surface_weight=0.3):
        overall = self._safe_div(self.serve_won.get(player, 0), self.serve_total.get(player, 0), 0.62)

        if surface:
            key = (player, surface)
            surf = self._safe_div(
                self.surface_serve_won.get(key, 0),
                self.surface_serve_total.get(key, 0),
                overall
            )
            return (1 - surface_weight) * overall + surface_weight * surf
        return overall

    def get_return_pct(self, player, surface=None, surface_weight=0.3):
        overall = self._safe_div(self.return_won.get(player, 0), self.return_total.get(player, 0), 0.38)

        if surface:
            key = (player, surface)
            surf = self._safe_div(
                self.surface_return_won.get(key, 0),
                self.surface_return_total.get(key, 0),
                overall
            )
            return (1 - surface_weight) * overall + surface_weight * surf
        return overall

    def _safe_div(self, num, denom, default):
        if denom < 10:
            return default
        return num / denom

    def predict_match(self, player_a, player_b, surface=None, best_of=5):
        p_serve_a = self.get_serve_pct(player_a, surface)
        p_return_a = self.get_return_pct(player_a, surface)
        p_serve_b = self.get_serve_pct(player_b, surface)
        p_return_b = self.get_return_pct(player_b, surface)

        # Player A's serve point win % = their serve ability vs B's return ability
        # Adjust: average of A's serve strength and (1 - B's return strength) baseline
        p_a_on_serve = (p_serve_a + (1 - p_return_b)) / 2
        p_a_on_return = (p_return_a + (1 - p_serve_b)) / 2

        return prob_win_match(p_a_on_serve, p_a_on_return, best_of)


def build_serve_model(matches_df):
    """Build serve model from match data with serve statistics."""
    model = PlayerServeModel()

    matches_df = matches_df.sort_values('tourney_date').reset_index(drop=True)

    for _, row in matches_df.iterrows():
        surface = row.get('surface', None)

        # Winner's serve stats
        w_svpt = row.get('w_svpt', 0)
        w_1st_won = row.get('w_1stWon', 0)
        w_2nd_won = row.get('w_2ndWon', 0)

        # Loser's serve stats
        l_svpt = row.get('l_svpt', 0)
        l_1st_won = row.get('l_1stWon', 0)
        l_2nd_won = row.get('l_2ndWon', 0)

        if pd.isna(w_svpt) or pd.isna(l_svpt) or w_svpt == 0 or l_svpt == 0:
            continue

        w_serve_won = w_1st_won + w_2nd_won
        l_serve_won = l_1st_won + l_2nd_won

        # Return points: opponent's serve points - opponent's serve points won
        w_return_won = l_svpt - l_serve_won
        l_return_won = w_svpt - w_serve_won

        winner = row['winner_name']
        loser = row['loser_name']

        model.update(winner, w_serve_won, w_svpt, w_return_won, l_svpt, surface)
        model.update(loser, l_serve_won, l_svpt, l_return_won, w_svpt, surface)

    return model


if __name__ == '__main__':
    # Demo: show how point win % translates to match win %
    print('=== Point Win % → Match Win % (Best of 5) ===')
    print(f'{"Serve%":<8} {"Return%":<9} {"Game%":<8} {"Set%":<8} {"Match%":<8}')
    print('-' * 45)

    for serve_pct in [0.60, 0.62, 0.64, 0.66, 0.68, 0.70]:
        return_pct = 1 - serve_pct + 0.05  # slightly better on return than average
        game_pct = prob_win_game_on_serve(serve_pct)
        set_pct = prob_win_set(serve_pct, return_pct)
        match_pct = prob_win_match(serve_pct, return_pct, best_of=5)
        print(f'{serve_pct:<8.0%} {return_pct:<9.0%} {game_pct:<8.1%} {set_pct:<8.1%} {match_pct:<8.1%}')

    print('\n=== Loading real data and building serve model ===')
    from src.data_loader import load_matches

    matches = load_matches(start_year=2000)
    model = build_serve_model(matches)

    players = ['Jannik Sinner', 'Carlos Alcaraz', 'Novak Djokovic',
               'Alexander Zverev', 'Daniil Medvedev', 'Jack Draper', 'Taylor Fritz']

    print(f'\n{"Player":<25} {"Serve%":<9} {"Return%":<10} {"Grass Srv%":<11} {"Grass Ret%":<11}')
    print('-' * 65)
    for p in players:
        s = model.get_serve_pct(p)
        r = model.get_return_pct(p)
        sg = model.get_serve_pct(p, 'Grass')
        rg = model.get_return_pct(p, 'Grass')
        print(f'{p:<25} {s:<9.1%} {r:<10.1%} {sg:<11.1%} {rg:<11.1%}')

    print('\n=== Head-to-Head Match Predictions (Grass, Best of 5) ===')
    for i, p1 in enumerate(players):
        for p2 in players[i+1:]:
            prob = model.predict_match(p1, p2, surface='Grass', best_of=5)
            if prob > 0.5:
                print(f'  {p1} vs {p2}: {p1} {prob:.1%}')
            else:
                print(f'  {p1} vs {p2}: {p2} {1-prob:.1%}')
