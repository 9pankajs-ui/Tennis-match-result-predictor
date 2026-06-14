"""
Feature engineering for tennis match prediction.
Extracts player-level rolling statistics from match history.
"""
import numpy as np
import pandas as pd
from collections import defaultdict


class PlayerStats:
    """Maintains rolling statistics for a single player."""

    def __init__(self, decay=0.95):
        self.decay = decay
        # Serve stats (weighted rolling)
        self.serve_pts_won = 0
        self.serve_pts_total = 0
        self.first_serve_in = 0
        self.first_serve_total = 0
        self.first_serve_won = 0
        self.first_serve_in_count = 0
        self.second_serve_won = 0
        self.second_serve_count = 0
        self.aces = 0
        self.dfs = 0
        self.serve_games = 0

        # Return stats
        self.return_pts_won = 0
        self.return_pts_total = 0

        # Break point stats
        self.bp_saved = 0
        self.bp_faced = 0
        self.bp_converted = 0
        self.bp_opportunities = 0

        # Match outcomes (for form)
        self.results = []  # list of (won: bool, surface, is_slam, date)

        # Tiebreak record
        self.tb_won = 0
        self.tb_played = 0

        # Deciding set record (3rd set in BO3, 5th in BO5)
        self.decider_won = 0
        self.decider_played = 0

        # Comeback wins (lost first set, won match)
        self.comeback_won = 0
        self.comeback_chances = 0

        # Match duration tracking (fatigue)
        self.recent_minutes = []  # last 5 matches

        # Surface-specific serve/return
        self.surface_serve_won = defaultdict(float)
        self.surface_serve_total = defaultdict(float)
        self.surface_return_won = defaultdict(float)
        self.surface_return_total = defaultdict(float)

        # Tournament-specific performance
        self.tourney_results = defaultdict(list)  # tourney_name -> [bool]

    def update(self, row, is_winner):
        """Update stats from a match row."""
        prefix = 'w_' if is_winner else 'l_'
        opp_prefix = 'l_' if is_winner else 'w_'
        surface = row.get('surface', 'Hard')
        is_slam = row.get('tourney_level', '') == 'G'

        # Decay existing stats
        self._decay_all()

        # Serve stats
        svpt = row.get(f'{prefix}svpt', 0)
        first_in = row.get(f'{prefix}1stIn', 0)
        first_won = row.get(f'{prefix}1stWon', 0)
        second_won = row.get(f'{prefix}2ndWon', 0)
        aces = row.get(f'{prefix}ace', 0)
        dfs = row.get(f'{prefix}df', 0)
        sv_gms = row.get(f'{prefix}SvGms', 0)
        bp_saved = row.get(f'{prefix}bpSaved', 0)
        bp_faced = row.get(f'{prefix}bpFaced', 0)

        if pd.notna(svpt) and svpt > 0:
            self.serve_pts_won += first_won + second_won
            self.serve_pts_total += svpt
            self.first_serve_in += first_in
            self.first_serve_total += svpt
            if first_in > 0:
                self.first_serve_won += first_won
                self.first_serve_in_count += first_in
            second_count = svpt - first_in
            if second_count > 0:
                self.second_serve_won += second_won
                self.second_serve_count += second_count
            self.aces += aces
            self.dfs += dfs
            self.serve_games += sv_gms
            self.bp_saved += bp_saved
            self.bp_faced += bp_faced

            # Surface specific
            self.surface_serve_won[surface] += first_won + second_won
            self.surface_serve_total[surface] += svpt

        # Return stats (opponent's serve points)
        opp_svpt = row.get(f'{opp_prefix}svpt', 0)
        opp_first_won = row.get(f'{opp_prefix}1stWon', 0)
        opp_second_won = row.get(f'{opp_prefix}2ndWon', 0)

        if pd.notna(opp_svpt) and opp_svpt > 0:
            opp_serve_won = opp_first_won + opp_second_won
            self.return_pts_won += opp_svpt - opp_serve_won
            self.return_pts_total += opp_svpt

            self.surface_return_won[surface] += opp_svpt - opp_serve_won
            self.surface_return_total[surface] += opp_svpt

        # Break points converted (opponent's bp faced = my bp opportunities)
        opp_bp_faced = row.get(f'{opp_prefix}bpFaced', 0)
        opp_bp_saved = row.get(f'{opp_prefix}bpSaved', 0)
        if pd.notna(opp_bp_faced) and opp_bp_faced > 0:
            self.bp_converted += opp_bp_faced - opp_bp_saved
            self.bp_opportunities += opp_bp_faced

        # Parse score for tiebreaks, deciding sets, comebacks
        score = row.get('score', '')
        best_of = row.get('best_of', 3)
        if isinstance(score, str) and score:
            self._parse_score(score, is_winner, best_of)

        # Duration
        minutes = row.get('minutes', 0)
        if pd.notna(minutes) and minutes > 0:
            self.recent_minutes.append(minutes)
            if len(self.recent_minutes) > 5:
                self.recent_minutes = self.recent_minutes[-5:]

        # Form
        self.results.append(is_winner)
        if len(self.results) > 30:
            self.results = self.results[-30:]

        # Tournament history
        tourney = row.get('tourney_name', '')
        if tourney:
            self.tourney_results[tourney].append(is_winner)

    def _decay_all(self):
        d = self.decay
        self.serve_pts_won *= d
        self.serve_pts_total *= d
        self.first_serve_in *= d
        self.first_serve_total *= d
        self.first_serve_won *= d
        self.first_serve_in_count *= d
        self.second_serve_won *= d
        self.second_serve_count *= d
        self.aces *= d
        self.dfs *= d
        self.serve_games *= d
        self.return_pts_won *= d
        self.return_pts_total *= d
        self.bp_saved *= d
        self.bp_faced *= d
        self.bp_converted *= d
        self.bp_opportunities *= d

        for surface in list(self.surface_serve_won.keys()):
            self.surface_serve_won[surface] *= d
            self.surface_serve_total[surface] *= d
            self.surface_return_won[surface] *= d
            self.surface_return_total[surface] *= d

    def _parse_score(self, score, is_winner, best_of):
        """Parse score string for tiebreaks, deciding sets, comebacks."""
        try:
            sets = score.replace('RET', '').replace('W/O', '').strip().split(' ')
            sets = [s for s in sets if s and '-' in s]

            # Count tiebreaks
            for s in sets:
                if '(' in s:
                    self.tb_played += 1
                    # Determine if this player won the tiebreak
                    main_score = s.split('(')[0]
                    parts = main_score.split('-')
                    if len(parts) == 2:
                        try:
                            a, b = int(parts[0]), int(parts[1])
                            if is_winner and a > b:
                                self.tb_won += 1
                            elif not is_winner and b > a:
                                self.tb_won += 1
                        except ValueError:
                            pass

            # Deciding set
            decider_needed = 3 if best_of == 5 else 2
            if len(sets) == best_of:
                self.decider_played += 1
                if is_winner:
                    self.decider_won += 1

            # Comeback (lost first set, won match)
            if len(sets) >= 2 and is_winner:
                first_set = sets[0].split('(')[0].split('-')
                if len(first_set) == 2:
                    try:
                        a, b = int(first_set[0]), int(first_set[1])
                        if a < b:
                            self.comeback_chances += 1
                            self.comeback_won += 1
                    except ValueError:
                        pass
            elif len(sets) >= 2 and not is_winner:
                first_set = sets[0].split('(')[0].split('-')
                if len(first_set) == 2:
                    try:
                        a, b = int(first_set[0]), int(first_set[1])
                        if a > b:  # winner won first set, I lost first set
                            self.comeback_chances += 1
                    except ValueError:
                        pass
        except Exception:
            pass

    def _safe_div(self, num, denom, default=0.5):
        if denom < 5:
            return default
        return num / denom

    def get_features(self, surface=None):
        """Return feature dict for this player."""
        features = {}

        # Serve effectiveness
        features['serve_win_pct'] = self._safe_div(self.serve_pts_won, self.serve_pts_total, 0.63)
        features['first_serve_in_pct'] = self._safe_div(self.first_serve_in, self.first_serve_total, 0.60)
        features['first_serve_won_pct'] = self._safe_div(self.first_serve_won, self.first_serve_in_count, 0.72)
        features['second_serve_won_pct'] = self._safe_div(self.second_serve_won, self.second_serve_count, 0.50)
        features['ace_rate'] = self._safe_div(self.aces, self.serve_pts_total, 0.07)
        features['df_rate'] = self._safe_div(self.dfs, self.serve_pts_total, 0.03)

        # Return effectiveness
        features['return_win_pct'] = self._safe_div(self.return_pts_won, self.return_pts_total, 0.37)

        # Break point stats
        features['bp_save_pct'] = self._safe_div(self.bp_saved, self.bp_faced, 0.62)
        features['bp_convert_pct'] = self._safe_div(self.bp_converted, self.bp_opportunities, 0.40)

        # Clutch stats
        features['tb_win_pct'] = self._safe_div(self.tb_won, self.tb_played, 0.50)
        features['decider_win_pct'] = self._safe_div(self.decider_won, self.decider_played, 0.50)
        features['comeback_pct'] = self._safe_div(self.comeback_won, self.comeback_chances, 0.30)

        # Form (recent results)
        features['form_5'] = np.mean(self.results[-5:]) if len(self.results) >= 5 else 0.5
        features['form_10'] = np.mean(self.results[-10:]) if len(self.results) >= 5 else 0.5
        features['form_20'] = np.mean(self.results[-20:]) if len(self.results) >= 5 else 0.5

        # Fatigue
        features['recent_match_load'] = sum(self.recent_minutes) / 60 if self.recent_minutes else 0
        features['avg_match_duration'] = np.mean(self.recent_minutes) if self.recent_minutes else 90

        # Surface-specific
        if surface:
            features['surface_serve_pct'] = self._safe_div(
                self.surface_serve_won.get(surface, 0),
                self.surface_serve_total.get(surface, 0), features['serve_win_pct'])
            features['surface_return_pct'] = self._safe_div(
                self.surface_return_won.get(surface, 0),
                self.surface_return_total.get(surface, 0), features['return_win_pct'])
        else:
            features['surface_serve_pct'] = features['serve_win_pct']
            features['surface_return_pct'] = features['return_win_pct']

        return features


class FeatureBuilder:
    """Builds match-level features from two players' stats."""

    def __init__(self):
        self.players = {}  # player_name -> PlayerStats

    def get_or_create(self, player):
        if player not in self.players:
            self.players[player] = PlayerStats()
        return self.players[player]

    def get_match_features(self, player_a, player_b, surface=None, best_of=5, is_slam=False):
        """
        Get feature vector for a match between player_a and player_b.
        Features are differences (a - b) and averages where appropriate.
        """
        stats_a = self.get_or_create(player_a).get_features(surface)
        stats_b = self.get_or_create(player_b).get_features(surface)

        features = {}

        # Differences (positive = player_a advantage)
        diff_keys = [
            'serve_win_pct', 'first_serve_won_pct', 'second_serve_won_pct',
            'return_win_pct', 'ace_rate', 'bp_save_pct', 'bp_convert_pct',
            'tb_win_pct', 'decider_win_pct', 'comeback_pct',
            'form_5', 'form_10', 'form_20',
            'surface_serve_pct', 'surface_return_pct',
        ]

        for key in diff_keys:
            features[f'd_{key}'] = stats_a[key] - stats_b[key]

        # Raw stats for context
        features['a_serve_win_pct'] = stats_a['serve_win_pct']
        features['b_serve_win_pct'] = stats_b['serve_win_pct']
        features['a_return_win_pct'] = stats_a['return_win_pct']
        features['b_return_win_pct'] = stats_b['return_win_pct']
        features['a_surface_serve'] = stats_a['surface_serve_pct']
        features['b_surface_serve'] = stats_b['surface_serve_pct']

        # Interaction features
        # A's serve dominance vs B's return ability
        features['a_serve_vs_b_return'] = stats_a['serve_win_pct'] - stats_b['return_win_pct']
        features['b_serve_vs_a_return'] = stats_b['serve_win_pct'] - stats_a['return_win_pct']

        # Clutch gap
        features['clutch_gap'] = (stats_a['tb_win_pct'] + stats_a['bp_save_pct']) / 2 - \
                                 (stats_b['tb_win_pct'] + stats_b['bp_save_pct']) / 2

        # Fatigue difference
        features['fatigue_diff'] = stats_a['recent_match_load'] - stats_b['recent_match_load']

        # Surface encoding
        features['is_grass'] = 1 if surface == 'Grass' else 0
        features['is_clay'] = 1 if surface == 'Clay' else 0
        features['is_hard'] = 1 if surface == 'Hard' else 0
        features['is_slam'] = 1 if is_slam else 0
        features['best_of_5'] = 1 if best_of == 5 else 0

        # DF vulnerability (double faults under pressure)
        features['d_df_rate'] = stats_a['df_rate'] - stats_b['df_rate']

        return features

    def update_from_match(self, row):
        """Update both players' stats from a match result."""
        winner = row['winner_name']
        loser = row['loser_name']
        self.get_or_create(winner).update(row, is_winner=True)
        self.get_or_create(loser).update(row, is_winner=False)


def build_training_data(matches_df, start_training_year=2015):
    """
    Build training dataset: for each match, extract features BEFORE the match,
    then record the outcome.
    """
    builder = FeatureBuilder()
    matches_df = matches_df.sort_values('tourney_date').reset_index(drop=True)

    X_rows = []
    y_rows = []

    training_start = pd.Timestamp(f'{start_training_year}-01-01')

    for idx, row in matches_df.iterrows():
        date = row['tourney_date']
        surface = row.get('surface', 'Hard')
        best_of = row.get('best_of', 3)
        is_slam = row.get('tourney_level', '') == 'G'
        winner = row['winner_name']
        loser = row['loser_name']

        # Only collect training data after sufficient history
        if date >= training_start:
            winner_stats = builder.get_or_create(winner)
            loser_stats = builder.get_or_create(loser)

            # Only use matches where both players have enough data
            if len(winner_stats.results) >= 10 and len(loser_stats.results) >= 10:
                features = builder.get_match_features(winner, loser, surface, best_of, is_slam)
                X_rows.append(features)
                y_rows.append(1)  # winner is always player_a in this setup

                # Also add the reverse (loser as player_a) for balanced training
                features_rev = builder.get_match_features(loser, winner, surface, best_of, is_slam)
                X_rows.append(features_rev)
                y_rows.append(0)

        # Update stats AFTER extracting features
        builder.update_from_match(row)

    X = pd.DataFrame(X_rows)
    y = np.array(y_rows)

    return X, y, builder


if __name__ == '__main__':
    from src.data_loader import load_matches

    print('Loading data...')
    matches = load_matches(start_year=2005)

    print('Building features...')
    X, y, builder = build_training_data(matches, start_training_year=2015)

    print(f'\nTraining samples: {len(X):,}')
    print(f'Features: {X.shape[1]}')
    print(f'Win rate in target: {y.mean():.3f} (should be ~0.5)')
    print(f'\nFeature columns:\n{list(X.columns)}')

    print(f'\nSample features for Sinner:')
    stats = builder.get_or_create('Jannik Sinner').get_features('Grass')
    for k, v in sorted(stats.items()):
        print(f'  {k}: {v:.3f}')
