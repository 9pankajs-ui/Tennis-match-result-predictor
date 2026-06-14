import random
import numpy as np
from collections import defaultdict
from src.elo import EloRating


ROUNDS = ['R128', 'R64', 'R32', 'R16', 'QF', 'SF', 'F', 'W']


class TournamentSimulator:
    def __init__(self, elo: EloRating, surface='Grass', surface_weight=0.3):
        self.elo = elo
        self.surface = surface
        self.surface_weight = surface_weight

    def simulate_match(self, player_a, player_b):
        prob_a = self.elo.predict(player_a, player_b, self.surface, self.surface_weight)
        if random.random() < prob_a:
            return player_a
        return player_b

    def simulate_tournament(self, draw):
        current_round = list(draw)
        results = {}

        round_idx = 0
        while len(current_round) > 1:
            next_round = []
            for i in range(0, len(current_round), 2):
                winner = self.simulate_match(current_round[i], current_round[i+1])
                next_round.append(winner)
            round_idx += 1
            current_round = next_round

        return current_round[0]

    def simulate_tournament_detailed(self, draw):
        current_round = list(draw)
        player_rounds = defaultdict(int)

        for player in draw:
            player_rounds[player] = 0

        round_idx = 0
        while len(current_round) > 1:
            next_round = []
            for i in range(0, len(current_round), 2):
                winner = self.simulate_match(current_round[i], current_round[i+1])
                next_round.append(winner)
                player_rounds[winner] = round_idx + 1
            round_idx += 1
            current_round = next_round

        return player_rounds, current_round[0]

    def run_simulations(self, draw, n_sims=10000):
        title_counts = defaultdict(int)
        round_counts = defaultdict(lambda: defaultdict(int))

        for _ in range(n_sims):
            player_rounds, champion = self.simulate_tournament_detailed(draw)
            title_counts[champion] += 1
            for player, max_round in player_rounds.items():
                for r in range(max_round + 1):
                    round_counts[player][r] += 1

        results = {}
        for player in draw:
            results[player] = {
                'title': title_counts[player] / n_sims * 100,
                'final': round_counts[player].get(6, 0) / n_sims * 100,
                'sf': round_counts[player].get(5, 0) / n_sims * 100,
                'qf': round_counts[player].get(4, 0) / n_sims * 100,
                'r16': round_counts[player].get(3, 0) / n_sims * 100,
            }

        return results


def generate_wimbledon_draw(elo: EloRating, num_seeds=32, draw_size=128):
    all_players = sorted(elo.ratings.items(), key=lambda x: x[1], reverse=True)

    grass_ratings = {}
    for player, overall in all_players[:300]:
        grass = elo.get_rating(player, 'Grass')
        blended = 0.7 * overall + 0.3 * grass
        grass_ratings[player] = blended

    sorted_players = sorted(grass_ratings.items(), key=lambda x: x[1], reverse=True)
    top_players = [p for p, _ in sorted_players[:draw_size]]

    seeds = top_players[:num_seeds]
    unseeded = top_players[num_seeds:]

    # Standard Grand Slam seeding positions for 128 draw
    # Seeds 1&2 at opposite ends, 3&4 in separate quarters, etc.
    seed_positions = {
        1: 0, 2: 127,
        3: 64, 4: 63,
        5: 32, 6: 95, 7: 96, 8: 31,
        9: 16, 10: 111, 11: 48, 12: 79,
        13: 80, 14: 47, 15: 112, 16: 15,
        17: 8, 18: 119, 19: 56, 20: 71,
        21: 40, 22: 87, 23: 104, 24: 23,
        25: 24, 26: 103, 27: 88, 28: 39,
        29: 72, 30: 55, 31: 120, 32: 7,
    }

    draw = [None] * draw_size

    for seed_num, pos in seed_positions.items():
        if seed_num <= len(seeds):
            draw[pos] = seeds[seed_num - 1]

    random.shuffle(unseeded)
    unseeded_idx = 0
    for i in range(draw_size):
        if draw[i] is None:
            draw[i] = unseeded[unseeded_idx]
            unseeded_idx += 1

    return draw, seeds


if __name__ == '__main__':
    from src.data_loader import load_matches
    from src.elo import build_elo_from_matches

    print('Loading data and building Elo ratings...')
    matches = load_matches(start_year=2000)
    elo = build_elo_from_matches(matches)

    print('Generating Wimbledon draw...')
    draw, seeds = generate_wimbledon_draw(elo)

    print('\n=== Wimbledon 2025 Seeds ===')
    for i, player in enumerate(seeds[:32], 1):
        grass_elo = elo.get_rating(player, 'Grass')
        overall_elo = elo.get_rating(player)
        print(f'  [{i:2}] {player:25s}  Overall: {overall_elo:.0f}  Grass: {grass_elo:.0f}')

    print(f'\nRunning 10,000 simulations...')
    sim = TournamentSimulator(elo, surface='Grass')
    results = sim.run_simulations(draw, n_sims=10000)

    sorted_results = sorted(results.items(), key=lambda x: x[1]['title'], reverse=True)

    print(f'\n{"Player":<25} {"Title%":>7} {"Final%":>7} {"SF%":>7} {"QF%":>7} {"R16%":>7}')
    print('-' * 70)
    for player, probs in sorted_results[:20]:
        print(f'{player:<25} {probs["title"]:>6.1f}% {probs["final"]:>6.1f}% {probs["sf"]:>6.1f}% {probs["qf"]:>6.1f}% {probs["r16"]:>6.1f}%')
