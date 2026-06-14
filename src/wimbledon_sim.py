"""
Wimbledon 2026 Monte Carlo Simulator
Uses combined model (Elo + Markov serve model + H2H) to simulate the tournament.
Updated with actual 2026 seeds and withdrawals.
"""
import random
from collections import defaultdict
from src.data_loader import load_matches
from src.combined_model import build_combined_model

# Official Wimbledon 2026 seeds (based on 8 June 2026 ATP rankings)
# Carlos Alcaraz WITHDRAWN (wrist injury)
SEEDS_2026 = [
    'Jannik Sinner',              # 1 - defending champion
    'Alexander Zverev',           # 2
    'Felix Auger Aliassime',      # 3
    'Ben Shelton',                # 4
    'Alex De Minaur',             # 5
    'Novak Djokovic',             # 6
    'Daniil Medvedev',            # 7
    'Taylor Fritz',               # 8
    'Flavio Cobolli',             # 9
    'Alexander Bublik',           # 10
    'Jiri Lehecka',               # 11
    'Andrey Rublev',              # 12
    'Casper Ruud',                # 13
    'Karen Khachanov',            # 14
    'Lorenzo Musetti',            # 15
    'Jakub Mensik',               # 16
    'Luciano Darderi',            # 17
    'Learner Tien',               # 18
    'Arthur Fils',                # 19
    'Alejandro Davidovich Fokina',# 20
    'Rafael Jodar',               # 21
    'Arthur Rinderknech',         # 22
    'Joao Fonseca',               # 23
    'Frances Tiafoe',             # 24
    'Francisco Cerundolo',        # 25
    'Tommy Paul',                 # 26
    'Cameron Norrie',             # 27
    'Tomas Martin Etcheverry',    # 28
    'Alejandro Tabilo',           # 29
    'Brandon Nakashima',          # 30
    'Ugo Humbert',                # 31
    'Matteo Arnaldi',             # 32
]

# Other expected participants (unseeded)
UNSEEDED_PLAYERS = [
    'Holger Rune', 'Matteo Berrettini', 'Grigor Dimitrov', 'Denis Shapovalov',
    'Sebastian Korda', 'Tallon Griekspoor', 'Jack Draper', 'Hubert Hurkacz',
    'Jan Lennard Struff', 'Jordan Thompson', 'Nicolas Jarry', 'Adrian Mannarino',
    'Daniel Evans', 'Gael Monfils', 'Marcos Giron', 'Nuno Borges',
    'Thanasi Kokkinakis', 'Giovanni Mpetshi Perricard', 'Christopher Eubanks',
    'Botic Van De Zandschulp', 'Mackenzie McDonald', 'Alex Michelsen',
    'Dominik Koepfer', 'Pedro Martinez', 'Miomir Kecmanovic', 'Stan Wawrinka',
    'Tomas Machac', 'Mariano Navone', 'Alexei Popyrin', 'Andy Murray',
    'Nick Kyrgios', 'Jan Choinski', 'Sho Shimabukuro', 'Roberto Bautista Agut',
    'Stefanos Tsitsipas', 'Emil Ruusuvuori', 'Luca Nardi', 'Fabian Marozsan',
    'Yoshihito Nishioka', 'Roman Safiullin', 'Zhizhen Zhang',
    'Sumit Nagal', 'Rinky Hijikata', 'James Duckworth', 'Liam Broady',
    'Constant Lestienne', 'Hamad Medjedovic', 'Juncheng Shang',
    'Dominic Stricker', 'Pavel Kotov', 'Marcos Montenegro', 'Francisco Comesana',
    'Thiago Seyboth Wild', 'Hugo Gaston', 'Radu Albot', 'James McCabe',
    'Yannick Hanfmann', 'Quentin Halys', 'Alexandre Muller', 'Maximilian Marterer',
    'Otto Virtanen', 'Luca Van Assche', 'Zizou Bergs', 'Mikhail Kukushkin',
    'Titouan Droguet', 'Pavel Kotov', 'Andrea Vavassori', 'Lorenzo Sonego',
    'Max Purcell', 'Borna Coric', 'Filip Misolic', 'Corentin Moutet',
    'Facundo Diaz Acosta', 'Christopher O Connell', 'Jaume Munar',
    'Hugo Dellien', 'Felipe Meligeni Alves', 'Dusan Lajovic',
    'Elias Ymer', 'Luca Nardi', 'Aslan Karatsev', 'Roberto Carballes Baena',
    'Albert Ramos-Vinolas', 'Federico Coria', 'Daniel Altmaier',
    'Juan Pablo Varillas', 'Bernabe Zapata Miralles', 'Thiago Monteiro',
    'Laslo Djere', 'Marc-Andrea Huesler', 'Taro Daniel', 'Oscar Otte',
    'Benjamin Bonzi', 'Gregoire Barrere',
]

SEED_POSITIONS_128 = {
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


def get_wimbledon_2026_draw(predictor, draw_size=128):
    """Generate the Wimbledon 2026 draw using actual seeds."""
    draw = [None] * draw_size

    # Place seeds
    for seed_num, pos in SEED_POSITIONS_128.items():
        if seed_num <= len(SEEDS_2026):
            draw[pos] = SEEDS_2026[seed_num - 1]

    # Fill remaining spots with unseeded players
    # Filter to players with data in our model
    available_unseeded = []
    for player in UNSEEDED_PLAYERS:
        rating = predictor.elo.get_rating(player)
        if rating != 1500:
            available_unseeded.append(player)

    # Pad with qualifiers if needed
    while len(available_unseeded) < draw_size - 32:
        available_unseeded.append(f'Qualifier {len(available_unseeded) - len(UNSEEDED_PLAYERS) + 1}')

    random.shuffle(available_unseeded)
    idx = 0
    for i in range(draw_size):
        if draw[i] is None:
            draw[i] = available_unseeded[idx]
            idx += 1

    return draw


def simulate_match(predictor, player_a, player_b):
    """Simulate a single match using the combined predictor."""
    if player_a.startswith('Qualifier'):
        return player_b
    if player_b.startswith('Qualifier'):
        return player_a

    prob_a = predictor.predict(player_a, player_b, surface='Grass', best_of=5)
    if random.random() < prob_a:
        return player_a
    return player_b


def run_wimbledon_simulation(n_sims=10000):
    """Full Wimbledon 2026 simulation."""
    print('=' * 70)
    print('         WIMBLEDON 2026 MONTE CARLO SIMULATION')
    print('=' * 70)
    print('  Carlos Alcaraz: WITHDRAWN (wrist injury)')
    print('  Defending champion: Jannik Sinner')
    print('=' * 70)

    print('\nLoading ATP match data (2000-2025)...')
    matches = load_matches(start_year=2000)

    print('Building combined prediction model...')
    predictor = build_combined_model(matches)

    # Show seeds with their stats
    print(f'\n{"Seed":<6} {"Player":<30} {"Overall Elo":<13} {"Grass Elo":<11} {"Serve%":<8} {"Return%":<9}')
    print('-' * 80)
    for i, player in enumerate(SEEDS_2026, 1):
        overall = predictor.elo.get_rating(player)
        grass = predictor.elo.get_rating(player, 'Grass')
        serve = predictor.serve_model.get_serve_pct(player, 'Grass')
        ret = predictor.serve_model.get_return_pct(player, 'Grass')
        marker = '  *' if overall == 1500 else ''
        print(f'[{i:>2}]   {player:<30} {overall:<13.0f} {grass:<11.0f} {serve:<8.1%} {ret:<9.1%}{marker}')

    print(f'\n  * = limited historical data in model')

    print(f'\nGenerating draw and running {n_sims:,} simulations...')

    title_counts = defaultdict(int)
    final_counts = defaultdict(int)
    sf_counts = defaultdict(int)
    qf_counts = defaultdict(int)

    for sim in range(n_sims):
        draw = get_wimbledon_2026_draw(predictor)
        current_round = list(draw)

        while len(current_round) > 1:
            next_round = []
            for i in range(0, len(current_round), 2):
                winner = simulate_match(predictor, current_round[i], current_round[i+1])
                next_round.append(winner)

            if len(next_round) == 8:
                for p in next_round:
                    qf_counts[p] += 1
            elif len(next_round) == 4:
                for p in next_round:
                    sf_counts[p] += 1
            elif len(next_round) == 2:
                for p in next_round:
                    final_counts[p] += 1
            elif len(next_round) == 1:
                title_counts[next_round[0]] += 1

            current_round = next_round

    # Results
    all_players = set(list(title_counts.keys()) + list(final_counts.keys()) +
                      list(sf_counts.keys()) + list(qf_counts.keys()))

    results = []
    for player in all_players:
        if player.startswith('Qualifier'):
            continue
        results.append({
            'player': player,
            'title': title_counts[player] / n_sims * 100,
            'final': final_counts[player] / n_sims * 100,
            'sf': sf_counts[player] / n_sims * 100,
            'qf': qf_counts[player] / n_sims * 100,
        })

    results.sort(key=lambda x: x['title'], reverse=True)

    print(f'\n{"="*70}')
    print(f'{"WIMBLEDON 2026 PREDICTIONS":^70}')
    print(f'{"(10,000 Monte Carlo simulations | Alcaraz OUT)":^70}')
    print(f'{"="*70}')
    print(f'\n{"#":<4} {"Player":<28} {"Win Title":>10} {"Final":>8} {"Semi":>8} {"Quarter":>9}')
    print('-' * 70)
    for i, r in enumerate(results[:25], 1):
        seed_num = None
        if r['player'] in SEEDS_2026:
            seed_num = SEEDS_2026.index(r['player']) + 1
        seed_str = f'[{seed_num}]' if seed_num else '   '
        print(f'{i:<4} {seed_str} {r["player"]:<24} {r["title"]:>9.1f}% {r["final"]:>7.1f}% '
              f'{r["sf"]:>7.1f}% {r["qf"]:>8.1f}%')

    # Key matchup probabilities among top seeds
    print(f'\n{"="*70}')
    print(f'{"KEY MATCHUP PROBABILITIES (on Grass, Best of 5)":^70}')
    print(f'{"="*70}')

    key_players = SEEDS_2026[:8]
    print(f'\n{"Matchup":<50} {"Prob":>8}')
    print('-' * 60)
    for i, p1 in enumerate(key_players):
        for p2 in key_players[i+1:]:
            prob = predictor.predict(p1, p2, surface='Grass', best_of=5)
            if prob >= 0.5:
                print(f'  {p1} beats {p2:<25} {prob:>7.1%}')
            else:
                print(f'  {p2} beats {p1:<25} {1-prob:>7.1%}')

    # Draw section analysis
    print(f'\n{"="*70}')
    print(f'{"DRAW SECTION ANALYSIS":^70}')
    print(f'{"="*70}')
    print(f'\n  Top Half:   [1] Sinner, [3] Auger-Aliassime, [5] De Minaur, [7] Medvedev')
    print(f'  Bottom Half: [2] Zverev, [4] Shelton, [6] Djokovic, [8] Fritz')
    print(f'\n  Projected SF: Sinner vs Auger-Aliassime | Zverev vs Shelton/Djokovic')
    print(f'  Projected Final: Sinner vs Zverev')

    return results, predictor


if __name__ == '__main__':
    run_wimbledon_simulation(n_sims=10000)
