#!/usr/bin/env python3
"""
Wimbledon 2026 Match Predictor
Usage: python3 predict_match.py "Player A" "Player B"
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_matches
from src.ml_model import MLPredictor

# Cache model in memory if running interactively
_predictor = None

def get_predictor():
    global _predictor
    if _predictor is None:
        print('Loading model (first run takes ~30s)...\n')
        matches = load_matches(start_year=2005)
        _predictor = MLPredictor()
        _predictor.train(matches, start_training=2015)
    return _predictor


def predict_match(player_a, player_b, surface='Grass', best_of=5, is_slam=True, round_name=None):
    predictor = get_predictor()

    detail = predictor.predict_detailed(player_a, player_b, surface, best_of, is_slam)
    prob_a = detail['final']
    prob_b = 1 - prob_a

    stats_a = predictor.feature_builder.get_or_create(player_a).get_features(surface)
    stats_b = predictor.feature_builder.get_or_create(player_b).get_features(surface)

    # Determine favourite
    if prob_a >= prob_b:
        fav, und = player_a, player_b
        fav_prob, und_prob = prob_a, prob_b
        fav_stats, und_stats = stats_a, stats_b
    else:
        fav, und = player_b, player_a
        fav_prob, und_prob = prob_b, prob_a
        fav_stats, und_stats = stats_b, stats_a

    # Print match card
    width = 72
    print('┌' + '─' * width + '┐')
    title = f'WIMBLEDON 2026 — {surface.upper()} — Best of {best_of}'
    if round_name:
        title = f'{round_name} | {title}'
    print(f'│{title:^{width}}│')
    print('├' + '─' * width + '┤')

    # Players and prediction
    vs_line = f'{player_a}  vs  {player_b}'
    print(f'│{vs_line:^{width}}│')
    print(f'│{"":^{width}}│')

    pred_line = f'>>> {fav} ({fav_prob:.0%}) is favoured <<<'
    print(f'│{pred_line:^{width}}│')
    print('├' + '─' * width + '┤')

    # Model components
    print(f'│{"MODEL BREAKDOWN":^{width}}│')
    print(f'│{"":^{width}}│')
    comp_lines = [
        f'Gradient Boosting:  {player_a} {detail["gb_model"]:.0%}  |  {player_b} {1-detail["gb_model"]:.0%}',
        f'Logistic Reg:       {player_a} {detail["lr_model"]:.0%}  |  {player_b} {1-detail["lr_model"]:.0%}',
        f'Elo Rating:         {player_a} {detail["elo"]:.0%}  |  {player_b} {1-detail["elo"]:.0%}',
        f'Final (blended):    {player_a} {prob_a:.0%}  |  {player_b} {prob_b:.0%}',
    ]
    for line in comp_lines:
        print(f'│  {line:<{width-2}}│')

    print('├' + '─' * width + '┤')

    # Head-to-head stats comparison
    print(f'│{"PLAYER COMPARISON (on " + surface + ")":^{width}}│')
    print(f'│{"":^{width}}│')

    header = f'{"Stat":<24} {player_a:>20} {player_b:>20}'
    print(f'│  {header:<{width-2}}│')
    sep = f'{"─"*24} {"─"*20} {"─"*20}'
    print(f'│  {sep:<{width-2}}│')

    stat_rows = [
        ('Serve Win %', stats_a['serve_win_pct'], stats_b['serve_win_pct']),
        ('1st Serve Won %', stats_a['first_serve_won_pct'], stats_b['first_serve_won_pct']),
        ('2nd Serve Won %', stats_a['second_serve_won_pct'], stats_b['second_serve_won_pct']),
        ('Return Win %', stats_a['return_win_pct'], stats_b['return_win_pct']),
        ('Ace Rate', stats_a['ace_rate'], stats_b['ace_rate']),
        ('Double Fault Rate', stats_a['df_rate'], stats_b['df_rate']),
        ('Break Pt Save %', stats_a['bp_save_pct'], stats_b['bp_save_pct']),
        ('Break Pt Convert %', stats_a['bp_convert_pct'], stats_b['bp_convert_pct']),
        ('Tiebreak Win %', stats_a['tb_win_pct'], stats_b['tb_win_pct']),
        ('Deciding Set Win %', stats_a['decider_win_pct'], stats_b['decider_win_pct']),
        ('Comeback %', stats_a['comeback_pct'], stats_b['comeback_pct']),
        ('Form (last 10)', stats_a['form_10'], stats_b['form_10']),
        ('Form (last 20)', stats_a['form_20'], stats_b['form_20']),
        ('Surface Serve %', stats_a['surface_serve_pct'], stats_b['surface_serve_pct']),
        ('Surface Return %', stats_a['surface_return_pct'], stats_b['surface_return_pct']),
    ]

    for name, val_a, val_b in stat_rows:
        # Highlight who's better
        if name == 'Double Fault Rate':
            better = '◄' if val_a < val_b else ('►' if val_b < val_a else ' ')
        else:
            better = '◄' if val_a > val_b else ('►' if val_b > val_a else ' ')

        a_str = f'{val_a:.1%}'
        b_str = f'{val_b:.1%}'
        if better == '◄':
            a_str = f'{a_str} ◄'
            b_str = f'  {b_str}'
        elif better == '►':
            a_str = f'  {a_str}'
            b_str = f'{b_str} ◄'
        else:
            a_str = f'  {a_str}'
            b_str = f'  {b_str}'

        row = f'{name:<24} {a_str:>20} {b_str:>20}'
        print(f'│  {row:<{width-2}}│')

    print('├' + '─' * width + '┤')

    # Key factors
    print(f'│{"KEY FACTORS":^{width}}│')
    print(f'│{"":^{width}}│')

    factors = []
    # Serve dominance
    serve_gap = stats_a['serve_win_pct'] - stats_b['serve_win_pct']
    if abs(serve_gap) > 0.03:
        better_server = player_a if serve_gap > 0 else player_b
        factors.append(f'• {better_server} has a significant serve advantage ({abs(serve_gap):.1%} gap)')

    # Return dominance
    ret_gap = stats_a['return_win_pct'] - stats_b['return_win_pct']
    if abs(ret_gap) > 0.03:
        better_returner = player_a if ret_gap > 0 else player_b
        factors.append(f'• {better_returner} is the superior returner ({abs(ret_gap):.1%} gap)')

    # Clutch
    clutch_a = (stats_a['tb_win_pct'] + stats_a['bp_save_pct']) / 2
    clutch_b = (stats_b['tb_win_pct'] + stats_b['bp_save_pct']) / 2
    if abs(clutch_a - clutch_b) > 0.04:
        clutch_player = player_a if clutch_a > clutch_b else player_b
        factors.append(f'• {clutch_player} is more clutch in pressure moments')

    # Form
    form_gap = stats_a['form_10'] - stats_b['form_10']
    if abs(form_gap) > 0.15:
        hotter = player_a if form_gap > 0 else player_b
        factors.append(f'• {hotter} is in significantly better recent form')

    # Upset alert
    if fav_prob < 0.60:
        factors.append(f'⚠ CLOSE MATCH — small margins will decide this')
    if und_prob > 0.40:
        factors.append(f'⚠ UPSET ALERT — {und} has a real chance here')

    for f in factors:
        print(f'│  {f:<{width-2}}│')

    if not factors:
        print(f'│  {"• Evenly matched across key metrics":<{width-2}}│')

    print(f'│{"":^{width}}│')
    print('├' + '─' * width + '┤')

    # Verdict
    confidence = 'HIGH' if fav_prob > 0.70 else ('MEDIUM' if fav_prob > 0.60 else 'LOW')
    verdict = f'PREDICTION: {fav} wins | Confidence: {confidence} ({fav_prob:.0%})'
    print(f'│{verdict:^{width}}│')
    print('└' + '─' * width + '┘')

    return {
        'favourite': fav,
        'probability': fav_prob,
        'confidence': confidence,
        'player_a_prob': prob_a,
    }


def predict_round(matches, surface='Grass', best_of=5, round_name=''):
    """Predict a full round of matches."""
    predictor = get_predictor()
    results = []

    print(f'\n{"="*72}')
    print(f'{f"WIMBLEDON 2026 — {round_name}":^72}')
    print(f'{"="*72}\n')

    print(f'{"#":<4} {"Match":<45} {"Favourite":<18} {"Prob":>6}')
    print('-' * 75)

    for i, (p1, p2) in enumerate(matches, 1):
        prob = predictor.predict(p1, p2, surface, best_of, is_slam=True)
        if prob >= 0.5:
            fav, prob_fav = p1, prob
        else:
            fav, prob_fav = p2, 1 - prob

        conf = '●●●' if prob_fav > 0.70 else ('●●○' if prob_fav > 0.60 else '●○○')
        match_str = f'{p1} vs {p2}'
        print(f'{i:<4} {match_str:<45} {fav:<18} {prob_fav:>5.0%} {conf}')
        results.append({'p1': p1, 'p2': p2, 'favourite': fav, 'prob': prob_fav})

    print(f'\n  ●●● = High confidence (>70%)  ●●○ = Medium (60-70%)  ●○○ = Toss-up (<60%)')
    return results


if __name__ == '__main__':
    if len(sys.argv) >= 3:
        player_a = sys.argv[1]
        player_b = sys.argv[2]
        surface = sys.argv[3] if len(sys.argv) > 3 else 'Grass'
        round_name = sys.argv[4] if len(sys.argv) > 4 else None
        predict_match(player_a, player_b, surface=surface, round_name=round_name)
    else:
        print('Usage: python3 predict_match.py "Player A" "Player B" [surface] [round]')
        print('\nExample:')
        print('  python3 predict_match.py "Jannik Sinner" "Novak Djokovic" Grass "Quarter-Final"')
        print('\nRunning demo...\n')
        predict_match('Jannik Sinner', 'Novak Djokovic', surface='Grass', round_name='Quarter-Final')
