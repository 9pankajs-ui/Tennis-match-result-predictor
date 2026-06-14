import os
import requests
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
BASE_URL = 'https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master'


def download_atp_matches(start_year=2000, end_year=2025):
    os.makedirs(DATA_DIR, exist_ok=True)
    all_matches = []

    for year in range(start_year, end_year + 1):
        filename = f'atp_matches_{year}.csv'
        filepath = os.path.join(DATA_DIR, filename)

        if not os.path.exists(filepath):
            url = f'{BASE_URL}/{filename}'
            print(f'Downloading {filename}...')
            response = requests.get(url)
            if response.status_code == 200:
                with open(filepath, 'w') as f:
                    f.write(response.text)
            else:
                print(f'  Skipped {filename} (not found)')
                continue

        df = pd.read_csv(filepath)
        all_matches.append(df)

    combined = pd.concat(all_matches, ignore_index=True)
    print(f'\nLoaded {len(combined)} matches from {start_year}-{end_year}')
    return combined


def load_matches(start_year=2000, end_year=2025):
    combined = download_atp_matches(start_year, end_year)

    combined['tourney_date'] = pd.to_datetime(combined['tourney_date'], format='%Y%m%d')

    combined['surface'] = combined['surface'].fillna('Hard')

    return combined


def get_grass_matches(df):
    return df[df['surface'] == 'Grass'].copy()


def get_recent_matches(df, years=3):
    cutoff = df['tourney_date'].max() - pd.DateOffset(years=years)
    return df[df['tourney_date'] >= cutoff].copy()


if __name__ == '__main__':
    matches = load_matches(start_year=2020)
    print(f"\nTotal matches: {len(matches)}")
    print(f"Surface breakdown:\n{matches['surface'].value_counts()}")
    print(f"\nGrass court matches: {len(get_grass_matches(matches))}")
