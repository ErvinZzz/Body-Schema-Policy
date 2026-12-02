"""Summarize episode success rates across training seeds."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed_dirs', nargs='+', type=Path, help='directories containing train.json and val.json')
    parser.add_argument('--episodes-per-split', type=int, default=504)
    args = parser.parse_args()
    if args.episodes_per_split < 1:
        parser.error('--episodes-per-split must be positive')

    rates = []
    reference_protocol = None
    reference_episodes = {}
    for directory in args.seed_dirs:
        counts = {}
        for split in ('train', 'val'):
            path = directory / f'{split}.json'
            result = json.loads(path.read_text())
            settings = result['args']
            protocol = tuple(settings[key] for key in ('task', 'target', 'show_goal', 'exec', 'steps', 'lang_key'))
            if reference_protocol is None:
                reference_protocol = protocol
            if settings['split'] != split or protocol != reference_protocol:
                parser.error(f'{path} uses a different evaluation protocol')
            episodes = result['episodes']
            if len(episodes) != args.episodes_per_split:
                parser.error(f'{path} has {len(episodes)} episodes, expected {args.episodes_per_split}')
            episode_ids = [(r['episode'], r['subtask_uid'], r['build_config_idx'],
                            r['init_config_name'], r['task_plan_idx'], r['spawn_selection_idx']) for r in episodes]
            if len({episode[0] for episode in episode_ids}) != len(episode_ids):
                parser.error(f'{path} contains duplicate episode indices')
            if episode_ids != reference_episodes.setdefault(split, episode_ids):
                parser.error(f'{path} uses different evaluation episodes')
            counts[split] = sum(r['success_once'] for r in episodes)
        successes = counts['train'] + counts['val']
        total = 2 * args.episodes_per_split
        rates.append(100 * successes / total)
        print(f"{directory}: {successes}/{total} ({rates[-1]:.1f}%), "
              f"held out {counts['val']}/{args.episodes_per_split}")

    if len(rates) > 1:
        print(f"Success across {len(rates)} seeds: {mean(rates):.1f} ± {stdev(rates):.1f}% (sample SD)")
    else:
        print(f"Success: {rates[0]:.1f}%")


if __name__ == '__main__':
    main()
