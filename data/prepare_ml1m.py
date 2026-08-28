"""Convert the raw MovieLens-1M release into the data layout DEALRec expects.

The pruning stage (`code/prune/`) and the few-shot fine-tuning stage
(`code/finetune/`) both read a fixed set of files per dataset. This script
produces every one of them for MovieLens-1M so that `ml-1m` can be used
anywhere `games`, `book` or `microlens-50k` is used:

    data/ml-1m/user_map.npy            {raw user id (str): user index (int)}
    data/ml-1m/user_map_reverse.npy    {user index (int): raw user id (str)}
    data/ml-1m/item_map.npy            {raw item id (str): item index (int)}
    data/ml-1m/item_map_reverse.npy    {item index (int): raw item id (str)}
    data/ml-1m/title_maps.npy          {'recid2title', 'seqid2title', 'item2title'}
    data/ml-1m/category_map.npy        {'recid2category', 'seqid2category', 'item2category'}
    data/ml-1m/training_dict.npy       {user index: [item indices]}
    data/ml-1m/validation_dict.npy     {user index: [item indices]}
    data/ml-1m/testing_dict.npy        {user index: [item indices]}
    data/ml-1m/training_list.npy       [[user index, item index], ...]
    data/ml-1m/sequential_train.txt    "<user index + 1> <item index + 1> ..."
    data/ml-1m/sequential_valid.txt
    data/ml-1m/sequential_test.txt

Item/user indices are 0-based in the `.npy` dictionaries and 1-based in the
`sequential_*.txt` files, matching the shipped Games/Book/MicroLens data
(`utils.get_user_seqs_npy` adds 1 to the dictionary ids, and
`title_maps['seqid2title']` is keyed by the *string* of the 1-based id).

Get the raw data first:

    wget https://files.grouplens.org/datasets/movielens/ml-1m.zip
    unzip ml-1m.zip -d data/

then run:

    python -u prepare_ml1m.py --raw_dir=./ml-1m --output_dir=./ml-1m
"""

import argparse
import os
import re
from collections import defaultdict

import numpy as np


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw_dir', type=str, default='./ml-1m',
                        help='folder holding the raw ratings.dat and movies.dat')
    parser.add_argument('--output_dir', type=str, default='./ml-1m',
                        help='folder to write the DEALRec-formatted files into')
    parser.add_argument('--min_rating', type=float, default=4.0,
                        help='keep a rating as a positive interaction when it is >= this value '
                             '(set to 0 to keep every rating)')
    parser.add_argument('--k_core', type=int, default=5,
                        help='iteratively drop users/items with fewer than this many interactions')
    parser.add_argument('--max_seq_len', type=int, default=50,
                        help='cap the training history at the most recent N interactions. Keep this '
                             'aligned with --max_seq_length of the surrogate model, and note that '
                             'longer histories make the LLM prompts (and their truncation) slower')
    parser.add_argument('--min_seq_len', type=int, default=5,
                        help='drop users with fewer than this many interactions after filtering')
    parser.add_argument('--normalize_titles', action='store_true', default=True,
                        help='rewrite the MovieLens "Matrix, The (1999)" convention as '
                             '"The Matrix (1999)", which reads more naturally in an LLM prompt')
    parser.add_argument('--no_normalize_titles', dest='normalize_titles', action='store_false')
    parser.add_argument('--seed', type=int, default=2023)
    return parser.parse_args()


# MovieLens moves a leading article to the end of the title, e.g.
# "Silence of the Lambs, The (1991)". Undo that so prompts read naturally.
ARTICLE_RE = re.compile(r'^(?P<body>.+), (?P<article>The|A|An|Le|La|Les|Il|El|Das|Der|Die)'
                        r'(?P<tail> \(.*\))?$')


def normalize_title(title):
    title = ' '.join(title.split())  # collapse newlines/tabs; the prompt builders assume one line
    match = ARTICLE_RE.match(title)
    if match is None:
        return title
    return f"{match.group('article')} {match.group('body')}{match.group('tail') or ''}"


def read_dat(path):
    """MovieLens-1M ships '::'-separated files in latin-1."""
    with open(path, 'r', encoding='latin-1') as f:
        for line in f:
            line = line.strip()
            if line:
                yield line.split('::')


def load_interactions(raw_dir, min_rating):
    ratings_path = os.path.join(raw_dir, 'ratings.dat')
    if not os.path.exists(ratings_path):
        raise FileNotFoundError(
            f'{ratings_path} not found. Download MovieLens-1M first:\n'
            '  wget https://files.grouplens.org/datasets/movielens/ml-1m.zip\n'
            '  unzip ml-1m.zip -d data/')

    interactions = defaultdict(list)  # raw user id -> [(timestamp, raw item id)]
    n_total = 0
    for user, item, rating, timestamp in read_dat(ratings_path):
        n_total += 1
        if float(rating) < min_rating:
            continue
        interactions[user].append((int(timestamp), item))
    print(f'** read {n_total} ratings, kept {sum(len(v) for v in interactions.values())} '
          f'with rating >= {min_rating}')
    return interactions


def load_titles(raw_dir, normalize):
    movies_path = os.path.join(raw_dir, 'movies.dat')
    if not os.path.exists(movies_path):
        raise FileNotFoundError(f'{movies_path} not found (expected in the ml-1m release)')

    titles, genres = {}, {}
    for item, title, genre in read_dat(movies_path):
        titles[item] = normalize_title(title) if normalize else ' '.join(title.split())
        genres[item] = genre.split('|')
    return titles, genres


def apply_k_core(interactions, k_core, min_seq_len):
    """Iteratively drop users and items below the interaction threshold."""
    threshold = max(k_core, 1)
    while True:
        item_counts = defaultdict(int)
        for events in interactions.values():
            for _, item in events:
                item_counts[item] += 1

        changed = False
        for user in list(interactions):
            kept = [e for e in interactions[user] if item_counts[e[1]] >= threshold]
            if len(kept) != len(interactions[user]):
                changed = True
            if len(kept) < max(threshold, min_seq_len):
                del interactions[user]
                changed = True
            else:
                interactions[user] = kept

        if not changed:
            break
    return interactions


def build_sequences(interactions, titles, max_seq_len, min_seq_len):
    """Order each user's history by time and split it leave-one-out.

    The last interaction becomes the test target, the second-to-last the
    validation target, and the remaining (most recent `max_seq_len`)
    interactions form the training history.
    """
    sequences = {}
    for user, events in interactions.items():
        # stable sort keeps the file order for identical timestamps, which is
        # the closest thing MovieLens gives us to a within-second ordering
        ordered = [item for _, item in sorted(events, key=lambda e: e[0])]

        # drop consecutive repeats and keep the first occurrence of each item
        deduped, seen = [], set()
        for item in ordered:
            if item in seen or item not in titles:
                continue
            seen.add(item)
            deduped.append(item)

        if len(deduped) < max(min_seq_len, 3):
            continue
        # keep the most recent history plus the validation and test targets
        sequences[user] = deduped[-(max_seq_len + 2):]
    return sequences


def main():
    args = get_args()
    np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    titles, genres = load_titles(args.raw_dir, args.normalize_titles)
    interactions = load_interactions(args.raw_dir, args.min_rating)
    interactions = apply_k_core(interactions, args.k_core, args.min_seq_len)
    sequences = build_sequences(interactions, titles, args.max_seq_len, args.min_seq_len)

    # ---- id maps -------------------------------------------------------
    # Only items that survive the filtering get an index: `evaluate.py` ranks
    # every entry of title_maps['seqid2title'], so unreachable items would
    # only ever add noise to the candidate set.
    user_map, item_map = {}, {}
    for user in sorted(sequences, key=int):
        user_map[user] = len(user_map)
    for user in sorted(sequences, key=int):
        for item in sequences[user]:
            if item not in item_map:
                item_map[item] = len(item_map)

    user_map_reverse = {v: k for k, v in user_map.items()}
    item_map_reverse = {v: k for k, v in item_map.items()}

    # ---- titles must stay unique ---------------------------------------
    # evaluate.py builds {title: item id}, so two items sharing a title would
    # silently collapse into one candidate and corrupt the ranking metrics.
    seen_titles = {}
    resolved_titles = {}
    n_disambiguated = 0
    for item, idx in item_map.items():
        title = titles[item]
        if title in seen_titles:
            n_disambiguated += 1
            title = f'{title} [{item}]'
        seen_titles[title] = item
        resolved_titles[item] = title
    if n_disambiguated:
        print(f'** disambiguated {n_disambiguated} duplicate titles by appending the movie id')

    title_maps = {
        'recid2title': {idx: resolved_titles[item] for item, idx in item_map.items()},
        'seqid2title': {str(idx + 1): resolved_titles[item] for item, idx in item_map.items()},
        'item2title': {item: resolved_titles[item] for item in item_map},
    }
    category_map = {
        'recid2category': {idx: genres[item] for item, idx in item_map.items()},
        'seqid2category': {str(idx + 1): genres[item] for item, idx in item_map.items()},
        'item2category': {item: genres[item] for item in item_map},
    }

    # ---- leave-one-out split -------------------------------------------
    training_dict, validation_dict, testing_dict = {}, {}, {}
    training_list = []
    for user, seq in sequences.items():
        uid = user_map[user]
        ids = [item_map[item] for item in seq]
        training_dict[uid] = ids[:-2]
        validation_dict[uid] = ids[-2:-1]
        testing_dict[uid] = ids[-1:]
        training_list.extend([[uid, iid] for iid in ids[:-2]])

    n_inter = sum(len(v) for v in training_dict.values()) \
        + sum(len(v) for v in validation_dict.values()) \
        + sum(len(v) for v in testing_dict.values())
    print(f'** users: {len(user_map)}  items: {len(item_map)}  interactions: {n_inter}')
    print(f'** avg. training history: {np.mean([len(v) for v in training_dict.values()]):.2f}')
    print(f'** density: {n_inter / (len(user_map) * len(item_map)) * 100:.4f}%')

    # ---- write ----------------------------------------------------------
    def save(name, obj):
        np.save(os.path.join(args.output_dir, name), obj)

    save('user_map.npy', user_map)
    save('user_map_reverse.npy', user_map_reverse)
    save('item_map.npy', item_map)
    save('item_map_reverse.npy', item_map_reverse)
    save('title_maps.npy', title_maps)
    save('category_map.npy', category_map)
    save('training_dict.npy', training_dict)
    save('validation_dict.npy', validation_dict)
    save('testing_dict.npy', testing_dict)
    np.save(os.path.join(args.output_dir, 'training_list.npy'), np.array(training_list, dtype=np.int64))

    def write_sequential(name, split):
        # one line per user, ids shifted to 1-based, users kept in index order
        with open(os.path.join(args.output_dir, name), 'w') as f:
            for uid in range(len(user_map)):
                ids = ' '.join(str(iid + 1) for iid in split[uid])
                f.write(f'{uid + 1} {ids}\n'.replace(' \n', '\n'))

    write_sequential('sequential_train.txt', training_dict)
    write_sequential('sequential_valid.txt', validation_dict)
    write_sequential('sequential_test.txt', testing_dict)

    print(f'** wrote the DEALRec files for ml-1m into {os.path.abspath(args.output_dir)}')
    print(f'** next: build the full-data prompts used by the effort score with\n'
          f'     cd ../code/finetune/data/ && '
          f'python -u gen_fewshot.py --dataset=ml-1m --n_sample={len(user_map)} '
          f'--base_model=<llama-3.1-8b path>')


if __name__ == '__main__':
    main()
