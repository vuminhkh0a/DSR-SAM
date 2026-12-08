#!/usr/bin/env python3
r"""Per-combo best SAM-novel2 config vs baseline (hyper study).

READ-ONLY on results:
    logs_results/results_sam_novel2_hyper_seed{42,0,100}.json

WRITES (fully regenerated, never hand-edited):
    tex/sam_novel2_n24_k3_vs_baseline.tex

Six tables, one per source domain. For each combo (breast / ovarian) the best
(N, k) is selected independently, so there can be two different winners. Each
table shows the in-domain result and the two out-of-domain results, stacked
vertically (one block per target domain), with two rows per block:
    Baseline (SAM+LoRA)              <- hyper_sam_lora
    Ours (N=<n>, k=<k>)              <- hyper_n<n>_k<k>   (combo winner)
All five metrics (Dice, IoU, Precision, Recall, HD95) are reported.

Selection: the combo winner maximises the mean out-of-domain Dice over the
combo's six source->target pairs, using the same seeds as the table
(``--seed 100`` by default). ``--select-by all`` chooses the winner from the
3-seed mean instead while still printing the reported seed(s).

Strictness: exact anchored name match, no substring lookup. Aborts on
duplicate rows, unknown tags/domains, cross-combo pairs, unparsable
``sam_novel2_*`` rows, or missing seeds.

Usage
-----
    python3 tools/make_sam_novel2_best_vs_baseline.py
    python3 tools/make_sam_novel2_best_vs_baseline.py --seed all
    python3 tools/make_sam_novel2_best_vs_baseline.py --select-by all
    python3 tools/make_sam_novel2_best_vs_baseline.py --check
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / 'logs_results'
DEFAULT_OUT = ROOT / 'tex/sam_novel2_n24_k3_vs_baseline.tex'

ALL_SEEDS = (42, 0, 100)
DEFAULT_SEED = 100
COMBOS = {
    'breast': ('BUS_UC', 'BUSBRA', 'BUSI_WHU'),
    'ovarian': ('OTU', 'OVATUS', 'USOVA'),
}
DOMAIN_TO_COMBO = {d: c for c, ds in COMBOS.items() for d in ds}

BASELINE = 'sam_lora'
EXPERTS = (8, 16, 24, 32, 40)
TOP_KS = (1, 2, 3, 4, 5)
GRID_TAGS = [f'n{n}_k{k}' for n in EXPERTS for k in TOP_KS]
ALL_TAGS = [BASELINE] + GRID_TAGS

METRICS = ('dice', 'iou', 'precision', 'recall', 'hd95')
PRETTY = {
    'dice': 'Dice', 'iou': 'IoU', 'precision': 'Prec.',
    'recall': 'Rec.', 'hd95': r'HD95$\downarrow$',
}
HIGHER_IS_BETTER = {
    'dice': True, 'iou': True, 'precision': True, 'recall': True, 'hd95': False,
}

NAME_RE = re.compile(
    r'^sam_novel2_seed(?P<seed>\d+)'
    r'_s_(?P<src>.+?)'
    r'_t_(?P<tgt>.+?)'
    r'_hyper_(?P<tag>sam_lora|n(?P<n>\d+)_k(?P<k>\d+))$'
)


def load_rows(seeds):
    runs: dict[tuple[str, str, str], dict[int, dict]] = {}
    problems: list[str] = []
    for seed_file in sorted(set(seeds) | set(ALL_SEEDS)):
        path = LOGS / f'results_sam_novel2_hyper_seed{seed_file}.json'
        if not path.exists():
            raise SystemExit(f'Missing results file: {path}')
        for entry in json.loads(path.read_text()):
            name = str(entry.get('name', ''))
            if not name.startswith('sam_novel2_'):
                continue
            m = NAME_RE.match(name)
            if not m:
                problems.append(f'unparsed: {name}')
                continue
            seed = int(m.group('seed'))
            src, tgt, tag = m.group('src'), m.group('tgt'), m.group('tag')
            if seed != seed_file:
                problems.append(f'seed mismatch: {name}')
                continue
            if tag not in ALL_TAGS:
                problems.append(f'unknown tag: {name}')
                continue
            if src not in DOMAIN_TO_COMBO or tgt not in DOMAIN_TO_COMBO:
                problems.append(f'unknown domain: {name}')
                continue
            if DOMAIN_TO_COMBO[src] != DOMAIN_TO_COMBO[tgt]:
                problems.append(f'cross-combo: {name}')
                continue
            res = entry.get('results') or {}
            missing = [x for x in METRICS if x not in res]
            if missing:
                problems.append(f'missing metrics {missing}: {name}')
                continue
            by_seed = runs.setdefault((tag, src, tgt), {})
            if seed in by_seed:
                problems.append(f'duplicate: {name}')
                continue
            by_seed[seed] = {x: float(res[x]) for x in METRICS}
    if problems:
        raise SystemExit('Invalid input rows:\n  ' + '\n  '.join(sorted(problems)))
    return runs


def combo_ood(combo):
    domains = COMBOS[combo]
    return [(s, t) for s in domains for t in domains if s != t]


def combo_score(runs, combo, tag, seeds):
    vals = []
    for src, tgt in combo_ood(combo):
        by_seed = runs.get((tag, src, tgt))
        if not by_seed or any(s not in by_seed for s in seeds):
            return None
        vals.append(statistics.mean(by_seed[s]['dice'] for s in seeds))
    return statistics.mean(vals)


def best_per_combo(runs, select_seeds):
    """Return {combo: (tag, score)}; ties keep the smallest N then k."""
    best = {}
    for combo in COMBOS:
        winner, best_score = None, None
        for tag in GRID_TAGS:  # already ordered by N then k
            score = combo_score(runs, combo, tag, select_seeds)
            if score is None:
                continue
            if best_score is None or score > best_score + 1e-12:
                winner, best_score = tag, score
        if winner is None:
            raise SystemExit(f'No complete config for combo {combo!r}')
        best[combo] = (winner, best_score)
    return best


def stats(runs, tag, src, tgt, metric, seeds):
    by_seed = runs.get((tag, src, tgt))
    if not by_seed or any(s not in by_seed for s in seeds):
        return None
    vals = [by_seed[s][metric] for s in seeds]
    mean = statistics.mean(vals)
    return mean, (statistics.stdev(vals) if len(vals) > 1 else None)


def check_complete(runs, seeds):
    missing = []
    for combo, domains in COMBOS.items():
        for src in domains:
            for tgt in domains:
                for tag in ALL_TAGS:
                    have = runs.get((tag, src, tgt), {})
                    absent = [s for s in seeds if s not in have]
                    if absent:
                        missing.append(f'{combo}: {tag} {src}->{tgt} seeds {absent}')
    if missing:
        raise SystemExit('Missing rows:\n  ' + '\n  '.join(missing))


def fmt(mean, std, best):
    text = f'{mean:.2f}' if std is None else f'{mean:.2f}$\\pm${std:.2f}'
    return f'\\textbf{{{text}}}' if best else text


def tag_label(tag):
    n, k = tag[1:].split('_k')
    return rf'Ours ($N={n}$, $k={k}$)'


def build_table(runs, combo, src, best_tag, seeds):
    domains = list(COMBOS[combo])
    ordered = [src] + [d for d in domains if d != src]
    tags = (BASELINE, best_tag)
    labels = {BASELINE: 'Baseline (SAM+LoRA)', best_tag: tag_label(best_tag)}

    cells = {t: {d: {m: stats(runs, t, src, d, m, seeds) for m in METRICS}
                 for d in ordered} for t in tags}
    best = {}
    for d in ordered:
        for m in METRICS:
            vals = [cells[t][d][m][0] for t in tags if cells[t][d][m]]
            if vals:
                best[(d, m)] = (max(vals) if HIGHER_IS_BETTER[m] else min(vals))

    def is_best(value, target):
        return (value is not None and target is not None
                and abs(value - target) < 1e-9)

    lines = [
        r'\begin{table}[t]',
        r'\centering',
        r'\caption{Source domain: \texttt{%s}.}' % src.replace('_', r'\_'),
        r'\label{tab:sam_novel2_best_%s}' % src.lower(),
        r'\begin{tabular}{ll%s}' % ('c' * len(METRICS)),
        r'\toprule',
        ' & '.join([r'Target', r'Method'] + [PRETTY[m] for m in METRICS]) + r' \\',
        r'\midrule',
    ]
    for gi, d in enumerate(ordered):
        if gi:
            lines.append(r'\addlinespace[3pt]')
        for ti, tag in enumerate(tags):
            row = [r'\texttt{%s}' % d.replace('_', r'\_') if ti == 0 else '',
                   labels[tag]]
            for m in METRICS:
                st = cells[tag][d][m]
                row.append('---' if st is None
                           else fmt(st[0], st[1], is_best(st[0], best[(d, m)])))
            lines.append(' & '.join(row) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines)


def build_document(runs, seeds, selected):
    blocks = [
        '% ------------------------------------------------------------------',
        '% GENERATED FILE - do not edit by hand.',
        '% Regenerate with: python3 tools/make_sam_novel2_best_vs_baseline.py',
        f'% Seeds: {", ".join(str(s) for s in seeds)}',
        '% Winners: ' + '; '.join(f'{c}={t}' for c, (t, _) in selected.items()),
        '% Source data: logs_results/results_sam_novel2_hyper_seed*.json',
        '% ------------------------------------------------------------------',
        r'\documentclass[10pt,a4paper]{article}',
        r'\usepackage[T1]{fontenc}',
        r'\usepackage[utf8]{inputenc}',
        r'\usepackage[margin=2cm]{geometry}',
        r'\usepackage{booktabs}',
        r'\usepackage{amsmath}',
        r'\setlength{\parindent}{0pt}',
        '',
        r'\begin{document}',
        '',
    ]
    for combo, domains in COMBOS.items():
        best_tag = selected[combo][0]
        for src in domains:
            blocks.append(build_table(runs, combo, src, best_tag, seeds))
            blocks.append('')
    blocks.append(r'\end{document}')
    return '\n'.join(blocks).rstrip() + '\n'


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seed', default=str(DEFAULT_SEED),
                        choices=('42', '0', '100', 'all'),
                        help='seed(s) printed in the tables (default 100)')
    parser.add_argument('--select-by', default='reported',
                        choices=('reported', 'all'),
                        help='choose the per-combo winner using the reported '
                             'seed(s) or the 3-seed mean')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--check', action='store_true',
                        help='validate and print only; do not write')
    args = parser.parse_args()

    seeds = ALL_SEEDS if args.seed == 'all' else (int(args.seed),)
    select_seeds = ALL_SEEDS if args.select_by == 'all' else seeds
    runs = load_rows(seeds)
    check_complete(runs, seeds)
    selected = best_per_combo(runs, select_seeds)

    print(f'Seeds printed: {seeds}; selection seeds: {select_seeds}')
    for combo, (tag, score) in selected.items():
        print(f'  {combo:8s} winner {tag}  OOD Dice={score:.2f}')
    if args.check:
        print('Check only: no file written.')
        return
    tex = build_document(runs, seeds, selected)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(tex)
    print(f'Wrote {args.out.relative_to(ROOT)} ({len(tex.splitlines())} lines, '
          f'6 tables, seeds={seeds}).')


if __name__ == '__main__':
    main()
