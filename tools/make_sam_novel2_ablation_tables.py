#!/usr/bin/env python3
r"""Ablation tables (baseline / MBPF-MoE no-mix / MBPF-MoE mix).

READ-ONLY on results:
    logs_results/results_sam_novel2_ablation_seed{42,0,100}.json

WRITES (fully regenerated, never hand-edited):
    tex/sam_novel2_ablation_tables.tex

Twelve tables, one per source domain (6) for the 3-seed mean +- sample std,
and the same 6 again for a single seed (seed 42 by default).

Rows in each table: the in-domain result first, then the two out-of-domain
results, one block per target domain, three rows per block:
    Baseline (SAM+LoRA)          <- hyper_sam_lora
    Ours (N=24, k=3, no mix)     <- hyper_n24_k3_nomix
    Ours (N=24, k=3, mix)        <- hyper_n24_k3_mix
All five metrics (Dice, IoU, Precision, Recall, HD95) are reported; the best
value per target/metric is bold (HD95: lowest).

Strictness: exact anchored name match, no substring lookup. Aborts on
duplicate rows, unknown tags/domains, cross-combo pairs, unparsable
``sam_novel2_*`` rows, missing metrics, or missing seeds.

Usage
-----
    python3 tools/make_sam_novel2_ablation_tables.py
    python3 tools/make_sam_novel2_ablation_tables.py --check
    python3 tools/make_sam_novel2_ablation_tables.py --seeds 42,0,100 --single-seed 0
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / 'logs_results'
DEFAULT_OUT = ROOT / 'tex/sam_novel2_ablation_tables.tex'

COMBOS = {
    'breast': ('BUS_UC', 'BUSBRA', 'BUSI_WHU'),
    'ovarian': ('OTU', 'OVATUS', 'USOVA'),
}
DOMAIN_TO_COMBO = {d: c for c, ds in COMBOS.items() for d in ds}

TAGS = ('sam_lora', 'n24_k3_nomix', 'n24_k3_mix')
LABELS = {
    'sam_lora': 'Baseline (SAM+LoRA)',
    'n24_k3_nomix': r'Ours ($N=24$, $k=3$, no mix)',
    'n24_k3_mix': r'Ours ($N=24$, $k=3$, mix)',
}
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
    r'_hyper_(?P<tag>sam_lora|n24_k3_nomix|n24_k3_mix)$'
)


def load_rows(seeds):
    """{(tag, src, tgt): {seed: {metric: value}}} with strict validation."""
    runs: dict[tuple[str, str, str], dict[int, dict]] = {}
    problems: list[str] = []
    for seed_file in seeds:
        path = LOGS / f'results_sam_novel2_ablation_seed{seed_file}.json'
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


def check_complete(runs, seeds):
    missing = []
    for combo, domains in COMBOS.items():
        for src in domains:
            for tgt in domains:
                for tag in TAGS:
                    have = runs.get((tag, src, tgt), {})
                    absent = [s for s in seeds if s not in have]
                    if absent:
                        missing.append(f'{combo}: {tag} {src}->{tgt} seeds {absent}')
    if missing:
        raise SystemExit('Missing rows:\n  ' + '\n  '.join(missing))


def stats(runs, tag, src, tgt, metric, seeds):
    by_seed = runs.get((tag, src, tgt))
    if not by_seed or any(s not in by_seed for s in seeds):
        return None
    vals = [by_seed[s][metric] for s in seeds]
    mean = statistics.mean(vals)
    return mean, (statistics.stdev(vals) if len(vals) > 1 else None)


def fmt(mean, std, best):
    text = f'{mean:.2f}' if std is None else f'{mean:.2f}$\\pm${std:.2f}'
    return f'\\textbf{{{text}}}' if best else text


def build_table(runs, combo, src, seeds, part):
    domains = list(COMBOS[combo])
    ordered = [src] + [d for d in domains if d != src]

    cells = {t: {d: {m: stats(runs, t, src, d, m, seeds) for m in METRICS}
                 for d in ordered} for t in TAGS}
    best = {}
    for d in ordered:
        for m in METRICS:
            vals = [cells[t][d][m][0] for t in TAGS if cells[t][d][m]]
            if vals:
                best[(d, m)] = max(vals) if HIGHER_IS_BETTER[m] else min(vals)

    def is_best(value, target):
        return (value is not None and target is not None
                and abs(value - target) < 1e-9)

    if part == 'mean':
        caption = (r'\caption{Source domain: \texttt{%s}. Mean $\pm$ sample std '
                   r'over seeds %s.}' % (src.replace('_', r'\_'),
                                         '/'.join(str(s) for s in seeds)))
        label = 'tab:ablation_mean_%s' % src.lower()
    else:
        caption = (r'\caption{Source domain: \texttt{%s}. Seed %s only.}'
                   % (src.replace('_', r'\_'), '/'.join(str(s) for s in seeds)))
        label = 'tab:ablation_seed%s_%s' % (
            '_'.join(str(s) for s in seeds), src.lower())

    lines = [
        r'\begin{table}[t]',
        r'\centering',
        caption,
        r'\label{%s}' % label,
        r'\begin{tabular}{ll%s}' % ('c' * len(METRICS)),
        r'\toprule',
        ' & '.join([r'Target', r'Method'] + [PRETTY[m] for m in METRICS]) + r' \\',
        r'\midrule',
    ]
    for gi, d in enumerate(ordered):
        if gi:
            lines.append(r'\addlinespace[3pt]')
        for ti, tag in enumerate(TAGS):
            row = [r'\texttt{%s}' % d.replace('_', r'\_') if ti == 0 else '',
                   LABELS[tag]]
            for m in METRICS:
                st = cells[tag][d][m]
                row.append('---' if st is None
                           else fmt(st[0], st[1], is_best(st[0], best[(d, m)])))
            lines.append(' & '.join(row) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines)


def build_document(runs, seeds, single_seed):
    blocks = [
        '% ------------------------------------------------------------------',
        '% GENERATED FILE - do not edit by hand.',
        '% Regenerate with: python3 tools/make_sam_novel2_ablation_tables.py',
        f'% Mean tables seeds: {", ".join(str(s) for s in seeds)}',
        f'% Single-seed tables: {", ".join(str(s) for s in single_seed)}',
        '% Source data: logs_results/results_sam_novel2_ablation_seed*.json',
        '% Ablation: hyper_sam_lora | hyper_n24_k3_nomix | hyper_n24_k3_mix',
        '% ------------------------------------------------------------------',
        r'\documentclass[10pt,a4paper]{article}',
        r'\usepackage[T1]{fontenc}',
        r'\usepackage[utf8]{inputenc}',
        r'\usepackage[a4paper,margin=2cm]{geometry}',
        r'\usepackage{booktabs}',
        r'\usepackage{amsmath}',
        r'\setlength{\parindent}{0pt}',
        '',
        r'\begin{document}',
        '',
        r'\section*{Ablation, mean $\pm$ sample std over seeds '
        + '/'.join(str(s) for s in seeds) + '}',
        '',
    ]
    for combo, domains in COMBOS.items():
        for src in domains:
            blocks.append(build_table(runs, combo, src, seeds, 'mean'))
            blocks.append('')
    blocks += [
        r'\clearpage',
        r'\section*{Ablation, seed '
        + '/'.join(str(s) for s in single_seed) + ' only}',
        '',
    ]
    for combo, domains in COMBOS.items():
        for src in domains:
            blocks.append(build_table(runs, combo, src, single_seed, 'single'))
            blocks.append('')
    blocks.append(r'\end{document}')
    return '\n'.join(blocks).rstrip() + '\n'


def parse_seeds(text):
    seeds = tuple(int(x) for x in text.replace(',', ' ').split())
    if not seeds:
        raise SystemExit('No seeds given')
    return seeds


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seeds', default='42,0,100',
                        help='seeds for the mean +- std tables (default 42,0,100)')
    parser.add_argument('--single-seed', default='42',
                        help='seed for the second table set (default 42)')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--check', action='store_true',
                        help='validate and print only; do not write')
    args = parser.parse_args()

    seeds = parse_seeds(args.seeds)
    single_seed = parse_seeds(args.single_seed)
    runs = load_rows(tuple(dict.fromkeys(seeds + single_seed)))
    check_complete(runs, seeds)
    check_complete(runs, single_seed)

    print(f'Mean tables seeds: {seeds}; single-seed tables: {single_seed}')
    for combo, domains in COMBOS.items():
        for src in domains:
            row = []
            for tag in TAGS:
                vals = [stats(runs, tag, src, tgt, 'dice', seeds)[0]
                        for tgt in domains if tgt != src]
                row.append(f'{tag}={statistics.mean(vals):.2f}')
            print(f'  {src:9s} OOD Dice (3 seeds): ' + '  '.join(row))
    if args.check:
        print('Check only: no file written.')
        return
    tex = build_document(runs, seeds, single_seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(tex)
    print(f'Wrote {args.out.relative_to(ROOT)} '
          f'({len(tex.splitlines())} lines, 12 tables).')


if __name__ == '__main__':
    main()
