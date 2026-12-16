#!/usr/bin/env python3
r"""Baseline (SAM+LoRA) vs the multi-partner MBPF-MoE config.

READ-ONLY on results:
    logs_results/results_sam_novel2_ablation_seed{42,0,100}.json   (baseline)
    logs_results/results_sam_novel2_multi_partner_seed{42,0,100}.json

WRITES (fully regenerated, never hand-edited):
    tex/sam_novel2_baseline_vs_multi_partner.tex

Six tables, one per source domain.  Each table stacks one block per target
domain (the source first = in-domain, then the other two = out-of-domain) and
reports two rows per block:

    Baseline                      <- hyper_sam_lora   (ablation file)
    Ours (multi-partner)          <- multi_partner    (multi-partner file)

All five metrics (Dice, IoU, Precision, Recall, HD95) are reported as
mean $\pm$ sample std over the seeds, and the best value per target/metric is
bold (HD95: lowest).  The caption is the source domain only; there is no table
note.

Strictness: exact anchored name match (longest domain first, so ``BUS_UC`` is
not clipped to ``BUS``).  Aborts on unparsable ``sam_novel2_*`` rows, unknown
tags/domains, cross-combo pairs, duplicate rows, missing metrics or missing
seeds.

Usage
-----
    python3 tools/make_sam_novel2_baseline_vs_multi_partner.py
    python3 tools/make_sam_novel2_baseline_vs_multi_partner.py --check
    python3 tools/make_sam_novel2_baseline_vs_multi_partner.py --markdown
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / 'logs_results'
DEFAULT_OUT = ROOT / 'tex/sam_novel2_baseline_vs_multi_partner.tex'
ALL_SEEDS = (42, 0, 100)

COMBOS = {
    'breast': ('BUS_UC', 'BUSBRA', 'BUSI_WHU'),
    'ovarian': ('OTU', 'OVATUS', 'USOVA'),
}
DOMAIN_TO_COMBO = {d: c for c, ds in COMBOS.items() for d in ds}

# Column order of the two rows and the file each row is read from.
ROWS = (
    ('hyper_sam_lora', 'ablation', 'Baseline'),
    ('multi_partner', 'multi_partner', 'Ours (multi-partner)'),
)

METRICS = ('dice', 'iou', 'precision', 'recall', 'hd95')
PRETTY = {
    'dice': 'Dice', 'iou': 'IoU', 'precision': 'Prec.',
    'recall': 'Rec.', 'hd95': r'HD95$\downarrow$',
}
MD_PRETTY = {
    'dice': 'Dice', 'iou': 'IoU', 'precision': 'Prec.',
    'recall': 'Rec.', 'hd95': 'HD95↓',
}
HIGHER_IS_BETTER = {
    'dice': True, 'iou': True, 'precision': True, 'recall': True, 'hd95': False,
}

# Longest alternative first so BUS_UC wins over BUS, OVATUS over OVAT, ...
_DOM = '|'.join(sorted(DOMAIN_TO_COMBO, key=len, reverse=True))
NAME_RE = re.compile(
    rf'^sam_novel2_seed(?P<seed>\d+)'
    rf'_s_(?P<src>{_DOM})_t_(?P<tgt>{_DOM})'
    rf'_(?P<tag>hyper_[a-z0-9_]+|multi_partner)$'
)
# Other cases of the same ablation file: not used here, silently skipped.
IGNORED_TAGS = {'hyper_n24_k3_nomix', 'hyper_n24_k3_mix'}


def results_path(source: str, seed: int) -> Path:
    if source == 'ablation':
        return LOGS / f'results_sam_novel2_ablation_seed{seed}.json'
    return LOGS / f'results_sam_novel2_multi_partner_seed{seed}.json'


def load_rows(seeds):
    """{(tag, src, tgt): {seed: {metric: value}}} with strict validation."""
    known = {tag for tag, _, _ in ROWS}
    runs: dict[tuple[str, str, str], dict[int, dict]] = {}
    problems: list[str] = []
    for seed in seeds:
        for source in sorted({src for _, src, _ in ROWS}):
            path = results_path(source, seed)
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
                if int(m['seed']) != seed:
                    problems.append(f'seed mismatch: {name}')
                    continue
                tag, src, tgt = m['tag'], m['src'], m['tgt']
                if tag not in known:
                    if tag not in IGNORED_TAGS:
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


def check_complete(runs, seeds):
    missing = []
    for combo, domains in COMBOS.items():
        for src in domains:
            for tgt in domains:
                for tag, _, _ in ROWS:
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
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else None)


def ordered_targets(combo, src):
    domains = list(COMBOS[combo])
    return [src] + [d for d in domains if d != src]


def build_table(runs, combo, src, seeds):
    tags = [(tag, label) for tag, _, label in ROWS]
    targets = ordered_targets(combo, src)

    cells = {tag: {tgt: {m: stats(runs, tag, src, tgt, m, seeds) for m in METRICS}
                   for tgt in targets} for tag, _ in tags}
    best = {}
    for tgt in targets:
        for m in METRICS:
            vals = [cells[tag][tgt][m][0] for tag, _ in tags
                    if cells[tag][tgt][m]]
            if vals:
                best[(tgt, m)] = max(vals) if HIGHER_IS_BETTER[m] else min(vals)

    def is_best(value, target):
        return (value is not None and target is not None
                and abs(value - target) < 1e-9)

    def fmt(mean, std, flag):
        text = f'{mean:.2f}' if std is None else f'{mean:.2f}$\\pm${std:.2f}'
        return f'\\textbf{{{text}}}' if flag else text

    lines = [
        r'\begin{table}[t]',
        r'\centering',
        r'\caption{Source: %s}' % src.replace('_', r'\_'),
        r'\begin{tabular}{ll%s}' % ('c' * len(METRICS)),
        r'\toprule',
        ' & '.join([r'Target', r'Method'] + [PRETTY[m] for m in METRICS]) + r' \\',
        r'\midrule',
    ]
    for gi, tgt in enumerate(targets):
        if gi:
            lines.append(r'\addlinespace[3pt]')
        for ti, (tag, label) in enumerate(tags):
            row = [r'\texttt{%s}' % tgt.replace('_', r'\_') if ti == 0 else '',
                   label]
            for m in METRICS:
                st = cells[tag][tgt][m]
                row.append('---' if st is None
                           else fmt(st[0], st[1], is_best(st[0], best[(tgt, m)])))
            lines.append(' & '.join(row) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines)


def build_markdown(runs, combo, src, seeds):
    tags = [(tag, label) for tag, _, label in ROWS]
    targets = ordered_targets(combo, src)
    cells = {tag: {tgt: {m: stats(runs, tag, src, tgt, m, seeds) for m in METRICS}
                   for tgt in targets} for tag, _ in tags}
    best = {}
    for tgt in targets:
        for m in METRICS:
            vals = [cells[tag][tgt][m][0] for tag, _ in tags
                    if cells[tag][tgt][m]]
            if vals:
                best[(tgt, m)] = max(vals) if HIGHER_IS_BETTER[m] else min(vals)

    out = [f'**Source: {src}**', '',
           '| Target | Method | ' + ' | '.join(MD_PRETTY[m] for m in METRICS) + ' |',
           '|---|---|' + '---|' * len(METRICS)]
    for gi, tgt in enumerate(targets):
        for ti, (tag, label) in enumerate(tags):
            row = [f'`{tgt}`' if ti == 0 else '', label]
            for m in METRICS:
                st = cells[tag][tgt][m]
                if st is None:
                    row.append('---')
                    continue
                text = (f'{st[0]:.2f}' if st[1] is None
                        else f'{st[0]:.2f}±{st[1]:.2f}')
                if abs(st[0] - best[(tgt, m)]) < 1e-9:
                    text = f'**{text}**'
                row.append(text)
            out.append('| ' + ' | '.join(row) + ' |')
        if gi < len(targets) - 1:
            out.append('| | |' + ' |' * len(METRICS))
    return '\n'.join(out)


def build_document(runs, seeds):
    blocks = [
        '% ------------------------------------------------------------------',
        '% GENERATED FILE - do not edit by hand.',
        '% Regenerate with: python3 tools/make_sam_novel2_baseline_vs_multi_partner.py',
        f'% Seeds: {", ".join(str(s) for s in seeds)} (mean $\\pm$ sample std)',
        '% Rows: hyper_sam_lora (ablation) | multi_partner',
        '% Source data: logs_results/results_sam_novel2_ablation_seed*.json',
        '%              logs_results/results_sam_novel2_multi_partner_seed*.json',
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
        for src in domains:
            blocks.append(build_table(runs, combo, src, seeds))
            blocks.append('')
    blocks.append(r'\end{document}')
    return '\n'.join(blocks).rstrip() + '\n'


def parse_seeds(text):
    seeds = tuple(int(x) for x in str(text).replace(',', ' ').split())
    if not seeds:
        raise SystemExit('No seeds given')
    return seeds


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seeds', default='42,0,100',
                        help='seeds used for mean +- sample std (default 42,0,100)')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--check', action='store_true',
                        help='validate and print only; do not write')
    parser.add_argument('--markdown', action='store_true',
                        help='also print markdown tables to stdout')
    args = parser.parse_args()

    seeds = parse_seeds(args.seeds)
    runs = load_rows(seeds)
    check_complete(runs, seeds)

    print(f'Seeds: {seeds} (mean $\\pm$ std); rows: '
          + ', '.join(tag for tag, _, _ in ROWS))
    for combo, domains in COMBOS.items():
        for src in domains:
            line = []
            for tag, _, label in ROWS:
                ood = statistics.mean(
                    stats(runs, tag, src, tgt, 'dice', seeds)[0]
                    for tgt in domains if tgt != src)
                line.append(f'{tag}={ood:.2f}')
            print(f'  {src:9s} OOD Dice: ' + '  '.join(line))

    if args.markdown:
        for combo, domains in COMBOS.items():
            for src in domains:
                print()
                print(build_markdown(runs, combo, src, seeds))

    if args.check:
        print('Check only: no file written.')
        return
    tex = build_document(runs, seeds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(tex)
    print(f'Wrote {args.out.relative_to(ROOT)} '
          f'({len(tex.splitlines())} lines, 6 tables, seeds={seeds}).')


if __name__ == '__main__':
    main()
