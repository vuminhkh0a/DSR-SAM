#!/usr/bin/env python3
r"""SAM-novel2 seed-100 tables: baseline vs no-mix vs mix-1p (N=8/16/24, k=1/2/3).

READ-ONLY on results:
    logs_results/results_sam_novel2_hyper_seed100.json
        - baseline: hyper_sam_lora
        - no mix  : hyper_n8/16/24_k1/2/3
    logs_results/results_sam_novel2_hyper_1p_seed100.json
        - mix 1p  : hyper_n8/16/24_k1/2/3

WRITES (fully regenerated, never hand-edited):
    tex/sam_novel2_1p_vs_nomix_seed100.tex

Six tables, one per source domain (3 breast + 3 ovarian), seed 100 only.
Each table has three target-domain blocks (in-domain source first, then the
two other domains of the same combo). Each block has 19 rows:
    Baseline (SAM+LoRA)
    9 x No mix   (N=8/16/24, k=1/2/3)
    9 x Mix 1p   (N=8/16/24, k=1/2/3)
All five metrics (Dice, IoU, Precision, Recall, HD95) are reported. For each
target/metric, the best value across the 19 rows is bold (HD95 lowest is best).

Usage
-----
    python3 tools/make_sam_novel2_1p_vs_nomix_seed100_tables.py
    python3 tools/make_sam_novel2_1p_vs_nomix_seed100_tables.py --check
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / 'logs_results'
DEFAULT_OUT = ROOT / 'tex/sam_novel2_1p_vs_nomix_seed100.tex'
SEED = 100

COMBOS = {
    'breast': ('BUS_UC', 'BUSBRA', 'BUSI_WHU'),
    'ovarian': ('OTU', 'OVATUS', 'USOVA'),
}
DOMAIN_TO_COMBO = {d: c for c, ds in COMBOS.items() for d in ds}

EXPERTS = (8, 16, 24)
TOP_KS = (1, 2, 3)
GRID_TAGS = [f'n{n}_k{k}' for n in EXPERTS for k in TOP_KS]
BASELINE = 'sam_lora'
VARIANT_LABEL = {
    'baseline': 'Baseline (SAM+LoRA)',
    'no_mix': 'No mix',
    'mix_1p': 'Mix 1p',
}

METRICS = ('dice', 'iou', 'precision', 'recall', 'hd95')
PRETTY = {
    'dice': 'Dice',
    'iou': 'IoU',
    'precision': 'Prec.',
    'recall': 'Rec.',
    'hd95': r'HD95$\downarrow$',
}
HIGHER_IS_BETTER = {
    'dice': True,
    'iou': True,
    'precision': True,
    'recall': True,
    'hd95': False,
}

NAME_RE = re.compile(
    r'^sam_novel2_seed(?P<seed>\d+)'
    r'_s_(?P<src>.+?)'
    r'_t_(?P<tgt>.+?)'
    r'_hyper_(?P<tag>sam_lora|n(?P<n>\d+)_k(?P<k>\d+))$'
)


def load_rows(path: Path):
    """Return {(tag, src, tgt): {metric: value}} with strict validation."""
    if not path.exists():
        raise SystemExit(f'Missing results file: {path}')
    entries = json.loads(path.read_text())
    if not isinstance(entries, list):
        raise SystemExit(f'{path} is not a JSON list')

    runs = {}
    problems = []
    for entry in entries:
        name = str(entry.get('name', ''))
        if not name.startswith('sam_novel2_'):
            continue
        m = NAME_RE.match(name)
        if not m:
            problems.append(f'unparsed: {name}')
            continue
        seed = int(m.group('seed'))
        src, tgt, tag = m.group('src'), m.group('tgt'), m.group('tag')
        if seed != SEED:
            problems.append(f'unexpected seed {seed}: {name}')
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
        key = (tag, src, tgt)
        if key in runs:
            problems.append(f'duplicate row: {name}')
            continue
        runs[key] = {x: float(res[x]) for x in METRICS}

    if problems:
        raise SystemExit('Invalid input rows:\n  ' + '\n  '.join(sorted(problems)))
    return runs


def check_required(hyper_rows, mix_rows):
    missing = []
    for combo, domains in COMBOS.items():
        for src in domains:
            for tgt in domains:
                required = [(BASELINE, 'hyper')]
                required += [(tag, 'hyper') for tag in GRID_TAGS]
                required += [(tag, 'mix_1p') for tag in GRID_TAGS]
                for tag, source_kind in required:
                    rows = hyper_rows if source_kind == 'hyper' else mix_rows
                    if (tag, src, tgt) not in rows:
                        missing.append(
                            f'{combo}: {source_kind} {tag} {src}->{tgt}')
    if missing:
        raise SystemExit('Missing required rows:\n  ' + '\n  '.join(missing))


def table_rows(hyper_rows, mix_rows, src, tgt):
    """Return ordered row specs and their values for one target block."""
    specs = [(VARIANT_LABEL['baseline'], '---', '---',
              hyper_rows[(BASELINE, src, tgt)])]
    for tag in GRID_TAGS:
        n, k = tag[1:].split('_k')
        specs.append((VARIANT_LABEL['no_mix'], n, k,
                      hyper_rows[(tag, src, tgt)]))
    for tag in GRID_TAGS:
        n, k = tag[1:].split('_k')
        specs.append((VARIANT_LABEL['mix_1p'], n, k,
                      mix_rows[(tag, src, tgt)]))
    return specs


def fmt(value, is_best):
    text = f'{value:.2f}'
    return f'\\textbf{{{text}}}' if is_best else text


def build_table(hyper_rows, mix_rows, combo, src):
    domains = list(COMBOS[combo])
    ordered = [src] + [d for d in domains if d != src]
    target_specs = {
        tgt: table_rows(hyper_rows, mix_rows, src, tgt)
        for tgt in ordered
    }

    lines = [
        r'\begin{table}[t]',
        r'\centering',
        r'\scriptsize',
        r'\setlength{\tabcolsep}{3.5pt}',
        r'\caption{Source domain: \texttt{%s}. Seed %d only. '
        r'Baseline, 9 no-mix and 9 mix-1p rows ($N=8,16,24$, $k=1,2,3$); '
        r'best value per target/metric in bold.}'
        % (src.replace('_', r'\_'), SEED),
        r'\label{tab:sam_novel2_1p_vs_nomix_seed%d_%s}'
        % (SEED, src.lower()),
        r'\begin{tabular}{llllccccc}',
        r'\toprule',
        ' & '.join(
            [r'Target', r'Variant', r'$N$', r'$k$']
            + [PRETTY[m] for m in METRICS]
        ) + r' \\',
        r'\midrule',
    ]

    for gi, tgt in enumerate(ordered):
        if gi:
            lines.append(r'\addlinespace[3pt]')
        specs = target_specs[tgt]
        best = {}
        for m in METRICS:
            vals = [row[3][m] for row in specs]
            best[m] = max(vals) if HIGHER_IS_BETTER[m] else min(vals)
        target_label = r'\texttt{%s}' % tgt.replace('_', r'\_')
        for ri, (variant, n_text, k_text, vals) in enumerate(specs):
            if ri == 1:
                lines.append(r'\addlinespace[2pt]')
            if ri == 10:
                lines.append(r'\addlinespace[2pt]')
            row = [
                target_label if ri == 0 else '',
                variant,
                n_text,
                k_text,
            ]
            for m in METRICS:
                is_best = abs(vals[m] - best[m]) < 1e-9
                row.append(fmt(vals[m], is_best))
            lines.append(' & '.join(row) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines)


def build_document(hyper_rows, mix_rows):
    blocks = [
        '% ------------------------------------------------------------------',
        '% GENERATED FILE - do not edit by hand.',
        '% Regenerate with: python3 tools/make_sam_novel2_1p_vs_nomix_seed100_tables.py',
        f'% Seed: {SEED} only',
        '% Source data: logs_results/results_sam_novel2_hyper_seed100.json',
        '%              logs_results/results_sam_novel2_hyper_1p_seed100.json',
        '% Rows: baseline | no mix (N=8,16,24 k=1,2,3) | mix 1p (N=8,16,24 k=1,2,3)',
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
        r'\section*{SAM-novel2 baseline vs no mix vs mix 1p (seed '
        f'{SEED} only)' + '}',
        '',
    ]
    for combo, domains in COMBOS.items():
        for src in domains:
            blocks.append(build_table(hyper_rows, mix_rows, combo, src))
            blocks.append('')
    blocks.append(r'\end{document}')
    return '\n'.join(blocks).rstrip() + '\n'


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--check', action='store_true',
                        help='validate inputs and print summary only; no write')
    args = parser.parse_args()

    hyper_path = LOGS / f'results_sam_novel2_hyper_seed{SEED}.json'
    mix_path = LOGS / f'results_sam_novel2_hyper_1p_seed{SEED}.json'
    hyper_rows = load_rows(hyper_path)
    mix_rows = load_rows(mix_path)
    check_required(hyper_rows, mix_rows)

    print(f'Loaded seed {SEED}: hyper rows={len(hyper_rows)}, '
          f'mix-1p rows={len(mix_rows)}')
    print(f'Selected grid: N={EXPERTS}, k={TOP_KS} ({len(GRID_TAGS)} configs)')
    if args.check:
        print('Check only: no file written.')
        return

    tex = build_document(hyper_rows, mix_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(tex)
    print(f'Wrote {args.out} ({len(tex.splitlines())} lines, 6 tables).')


if __name__ == '__main__':
    main()
