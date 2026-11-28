#!/usr/bin/env python3
r"""Build the SAM-novel2 hyperparameter-sweep LaTeX tables from the seed JSON files.

READ-ONLY on results (never modified):
    logs_results/results_sam_novel2_hyper_seed{42,0,100}.json

WRITES (fully regenerated, never hand-edited):
    tex/sam_novel2_hyper_tables.tex

    A complete, standalone LaTeX document (\documentclass ... \begin{document}
    ... 6 tables ... \end{document}) with the required packages
    (booktabs, geometry, amsmath). Use ``--fragment`` to emit only the six
    ``table`` blocks for ``\input`` into an existing paper.

Layout
------
Six tables, one per source domain (3 breast + 3 ovarian). Each table has the
left-most columns ``N`` (num experts) and ``k`` (top-k), then all five metrics
(Dice, IoU, Precision, Recall, HD95) for the three domains of that combo,
written as ``mean $\pm$ sample std`` over seeds 42/0/100. The top data row of
every table is the baseline (``hyper_sam_lora``, no MBPFMoE/FA), followed by
the 5 x 5 grid (N in 8/16/24/32/40, k in 1..5). ``--ood-mean`` appends the
mean out-of-domain value of each metric.

Strictness
----------
Row names are matched with one anchored regular expression, never by
substring. Any of the following aborts the build:
  * duplicate (seed, config, source, target) row
  * unknown config tag, unknown N or k, seed outside {42,0,100}
  * source/target from different combos
  * a `sam_novel2_...` row that does not parse
  * a missing metric in a row
  * a missing seed for a config/source/target that is written to a table
    (unless ``--allow-missing`` is given, in which case the cell is ``---``)

Usage
-----
    python3 tools/make_sam_novel2_hyper_tables.py            # write tex
    python3 tools/make_sam_novel2_hyper_tables.py --check    # validate only
    python3 tools/make_sam_novel2_hyper_tables.py --ood-mean
    python3 tools/make_sam_novel2_hyper_tables.py --group-by target
    python3 tools/make_sam_novel2_hyper_tables.py --fragment # \input-able only
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / 'logs_results'
DEFAULT_OUT = ROOT / 'tex/sam_novel2_hyper_tables.tex'

SEEDS = (42, 0, 100)
COMBOS = {
    'breast': ('BUS_UC', 'BUSBRA', 'BUSI_WHU'),
    'ovarian': ('OTU', 'OVATUS', 'USOVA'),
}
DOMAIN_TO_COMBO = {d: c for c, ds in COMBOS.items() for d in ds}

EXPERTS = (8, 16, 24, 32, 40)
TOP_KS = (1, 2, 3, 4, 5)
BASELINE = 'sam_lora'
GRID_TAGS = [f'n{n}_k{k}' for n in EXPERTS for k in TOP_KS]
EXPECTED_TAGS = [BASELINE] + GRID_TAGS

# Anchored, exact: seed, source, target, tag. Source/target may contain '_'.
NAME_RE = re.compile(
    r'^sam_novel2_seed(?P<seed>\d+)'
    r'_s_(?P<src>.+?)'
    r'_t_(?P<tgt>.+?)'
    r'_hyper_(?P<tag>sam_lora|n(?P<n>\d+)_k(?P<k>\d+))$'
)

METRICS = ('dice', 'iou', 'precision', 'recall', 'hd95')
HIGHER_IS_BETTER = {
    'dice': True, 'iou': True, 'precision': True, 'recall': True, 'hd95': False,
}
PRETTY = {
    'dice': 'Dice', 'iou': 'IoU', 'precision': 'Prec.',
    'recall': 'Rec.', 'hd95': r'HD95$\downarrow$',
}


def load_rows() -> dict[tuple[str, str, str], dict[int, dict]]:
    """Return {(tag, source, target): {seed: results}} with strict validation."""
    runs: dict[tuple[str, str, str], dict[int, dict]] = {}
    duplicates: list[str] = []
    unparsed: list[str] = []
    unknown: list[str] = []

    for seed_file in SEEDS:
        path = LOGS / f'results_sam_novel2_hyper_seed{seed_file}.json'
        if not path.exists():
            raise SystemExit(f'Missing results file: {path}')
        entries = json.loads(path.read_text())
        if not isinstance(entries, list):
            raise SystemExit(f'{path} is not a JSON list')

        for entry in entries:
            name = str(entry.get('name', ''))
            if not name.startswith('sam_novel2_'):
                continue
            m = NAME_RE.match(name)
            if not m:
                unparsed.append(name)
                continue

            seed = int(m.group('seed'))
            src, tgt, tag = m.group('src'), m.group('tgt'), m.group('tag')

            if seed != seed_file:
                unparsed.append(f'{name}  (seed in name != file seed {seed_file})')
                continue
            if seed not in SEEDS:
                unknown.append(f'{name}  (seed {seed} not in {SEEDS})')
                continue
            if tag not in EXPECTED_TAGS:
                unknown.append(f'{name}  (tag {tag!r} not in grid)')
                continue
            if tag != BASELINE:
                n, k = int(m.group('n')), int(m.group('k'))
                if (n, k) not in {(e, t) for e in EXPERTS for t in TOP_KS}:
                    unknown.append(f'{name}  (N={n}, k={k} outside grid)')
                    continue
            if src not in DOMAIN_TO_COMBO:
                unknown.append(f'{name}  (unknown source {src!r})')
                continue
            if tgt not in DOMAIN_TO_COMBO:
                unknown.append(f'{name}  (unknown target {tgt!r})')
                continue
            if DOMAIN_TO_COMBO[src] != DOMAIN_TO_COMBO[tgt]:
                unknown.append(
                    f'{name}  (cross-combo: {DOMAIN_TO_COMBO[src]} vs '
                    f'{DOMAIN_TO_COMBO[tgt]})')
                continue

            results = entry.get('results') or {}
            missing_metrics = [m for m in METRICS if m not in results]
            if missing_metrics:
                unknown.append(f'{name}  (missing metrics {missing_metrics})')
                continue

            key = (tag, src, tgt)
            by_seed = runs.setdefault(key, {})
            if seed in by_seed:
                duplicates.append(f'{name}  (duplicate seed {seed})')
                continue
            by_seed[seed] = {m: float(results[m]) for m in METRICS}

    if unparsed:
        raise SystemExit('Unparsed sam_novel2 rows:\n  ' + '\n  '.join(sorted(unparsed)))
    if unknown:
        raise SystemExit('Invalid sam_novel2 rows:\n  ' + '\n  '.join(sorted(unknown)))
    if duplicates:
        raise SystemExit('Duplicate rows:\n  ' + '\n  '.join(sorted(duplicates)))
    return runs


def check_complete(runs, allow_missing: bool) -> list[str]:
    """Verify every (tag, source, target) has all seeds. Return missing labels."""
    missing: list[str] = []
    for combo, domains in COMBOS.items():
        for src in domains:
            for tgt in domains:
                for tag in EXPECTED_TAGS:
                    have = runs.get((tag, src, tgt), {})
                    absent = [s for s in SEEDS if s not in have]
                    if absent:
                        missing.append(
                            f'{combo}: {tag} | {src}->{tgt} | seeds {absent}')
    if missing and not allow_missing:
        raise SystemExit('Missing result rows (rerun with --allow-missing to '
                         'print them as ---):\n  ' + '\n  '.join(missing))
    return missing


def cell_stats(runs, tag, src, tgt):
    """(mean, sample std) per metric over the 3 seeds, or None if incomplete."""
    by_seed = runs.get((tag, src, tgt))
    if not by_seed or any(s not in by_seed for s in SEEDS):
        return None
    return {m: (statistics.mean(by_seed[s][m] for s in SEEDS),
                statistics.stdev(by_seed[s][m] for s in SEEDS))
            for m in METRICS}


def ood_stats(runs, tag, pairs):
    """OOD mean/std: per-seed average over the OOD pairs, then across seeds."""
    if not pairs:
        return None
    per_seed = {}
    for s in SEEDS:
        rows = [runs.get((tag, src, tgt), {}).get(s) for src, tgt in pairs]
        if any(r is None for r in rows):
            return None
        per_seed[s] = {m: statistics.mean(r[m] for r in rows) for m in METRICS}
    return {m: (statistics.mean(per_seed[s][m] for s in SEEDS),
                statistics.stdev(per_seed[s][m] for s in SEEDS))
            for m in METRICS}


def fmt_cell(stats, metric, is_best: bool) -> str:
    mean, std = stats
    text = f'{mean:.2f}$\\pm${std:.2f}'
    return f'\\textbf{{{text}}}' if is_best else text


def build_table(runs, combo: str, fixed: str, role: str,
                allow_missing: bool, with_ood_mean: bool) -> str:
    """Build one table. role='source' rows use src=fixed; role='target' tgt=fixed."""
    domains = list(COMBOS[combo])
    ordered = [fixed] + [d for d in domains if d != fixed]
    ood_pairs = [((fixed, d) if role == 'source' else (d, fixed))
                 for d in ordered if d != fixed]

    def row_cells(tag):
        cells = []
        for d in ordered:
            src, tgt = (fixed, d) if role == 'source' else (d, fixed)
            cells.append(cell_stats(runs, tag, src, tgt))
        return cells, ood_stats(runs, tag, ood_pairs)

    table_cells = {tag: row_cells(tag) for tag in EXPECTED_TAGS}

    # Best mean per metric column, across the whole table (baseline included).
    best: dict[tuple[int, str], float] = {}
    for tag, (cells, ood) in table_cells.items():
        blocks = list(cells) + ([ood] if with_ood_mean else [])
        for bi, block in enumerate(blocks):
            if block is None:
                continue
            for metric in METRICS:
                mean = block[metric][0]
                cur = best.get((bi, metric))
                better = cur is None or (
                    mean > cur if HIGHER_IS_BETTER[metric] else mean < cur)
                if better:
                    best[(bi, metric)] = mean

    def is_best(block, bi, metric):
        if block is None:
            return False
        target = best.get((bi, metric))
        return target is not None and abs(block[metric][0] - target) < 1e-9

    n_blocks = len(ordered) + (1 if with_ood_mean else 0)
    ncols = 2 + len(METRICS) * n_blocks

    lines: list[str] = []
    lines.append(r'\begin{table}[t]')
    lines.append(r'\centering')
    lines.append(r'\scriptsize')
    lines.append(r'\setlength{\tabcolsep}{1.5pt}')
    lines.append(
        r'\caption{SAM-novel2 hyperparameter sweep on the \texttt{%s} combo '
        r'(%s: \texttt{%s}). All five metrics as mean $\pm$ sample std over '
        r'seeds 42/0/100. The \texttt{%s} block is in-domain%s. Best mean per '
        r'column in bold.}' % (
            combo, role.lower(), fixed, fixed,
            r'; \emph{OOD mean} averages the other two domains'
            if with_ood_mean else ''))
    lines.append(r'\label{tab:sam_novel2_%s}' % fixed.lower())
    lines.append(r'\begin{tabular}{ll%s}' % ('c' * len(METRICS) * n_blocks))

    groups = ordered + ([r'\emph{OOD mean}'] if with_ood_mean else [])
    head1 = ['', '']
    for g in groups:
        name = g if g.startswith(r'\emph') else r'\texttt{%s}' % g
        head1.append(r'\multicolumn{%d}{c}{%s}' % (len(METRICS), name))
    lines.append(' & '.join(head1) + r' \\')
    lines.append(''.join(
        r'\cmidrule(lr){%d-%d}' % (3 + len(METRICS) * i,
                                   2 + len(METRICS) * (i + 1))
        for i in range(n_blocks)))

    head2 = [r'$N$', r'$k$']
    for _ in groups:
        head2 += [PRETTY[m] for m in METRICS]
    lines.append(' & '.join(head2) + r' \\')
    lines.append(r'\midrule')

    # Baseline row: left columns merged.
    cells, ood = table_cells[BASELINE]
    blocks = list(cells) + ([ood] if with_ood_mean else [])
    row = [r'\multicolumn{2}{l}{Baseline (SAM+LoRA)}']
    for bi, block in enumerate(blocks):
        if block is None:
            row += ['---'] * len(METRICS)
        else:
            row += [fmt_cell(block[m], m, is_best(block, bi, m)) for m in METRICS]
    lines.append(' & '.join(row) + r' \\')
    lines.append(r'\midrule')

    for gi, n in enumerate(EXPERTS):
        for k in TOP_KS:
            tag = f'n{n}_k{k}'
            cells, ood = table_cells[tag]
            blocks = list(cells) + ([ood] if with_ood_mean else [])
            row = [str(n), str(k)]
            for bi, block in enumerate(blocks):
                if block is None:
                    row += ['---'] * len(METRICS)
                else:
                    row += [fmt_cell(block[m], m, is_best(block, bi, m))
                            for m in METRICS]
            lines.append(' & '.join(row) + r' \\')
        if gi < len(EXPERTS) - 1:
            lines.append(r'\addlinespace[2pt]')

    lines.append(r'\bottomrule')
    lines.append(r'\end{tabular}')
    lines.append(r'\end{table}')
    return '\n'.join(lines)


def build_document(runs, group_by: str, allow_missing: bool,
                   with_ood_mean: bool, fragment: bool = False) -> str:
    blocks = [
        '% ------------------------------------------------------------------',
        '% GENERATED FILE - do not edit by hand.',
        '% Regenerate with: python3 tools/make_sam_novel2_hyper_tables.py',
        '% Source data: logs_results/results_sam_novel2_hyper_seed{42,0,100}.json',
        '% ------------------------------------------------------------------',
    ]
    if not fragment:
        blocks += [
            r'\documentclass[10pt,a4paper,landscape]{article}',
            r'\usepackage[T1]{fontenc}',
            r'\usepackage[utf8]{inputenc}',
            r'\usepackage[a4paper,landscape,margin=1cm]{geometry}',
            r'\usepackage{booktabs}',
            r'\usepackage{amsmath}',
            r'\setlength{\parindent}{0pt}',
            '',
            r'\begin{document}',
            '',
            r'\section*{SAM-novel2 hyperparameter sweep (seeds 42, 0, 100)}',
            r'\noindent Each table is one source domain of the sweep: the two left '
            r'columns are the number of experts $N$ and the routing top-$k$; the top '
            r'row is the SAM+LoRA baseline, followed by the $5\times5$ grid. All five '
            r'metrics are mean $\pm$ sample std over seeds 42/0/100; the block named '
            r'after the table domain is in-domain.',
            '',
        ]
    else:
        blocks += [r'% Include with \input{...} inside an existing document.',
                   r'% Requires: \usepackage{booktabs}.', '']

    for combo, domains in COMBOS.items():
        for d in domains:
            if not fragment:
                blocks.append(r'\clearpage')
            blocks.append(build_table(runs, combo, d, group_by, allow_missing,
                                      with_ood_mean))
            blocks.append('')

    if not fragment:
        blocks.append(r'\end{document}')
    return '\n'.join(blocks).rstrip() + '\n'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--group-by', choices=('source', 'target'), default='source',
                        help='one table per source (default) or per target domain')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT,
                        help=f'output .tex path (default: {DEFAULT_OUT.relative_to(ROOT)})')
    parser.add_argument('--check', action='store_true',
                        help='validate inputs and print stats; do not write the .tex')
    parser.add_argument('--allow-missing', action='store_true',
                        help='write --- for rows missing a seed instead of aborting')
    parser.add_argument('--ood-mean', action='store_true',
                        help='append a mean out-of-domain block for each metric')
    parser.add_argument('--fragment', action='store_true',
                        help='emit only the 6 table blocks (for \\input) instead of a '
                             'standalone document')
    args = parser.parse_args()

    runs = load_rows()
    missing = check_complete(runs, args.allow_missing)

    configs = len(runs) // (9 * 2)  # (tag, src, tgt) cells / (pairs per combo)
    rows_per_seed = sum(len(v) for v in runs.values())
    print(f'Loaded {configs} config tags, {len(runs)} source/target cells, '
          f'{rows_per_seed} seed rows.')
    if missing:
        print(f'WARNING: {len(missing)} incomplete cells will print as "---".')
    if args.check:
        print('Check only: no file written.')
        return

    tex = build_document(runs, args.group_by, args.allow_missing,
                         args.ood_mean, args.fragment)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(tex)
    kind = 'fragment' if args.fragment else 'standalone document'
    print(f'Wrote {args.out.relative_to(ROOT)} '
          f'({len(tex.splitlines())} lines, 6 tables, {kind}, '
          f'group-by={args.group_by}, 5 metrics, mean$\\pm$std, '
          f'ood-mean={args.ood_mean}).')


if __name__ == '__main__':
    main()
