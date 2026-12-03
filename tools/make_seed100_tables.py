#!/usr/bin/env python3
r"""Data entry for the seed-100 tables: 3 SOTA tables + 6 hyperparameter tables.

READ-ONLY on every result file (nothing in logs_results/ is modified):
    logs_results/results.json
        -> *_yolov8x_seed100 rows of the SOTA study (ovarian sources only)
    logs_results/results_sam_novel2_hyper_seed100.json
        -> sam_novel2_seed100_* rows of the hyperparameter sweep (6 sources)

WRITES (fully regenerated):
    tex/seed100_tables.tex
        A standalone LaTeX document holding 9 tables and no \caption/\label:
          * 3 SOTA tables, one per ovarian source (OTU, OVATUS, USOVA), with
            the two cross-domain targets stacked as row blocks
          * 6 hyperparameter tables, one per source domain (3 ovarian +
            3 breast), rows = baseline + the 5x5 (N, k) grid
        Only seed 100 is used, so every cell is a single number (2 decimals).
        The best value of every metric column is bold (HD95: lowest is best).

Excluded methods (never written): dsr_sam, dsr_sam2, sam_novel1, i.e. any name
containing 'dsr_sam' or 'sam_novel1'.

Usage (from y_DG/):
    python3 tools/make_seed100_tables.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / 'logs_results'
SOTA_RESULTS = LOGS / 'results.json'
HYPER_RESULTS = LOGS / 'results_sam_novel2_hyper_seed100.json'
OUT_PATH = ROOT / 'tex/seed100_tables.tex'

SEED = 100
OURS_TAG = 'n24_k3'            # winner in logs_results/sam_novel2_hyper_best.json

COMBOS = {
    'ovarian': ('OTU', 'OVATUS', 'USOVA'),
    'breast': ('BUS_UC', 'BUSBRA', 'BUSI_WHU'),
}
DOMAIN_TO_COMBO = {d: c for c, ds in COMBOS.items() for d in ds}
DOMAIN_RE = r'(?:BUS_UC|BUSBRA|BUSI_WHU|OVATUS|USOVA|OTU)'

METRICS = ('dice', 'iou', 'precision', 'recall', 'hd95')
LOWER_IS_BETTER = {'hd95'}
HEADER = ('Dice', 'IoU', 'Prec.', 'Rec.', r'HD95$\downarrow$')
SOTA_HEADER = ('Dice$\\uparrow$', 'IoU$\\uparrow$',
               'Prec.$\\uparrow$', 'Rec.$\\uparrow$',
               r'HD95$\downarrow$')

TRAINABLE = (
    ('DeSAM', 'desam'),
    ('SR-SAM', 'sr_sam'),
    ('SAMed', 'sammed'),
    ('SAMUS', 'samus'),
    ('CoSAM', 'cosam'),
    ('MedSA', 'medsa'),
    ('BusSAM', 'bussam'),
    ('TransSAM', 'transsam'),
    ('MASAM', 'masam'),
)
ZERO_SHOT = (
    ('MedSAM', 'medsam'),
    ('SAM-Med2D', 'sammed2d'),
    ('UltraSAM', 'ultrasam'),
)
EXCLUDED_TOKENS = ('dsr_sam', 'sam_novel1')

# Display names used in the LaTeX output only (result names keep the raw key).
DISPLAY_NAME = {'OTU': 'OTU_2D'}

EXPERTS = (8, 16, 24, 32, 40)
TOP_KS = (1, 2, 3, 4, 5)
BASELINE_TAG = 'sam_lora'


def fail(msg: str) -> None:
    raise SystemExit(msg)


def check_no_excluded(names) -> None:
    bad = [n for n in names if any(tok in n for tok in EXCLUDED_TOKENS)]
    if bad:
        fail('Excluded method rows found in the seed-100 data '
             f'(dsr_sam / dsr_sam2 / sam_novel1): {bad[:5]}')


def load_json(path: Path) -> list[dict]:
    if not path.exists():
        fail(f'Missing result file: {path}')
    entries = json.loads(path.read_text())
    if not isinstance(entries, list):
        fail(f'{path} is not a JSON list')
    return entries


def index_by_name(entries) -> dict[str, dict]:
    out = {}
    for entry in entries:
        name = str(entry.get('name', ''))
        if name in out:
            fail(f'Duplicate result row: {name}')
        out[name] = entry
    return out


def metrics_of(row: dict, where: str) -> dict[str, float]:
    res = row.get('results') or {}
    missing = [m for m in METRICS if m not in res]
    if missing:
        fail(f'{where}: missing metric(s) {missing}')
    return {m: float(res[m]) for m in METRICS}


# ---------------------------------------------------------------------------
# data extraction
# ---------------------------------------------------------------------------

def sota_by_pair(by_name: dict[str, dict]) -> dict[tuple[str, str], dict]:
    """{(source, target): {display method: metrics}} for seed 100."""
    out: dict[tuple[str, str], dict[str, dict]] = {}
    domains = COMBOS['ovarian']
    for source in domains:
        for target in domains:
            if target == source:
                continue
            methods = {}
            for display, token in TRAINABLE:
                name = (f'gpu1_vit_b_{token}_s_{source}_t_{target}'
                        f'_best_yolov8x_seed{SEED}')
                row = by_name.get(name)
                if row is None:
                    fail(f'Missing SOTA row: {name}')
                methods[display] = metrics_of(row, name)
            for display, token in ZERO_SHOT:
                name = (f'gpu1_vit_b_{token}_t_{target}_testonly'
                        f'_yolov8x_seed{SEED}')
                row = by_name.get(name)
                if row is None:
                    fail(f'Missing zero-shot row: {name}')
                methods[display] = metrics_of(row, name)
            out[(source, target)] = methods
    return out


def hyper_by_key(entries) -> dict[tuple[str, str, str], dict]:
    """{(tag, source, target): metrics} for the hyper sweep, seed 100."""
    pat = re.compile(
        r'^sam_novel2_seed(?P<seed>\d+)'
        rf'_s_(?P<src>{DOMAIN_RE})_t_(?P<tgt>{DOMAIN_RE})'
        r'_hyper_(?P<tag>sam_lora|n(?P<n>\d+)_k(?P<k>\d+))$')
    out = {}
    for entry in entries:
        name = str(entry.get('name', ''))
        if not name.startswith('sam_novel2_'):
            continue
        m = pat.match(name)
        if not m:
            fail(f'Unparsed sam_novel2 row: {name}')
        if int(m.group('seed')) != SEED:
            fail(f'{name}: seed in the name is not {SEED}')
        key = (m.group('tag'), m.group('src'), m.group('tgt'))
        if key in out:
            fail(f'Duplicate hyper row: {name}')
        out[key] = metrics_of(entry, name)
    return out


# ---------------------------------------------------------------------------
# formatting
# ---------------------------------------------------------------------------

def tex_name(domain: str) -> str:
    r"""Display name with LaTeX-escaped underscores.

    OTU is the OTU-2D dataset, so it is written OTU\_2D; BUS_UC -> BUS\_UC.
    """
    return DISPLAY_NAME.get(domain, domain).replace('_', r'\_')


def best_of(rows, metric: str) -> float:
    pick = min if metric in LOWER_IS_BETTER else max
    return pick(values[metric] for values in rows)


def fmt(values: dict[str, float], best: dict[str, float]) -> list[str]:
    cells = []
    for metric in METRICS:
        body = f'{values[metric]:.2f}'
        if abs(values[metric] - best[metric]) < 5e-3:
            body = f'\\textbf{{{body}}}'
        cells.append(body)
    return cells


def sota_table(source: str, data: dict[tuple[str, str], dict]) -> list[str]:
    """Targets side by side: one 5-metric block per target, arrows in the header."""
    targets = [t for t in COMBOS['ovarian'] if t != source]
    ncol = 1 + len(METRICS) * len(targets)

    lines = [
        r'\begin{table}[t]',
        r'\centering',
        r'\small',
        f'% seed {SEED} | source {source} | SOTA (yolov8x box prompts)',
        r'\caption{Source: \texttt{%s}}' % tex_name(source),
        r'\begin{tabular}{%s}' % ('l' + 'c' * (len(METRICS) * len(targets))),
        r'\toprule',
        ' & ' + ' & '.join(r'\multicolumn{5}{c}{%s}' % tex_name(t)
                           for t in targets) + r' \\',
        ' '.join(r'\cmidrule(lr){%d-%d}'
                 % (2 + len(METRICS) * i, 1 + len(METRICS) * (i + 1))
                 for i in range(len(targets))),
        'Method & ' + ' & '.join(list(SOTA_HEADER) * len(targets)) + r' \\',
        r'\midrule',
    ]

    best = {t: {m: best_of(data[(source, t)].values(), m) for m in METRICS}
            for t in targets}

    # zero-shot models first, then the SAM-based DG methods, then Ours
    for display, _ in ZERO_SHOT + TRAINABLE + (('Ours', None),):
        cells = []
        for t in targets:
            cells.extend(fmt(data[(source, t)][display], best[t]))
        lines.append(f'{display} & ' + ' & '.join(cells) + r' \\')

    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return lines


def hyper_table(source: str, hyper) -> list[str]:
    combo = COMBOS[DOMAIN_TO_COMBO[source]]
    targets = (source,) + tuple(d for d in combo if d != source)
    grid = [(None, None, BASELINE_TAG)] + [
        (n, k, f'n{n}_k{k}') for n in EXPERTS for k in TOP_KS]

    rows = {}
    for n, k, tag in grid:
        rows[(n, k)] = {}
        for target in targets:
            values = hyper.get((tag, source, target))
            if values is None:
                fail(f'Missing hyper row: tag={tag} source={source} '
                     f'target={target}')
            rows[(n, k)][target] = values

    best = {(target, metric): best_of(
                [rows[key][target] for key in rows], metric)
            for target in targets for metric in METRICS}

    lines = [
        r'\begin{table}[t]',
        r'\centering',
        r'\scriptsize',
        r'\setlength{\tabcolsep}{1.5pt}',
        f'% seed {SEED} | source {source} | hyperparameter sweep',
        r'\caption{Source: \texttt{%s}}' % tex_name(source),
        r'\begin{tabular}{llccccccccccccccc}',
        r'\toprule',
        ' & & ' + ' & '.join(
            r'\multicolumn{5}{c}{%s%s}'
            % (tex_name(target), ' (in-domain)' if target == source else '')
            for target in targets) + r' \\',
        ' '.join(r'\cmidrule(lr){%d-%d}' % (3 + 5 * i, 7 + 5 * i)
                 for i in range(len(targets))),
        '$N$ & $k$ & ' + ' & '.join(list(HEADER) * len(targets)) + r' \\',
        r'\midrule',
    ]

    def emit(n, k):
        cells = []
        for target in targets:
            cells.extend(fmt(rows[(n, k)][target],
                             {m: best[(target, m)] for m in METRICS}))
        label = (r'\multicolumn{2}{l}{Baseline (SAM+LoRA)}'
                 if n is None else f'{n} & {k}')
        lines.append(f'{label} & ' + ' & '.join(cells) + r' \\')

    emit(None, None)
    lines.append(r'\midrule')
    previous = None
    for n, k, _ in grid[1:]:
        if previous is not None and n != previous:
            lines.append(r'\addlinespace[2pt]')
        emit(n, k)
        previous = n
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return lines


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

def main() -> None:
    sota_entries = load_json(SOTA_RESULTS)
    by_name = index_by_name(sota_entries)
    check_no_excluded(by_name)

    hyper_entries = load_json(HYPER_RESULTS)
    check_no_excluded(str(e.get('name', '')) for e in hyper_entries)
    hyper = hyper_by_key(hyper_entries)

    sota = sota_by_pair(by_name)
    for source in COMBOS['ovarian']:
        for target in COMBOS['ovarian']:
            if target == source:
                continue
            values = hyper.get((OURS_TAG, source, target))
            if values is None:
                fail(f'Missing Ours row: tag={OURS_TAG} {source}->{target}')
            sota[(source, target)]['Ours'] = values

    doc = [
        r'% ------------------------------------------------------------------',
        r'% GENERATED FILE - do not edit by hand.',
        r'% Regenerate with: python3 tools/make_seed100_tables.py',
        f'% Seed: {SEED} only.',
        r'% Source data (read-only):',
        r'%   logs_results/results.json',
        r'%   logs_results/results_sam_novel2_hyper_seed100.json',
        r'% 3 SOTA tables (ovarian sources) + 6 hyperparameter tables.',
        r'% Requires: booktabs, amsmath.',
        r'% ------------------------------------------------------------------',
        r'\documentclass[10pt,a4paper,landscape]{article}',
        r'\usepackage[T1]{fontenc}',
        r'\usepackage[utf8]{inputenc}',
        r'\usepackage[a4paper,landscape,margin=1cm]{geometry}',
        r'\usepackage{booktabs}',
        r'\usepackage{amsmath}',
        r'\setlength{\parindent}{0pt}',
        r'',
        r'\begin{document}',
        r'',
    ]

    for source in COMBOS['ovarian']:
        doc.extend(sota_table(source, sota))
        doc += [r'\clearpage', '']

    for domains in COMBOS.values():
        for source in domains:
            doc.extend(hyper_table(source, hyper))
            doc += [r'\clearpage', '']

    doc += [r'\end{document}', '']

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text('\n'.join(doc))
    print(f'wrote {OUT_PATH} | {len(COMBOS["ovarian"])} SOTA tables + '
          f'{sum(len(d) for d in COMBOS.values())} hyper tables | seed {SEED}')


if __name__ == '__main__':
    main()
