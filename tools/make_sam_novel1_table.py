#!/usr/bin/env python3
"""Build the SAM-novel1 Tier-1 ablation LaTeX table.

Reads the three per-seed ablation result files produced by
``DG/sam_novel1/main_a.py``:

    logs_results/results_sam_novel1_r18_r16_x16_ablation_seed<seed>.json

and writes:

    tex/ablation_sam_novel1_r18_r16_x16.tex

Every entry is looked up by its exact result name (no fuzzy matching). Values
are mean +/- sample std (ddof=1) over seeds 42, 0, 100. The best mean per
metric per panel is bold (HD95: lowest is best).

Usage (from y_DG/):
    python3 tools/make_sam_novel1_table.py
"""
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEEDS = (42, 0, 100)
RESULTS_DIR = ROOT / 'logs_results'
RESULT_FILES = {
    seed: RESULTS_DIR / f'results_sam_novel1_r18_r16_x16_ablation_seed{seed}.json'
    for seed in SEEDS
}
TEX_DIR = ROOT / 'tex'
TEX_PATH = TEX_DIR / 'ablation_sam_novel1_r18_r16_x16.tex'
TEX_DIR.mkdir(parents=True, exist_ok=True)

# Display order: full model first, then one-factor removals, then the two
# lower-capacity baselines.
# Columns: CNN, CAM, LFM, CSFM-V, CSFM-C, Gate.
VARIANTS = (
    ('A3_full', 'A3 Full', (True, True, True, True, True, True)),
    ('A3_no_gate', 'A3 no gate', (True, True, True, True, True, False)),
    ('A3_cam_no_csfm_v', 'A3 no CSFM-V', (True, True, True, False, True, True)),
    ('A3_cam_no_csfm_c', 'A3 no CSFM-C', (True, True, True, True, False, True)),
    ('A3_cam_no_csfm', 'A3 no CSFM V+C', (True, True, True, False, False, True)),
    ('A2_cam', 'A2 no LFM', (True, True, False, True, True, True)),
    ('A0_sam_lora', 'A0 SAM+LoRA', (False, False, False, False, False, False)),
)
METRICS = ('dice', 'iou', 'precision', 'recall', 'hd95')
SOURCES = ('OTU', 'OVATUS', 'USOVA')
# In-domain first, then the two held-out targets.
PANELS_FOR = {
    'OTU': ('OTU', 'OVATUS', 'USOVA'),
    'OVATUS': ('OVATUS', 'OTU', 'USOVA'),
    'USOVA': ('USOVA', 'OTU', 'OVATUS'),
}

NAME_RE = re.compile(
    r'^(?:gpu\d+|cpu)_vit_b_sam_novel1_r18_r16_x16_ablation_'
    r'(?P<tag>.+?)_s_(?P<source>OTU|OVATUS|USOVA)_t_'
    r'(?P<target>OTU|OVATUS|USOVA)_best_seed(?P<seed>\d+)$'
)


def load_seed(seed):
    """Return {(tag, source, target): results} for one seed."""
    path = RESULT_FILES[seed]
    if not path.is_file():
        raise SystemExit(f'Missing results file: {path}')
    rows = json.loads(path.read_text())
    runs = {}
    for entry in rows:
        name = str(entry.get('name', ''))
        m = NAME_RE.match(name)
        if not m:
            raise SystemExit(f'Unrecognised result name in {path.name}: {name}')
        if int(m.group('seed')) != seed:
            raise SystemExit(
                f'{path.name}: entry has seed {m.group("seed")}, expected {seed}: {name}'
            )
        key = (m.group('tag'), m.group('source'), m.group('target'))
        if key in runs:
            raise SystemExit(f'{path.name}: duplicate entry {key}')
        runs[key] = entry['results']
    return runs


def validate(all_runs):
    """Fail unless every variant/source/target/seed combination exists."""
    expected = {
        (tag, source, target)
        for tag, *_ in VARIANTS
        for source in SOURCES
        for target in PANELS_FOR[source]
    }
    for seed in SEEDS:
        missing = sorted(expected - set(all_runs[seed]))
        extra = sorted(set(all_runs[seed]) - expected)
        if missing or extra:
            raise SystemExit(
                f'Seed {seed} mismatch\n  missing: {missing}\n  extra: {extra}'
            )
        for key, results in all_runs[seed].items():
            missing_metrics = [m for m in METRICS if m not in results]
            if missing_metrics:
                raise SystemExit(f'Seed {seed} {key}: missing {missing_metrics}')


def stats_for(all_runs, tag, source, target):
    return {
        metric: (
            statistics.mean(all_runs[s][(tag, source, target)][metric]
                            for s in SEEDS),
            statistics.stdev(all_runs[s][(tag, source, target)][metric]
                             for s in SEEDS),
        )
        for metric in METRICS
    }


def fmt_cell(mean, std, bold):
    cell = f'{mean:.2f} $\\pm$ {std:.2f}'
    return f'\\textbf{{{cell}}}' if bold else cell


def fmt_flag(value):
    return r'$\checkmark$' if value else r'$\times$'


def build_table(all_runs):
    lines = [
        r'\documentclass[10pt]{article}',
        r'\usepackage[a4paper,margin=1in]{geometry}',
        r'\usepackage[T1]{fontenc}',
        r'\usepackage[utf8]{inputenc}',
        r'\usepackage{lmodern}',
        r'\usepackage{booktabs}',
        r'\usepackage{longtable}',
        r'\usepackage{amsmath}',
        r'\usepackage{amssymb}',
        r'\usepackage{array}',
        r'\setlength{\LTcapwidth}{\textwidth}',
        r'',
        r'\begin{document}',
        r'',
        r'{\scriptsize',
        r'\setlength{\tabcolsep}{2pt}',
        r'\begin{longtable}{lcccccc rrrrr}',
        (r'\caption{SAM-novel1 Tier-1 ablation with manual (ground-truth) box '
         r'prompts from \texttt{box\_coords.json}. Backbone: SAM ViT-B with '
         r'LoRA rank 16; CNN branch: ImageNet1k ResNet18; decoder: MA-SAM-style '
         r'progressive upsampling to $256\times256$; 5 training epochs. Values '
         r'are mean $\pm$ sample std over seeds 42, 0, 100. Panels where source '
         r'$=$ target are \textit{in-domain}; the others are out-of-domain. '
         r'$\checkmark$/$\times$ denote enabled/disabled switches. The A1 '
         r'(CNN without CAM) variant is intentionally omitted. Best mean per '
         r'metric per panel is \textbf{bold} (HD95: lower is better).}'),
        r'\label{tab:ablation_sam_novel1_r18_r16_x16}\\',
        r'\toprule',
        r'& \multicolumn{6}{c}{Configuration} & \multicolumn{5}{c}{Metrics} \\',
        r'\cmidrule(lr){2-7}\cmidrule(lr){8-12}',
        r'Variant & CNN & CAM & LFM & CSFM-V & CSFM-C & Gate & '
        r'Dice & IoU & Prec. & Rec. & HD95$\downarrow$ \\',
        r'\midrule',
        r'\endfirsthead',
        r'\toprule',
        r'Variant & CNN & CAM & LFM & CSFM-V & CSFM-C & Gate & '
        r'Dice & IoU & Prec. & Rec. & HD95$\downarrow$ \\',
        r'\midrule',
        r'\endhead',
        r'\endfoot',
        r'\bottomrule',
        r'\endlastfoot',
    ]

    for source in SOURCES:
        for target in PANELS_FOR[source]:
            stats = {
                tag: stats_for(all_runs, tag, source, target)
                for tag, *_ in VARIANTS
            }
            best = {
                metric: (min if metric == 'hd95' else max)(
                    stats[tag][metric][0] for tag, *_ in VARIANTS
                )
                for metric in METRICS
            }

            panel = f'Source: {source} $\\rightarrow$ Target: {target}'
            if target == source:
                panel += ' (in-domain)'
            lines.append(r'\midrule')
            lines.append(r'\multicolumn{12}{l}{\textit{%s}} \\' % panel)
            lines.append(r'\midrule')
            for tag, label, flags in VARIANTS:
                cells = [
                    fmt_cell(
                        stats[tag][metric][0],
                        stats[tag][metric][1],
                        abs(stats[tag][metric][0] - best[metric]) < 1e-9,
                    )
                    for metric in METRICS
                ]
                lines.append(' & '.join(
                    [label, *(fmt_flag(f) for f in flags), *cells]
                ) + r' \\')
            lines.append(r'\addlinespace[4pt]')

    lines.extend([
        r'\end{longtable}',
        r'}',
        r'',
        r'\end{document}',
        r'',
    ])
    return '\n'.join(lines)


def main():
    all_runs = {seed: load_seed(seed) for seed in SEEDS}
    validate(all_runs)
    TEX_PATH.write_text(build_table(all_runs), encoding='utf-8')
    print(f'Wrote {TEX_PATH}')


if __name__ == '__main__':
    main()
