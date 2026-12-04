"""Validate and plot the 15 final Experiment B runs; ignore smoke runs.

Exports presentation-ready PNG, merged CSV, source manifest and a report.
No GPU or inference is needed to regenerate these figures.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
CONTEXTS = (512, 1024, 2048, 4096, 8192)
SCENARIOS = ('b1', 'b2', 'b3')
MODES = ('eager', 'graph')
TIMERS = ('gpu_event_span', 'wall_sync')
# Match Experiment A's Key / Value palette.
COLORS = {'eager': '#1e567d', 'graph': '#bf6a35'}
LABELS = {'eager': 'Eager', 'graph': 'CUDA Graph'}
TITLES = {'b1': 'Full KV encoding / prefill',
          'b2': 'Past KV decoding / 1-token decode',
          'b3': 'New KV encoding / 64-step decode'}
INFERENCE = {'b1': 'Prefill', 'b2': '1-token decode', 'b3': '64-step decode window'}
CODEC = {'b1': 'Encode full KV', 'b2': 'Restore past KV', 'b3': 'Encode new 64-token KV'}


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def collect(results):
    selected, ignored, rows, manifest = {}, [], [], []
    for run in sorted(results.glob('*exp-b*')):
        meta_path = run / 'benchmark/run_metadata.json'
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        settings = meta['settings']
        if tuple(settings.get(k) for k in ('warmup', 'repeats', 'trials')) != (100, 100, 3):
            ignored.append(run.name)
            continue
        key = settings['scenario'], settings['context']
        if key not in {(s, t) for s in SCENARIOS for t in CONTEXTS}:
            continue
        if not (run / 'COMPLETE').is_file() or not (run / 'benchmark/COMPLETE').is_file():
            raise ValueError(f'Final run is incomplete: {run}')
        if key in selected:
            raise ValueError(f'Duplicate final condition {key}: {selected[key]} and {run}')
        if meta['node'] == 'cs-gpu-01' or '4090' not in meta['gpu']:
            raise ValueError(f'Unexpected GPU/node: {run}')
        if json.loads((run / 'benchmark/graph_status.json').read_text())['failures']:
            raise ValueError(f'Graph failure: {run}')
        summary = read_csv(run / 'benchmark/summary.csv')
        raw = read_csv(run / 'benchmark/latency_samples.csv')
        counts = Counter((r['mode'], r['component'], r['series'], int(r['trial'])) for r in raw)
        expected = {(m, c, timer, trial) for m in MODES for c in ('inference', 'codec', 'layout')
                    for timer in TIMERS for trial in (1, 2, 3)}
        if set(counts) != expected or set(counts.values()) != {100}:
            raise ValueError(f'Incomplete raw samples: {run}')
        groups = defaultdict(list)
        for r in raw:
            if (r['scenario'], int(r['context'])) != key:
                raise ValueError(f'Incorrect raw sample condition: {run}')
            groups[r['mode'], r['component'], r['series']].append(float(r['latency_ms']))
        if len(summary) != 4 or {(r['mode'], r['series']) for r in summary} != {(m, t) for m in MODES for t in TIMERS}:
            raise ValueError(f'Incomplete summary: {run}')
        for r in summary:
            if (r['scenario'], int(r['context'])) != key:
                raise ValueError(f'Incorrect summary condition: {run}')
            for component in ('inference', 'codec', 'layout'):
                v = np.asarray(groups[r['mode'], component, r['series']])
                if not np.all(np.isfinite(v)) or np.any(v < 0):
                    raise ValueError(f'Invalid timings: {run}')
                for field, computed in (('p50', np.median(v)), ('p95', np.percentile(v, 95)), ('mean', v.mean())):
                    if not np.isclose(float(r[f'{component}_{field}']), computed, rtol=1e-9, atol=1e-9):
                        raise ValueError(f'Summary does not match raw samples: {run}, {component}_{field}')
                if int(r[f'{component}_n']) != 300:
                    raise ValueError(f'Incorrect sample count: {run}')
            ratio = float(r['codec_p50']) / float(r['inference_p50'])
            if not np.isclose(float(r['codec_to_inference_ratio']), ratio):
                raise ValueError(f'Incorrect ratio: {run}')
            rows.append(dict(r, source_run=run.name, node=meta['node'], gpu=meta['gpu']))
        selected[key] = run
        manifest.append(dict(run=run.name, scenario=key[0], context=key[1], node=meta['node'],
                             gpu_status=meta['gpu_status'], input_token_sha256=meta['input_token_sha256'],
                             input_files_sha256=meta['input_files_sha256'], source_sha256=meta['source_sha256'],
                             interval_starts=meta['interval_starts']))
    missing = {(s, t) for s in SCENARIOS for t in CONTEXTS} - set(selected)
    if missing:
        raise ValueError(f'Missing final cases: {sorted(missing)}')
    # Each scenario uses the same prompt prefix at a given context and identical fixed intervals.
    for context in CONTEXTS:
        hashes = {r['input_token_sha256'] for r in manifest if r['context'] == context}
        if len(hashes) != 1:
            raise ValueError(f'Different input tokens across scenarios at T={context}')
    if len({tuple(r['interval_starts']) for r in manifest}) != 1:
        raise ValueError('Calibration intervals differ between runs')
    file_hashes = {tuple(sorted(r['input_files_sha256'].items())) for r in manifest}
    if len(file_hashes) != 1:
        raise ValueError('Model config/prompts/calibration hashes differ between runs')
    return sorted(rows, key=lambda r: (r['scenario'], int(r['context']), r['mode'], r['series'])), manifest, ignored


def style():
    # Use the same plain Matplotlib frame, typography and dashed grid as A.
    plt.rcdefaults()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
                         'axes.titlesize': 17, 'axes.titleweight': 'normal',
                         'axes.labelsize': 13, 'figure.facecolor': 'white',
                         'savefig.facecolor': 'white'})


def axis(ax, ylabel):
    ax.set_xscale('log', base=2)
    ax.set_xticks(CONTEXTS, [str(t) for t in CONTEXTS])
    ax.set_xlabel('Context tokens T')
    ax.set_ylabel(ylabel)
    ax.grid(alpha=.25, linestyle='--', zorder=0)
    ax.set_axisbelow(True)
    ax.margins(x=.07)


def finish(fig, output, name, title, timing=None):
    heading = title if timing is None else f'{title}\n({timing})'
    fig.suptitle(heading, x=.5, y=.985, ha='center', fontsize=18)
    fig.subplots_adjust(left=.065, right=.975, top=.78 if timing else .83,
                        bottom=.14 if len(fig.axes)==3 else .10, wspace=.30, hspace=.55)
    fig.savefig(output / f'{name}.png', dpi=240)
    plt.close(fig)


def plot_all(rows, output, timer):
    data = {(r['scenario'], int(r['context']), r['mode']): r for r in rows if r['series'] == timer}
    timing = 'GPU event span' if timer == 'gpu_event_span' else 'Synchronized wall-clock'
    suffix = 'gpu' if timer == 'gpu_event_span' else 'wall'
    def values(s, mode, field):
        return np.array([float(data[s, t, mode][field]) for t in CONTEXTS])
    def lines(ax, s, field, scale=1, bands=False):
        for mode in MODES:
            y = values(s, mode, field)*scale
            ax.plot(CONTEXTS, y, color=COLORS[mode], marker='o' if mode=='eager' else 's',
                    linewidth=2, markersize=5, label=LABELS[mode])
            if bands:
                high = values(s, mode, field.replace('_p50', '_p95'))*scale
                ax.fill_between(CONTEXTS, y, high, color=COLORS[mode], alpha=.12)
        ax.legend(frameon=False, fontsize=10, title='Median; shading to p95' if bands else None, title_fontsize=10)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.7))
    for ax, s in zip(axes, SCENARIOS):
        lines(ax, s, 'codec_to_inference_ratio', 100)
        axis(ax, 'Codec / inference (%)')
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
        ax.set_ylim(0, ax.get_ylim()[1]*1.12)
        ax.set_title(TITLES[s])
        first, last = values(s, 'eager', 'codec_to_inference_ratio')[[0,-1]]*100
        ax.annotate(f'{first:.3f}%', (512, first), xytext=(5, 9), textcoords='offset points', color=COLORS['eager'], fontsize=9)
        ax.annotate(f'{last:.3f}%', (8192, last), xytext=(-5, 9), ha='right', textcoords='offset points', color=COLORS['eager'], fontsize=9)
    finish(fig, output, f'01_cost_ratios_{suffix}', 'KV codec cost relative to inference', timing)

    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    for col, s in enumerate(SCENARIOS):
        for row, component in enumerate(('inference', 'codec')):
            ax = axes[row,col]
            lines(ax, s, f'{component}_p50', bands=True)
            axis(ax, 'Latency (ms)')
            ax.set_ylim(bottom=0)
            ax.set_title((INFERENCE if component=='inference' else CODEC)[s])
    finish(fig, output, f'02_latencies_{suffix}', 'Inference and codec latency', timing)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.7))
    for ax, s in zip(axes, SCENARIOS):
        for component, color, label, marker in (('inference', COLORS['eager'], INFERENCE[s], 'o'),
                                                ('codec', COLORS['graph'], CODEC[s], 's')):
            y=100*(1-values(s,'graph',f'{component}_p50')/values(s,'eager',f'{component}_p50'))
            ax.plot(CONTEXTS, y, color=color, marker=marker, linewidth=2, label=label)
        axis(ax, 'Latency reduction (%)')
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
        ax.axhline(0, color='#94A3B8', linewidth=.8)
        ax.set_ylim(bottom=min(-.5, ax.get_ylim()[0]))
        ax.set_title(INFERENCE[s])
        ax.legend(frameon=False, fontsize=9)
    finish(fig, output, f'03_graph_reduction_{suffix}', 'Effect of CUDA Graph replay', timing)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.7))
    for ax, component, label, factor in zip(axes, ('codec', 'inference', 'layout'),
            ('New-block encode per step', 'Decode per step', 'Input layout copy per step'), (1000/64,1000/64,1000/64)):
        lines(ax, 'b3', component+'_p50', factor)
        axis(ax, 'Amortized time (µs / step)')
        ax.set_title(label)
        ax.set_ylim(bottom=0)
    finish(fig, output, f'04_b3_amortization_{suffix}', 'Amortized cost of a new KV block', timing)


def storage(rows, output):
    data={(r['scenario'],int(r['context'])):r for r in rows if r['mode']=='eager' and r['series']=='gpu_event_span'}
    fig, axes=plt.subplots(1,3,figsize=(18,5.7))
    for ax,s in zip(axes,SCENARIOS):
        raw=np.array([float(data[s,t]['original_kv_bytes'])/2**20 for t in CONTEXTS])
        compact=np.array([float(data[s,t]['stored_kv_bytes'])/2**20 for t in CONTEXTS])
        for vals,color,label,marker in ((raw,COLORS['eager'],'Original BF16','o'),(compact,COLORS['graph'],'Compressed format','s')):
            ax.plot(CONTEXTS,vals,color=color,label=label,marker=marker,linewidth=2)
        axis(ax,'KV storage (MiB)')
        ax.set_ylim(bottom=0)
        ax.set_title({'b1':'Prefill KV', 'b2':'Past KV', 'b3':'New 64-token KV'}[s])
        ax.legend(frameon=False,fontsize=9)
        saving=100*float(data[s,8192]['kv_saving'])
        ax.text(.98,.08,f'{saving:.2f}% saved at T=8192',transform=ax.transAxes,ha='right',color=COLORS['graph'],fontsize=10)
    finish(fig,output,'05_storage','KV format storage saving')


def report(rows, manifest, ignored, output):
    data={(r['scenario'],int(r['context']),r['mode'],r['series']):r for r in rows}
    text=['# 실험 B 최종 결과', '', '최종 실험 15개 모두 COMPLETE와 graph 성공을 확인했습니다. 각 항목에 warm-up 100회, 측정 100회 × 3 trial을 적용했습니다. 54,000개의 원시 표본에서 median·p95·mean을 재계산하여 요약 CSV와 일치하는지 검사했습니다.', '',
          '## 발표용 그래프', '',
          'GPU event span을 기본 결과로 사용하고, wall-clock 그림은 별도 비교 자료로 제공합니다. 두 타이머를 합산하거나 혼합하지 않습니다. 모든 그림은 PNG(240 dpi)로 저장했습니다.', '']
    figures=[('01_cost_ratios_gpu','추론 대비 codec 시간 비율'),('02_latencies_gpu','추론·codec 절대 시간과 p95'),
             ('03_graph_reduction_gpu','CUDA Graph에 따른 지연 감소율'),('04_b3_amortization_gpu','신규 64토큰 블록의 step당 상각 비용'),('05_storage','포맷 저장량 절감')]
    for name,label in figures:
        text += [f'### {label}', '', f'![{label}]({name}.png)', '', f'[PNG]({name}.png)', '']
    text += ['## 숫자 요약 — GPU event span median', '',
             '| 실험 | T | eager 추론 ms | eager codec ms | eager 비율 | graph 추론 ms | graph codec ms | graph 비율 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in SCENARIOS:
        for t in CONTEXTS:
            a,b=(data[s,t,m,'gpu_event_span'] for m in MODES)
            text.append(f"| {s.upper()} | {t} | {float(a['inference_p50']):.3f} | {float(a['codec_p50']):.3f} | {float(a['codec_to_inference_ratio'])*100:.3f}% | {float(b['inference_p50']):.3f} | {float(b['codec_p50']):.3f} | {float(b['codec_to_inference_ratio'])*100:.3f}% |")
    b1_start, b1_end = [100*float(data['b1',t,'eager','gpu_event_span']['codec_to_inference_ratio']) for t in (512,8192)]
    b2_start, b2_end = [100*float(data['b2',t,'eager','gpu_event_span']['codec_to_inference_ratio']) for t in (512,8192)]
    new_codec = {m:[float(data['b3',t,m,'gpu_event_span']['codec_p50']) for t in CONTEXTS] for m in MODES}
    savings = [100*float(r['kv_saving']) for r in rows]
    text += ['', '## 해석과 범위', '',
             f'- B-1: eager 압축/prefill 비율은 T=512에서 {b1_start:.3f}%, T=8192에서 {b1_end:.3f}%입니다. Prefill 시간이 압축 시간보다 빠르게 증가합니다.',
             f'- B-2: eager 복원/1-step decode 비율은 {b2_start:.3f}%에서 {b2_end:.3f}%로 증가합니다. 긴 과거 KV를 반복 복원하는 정책에서 이 비용을 고려해야 합니다.',
             f"- B-3: 8 MiB의 신규 KV 압축은 eager {min(new_codec['eager']):.2f}~{max(new_codec['eager']):.2f} ms, graph {min(new_codec['graph']):.2f}~{max(new_codec['graph']):.2f} ms입니다. 64로 나눈 평균 step당 비용은 eager {min(new_codec['eager'])*1000/64:.1f}~{max(new_codec['eager'])*1000/64:.1f} µs, graph {min(new_codec['graph'])*1000/64:.1f}~{max(new_codec['graph'])*1000/64:.1f} µs입니다. 이는 1토큰을 즉시 압축한 측정이 아닙니다.",
             f'- 실제 압축 포맷 저장량은 {min(savings):.2f}~{max(savings):.2f}% 감소합니다. Encoder의 최대 용량 버퍼와 workspace는 이 저장량에 포함하지 않으며, 실제 peak GPU 메모리 절감을 입증하는 지표가 아닙니다.',
             '- 비율은 codec median / inference median입니다. Layout 복사 비용은 별도이며, codec을 모델에 통합했을 때의 slowdown·overlap·메모리 이득은 측정하지 않았습니다.',
             '- p95 음영은 latency 분포의 상위 꼬리이며 신뢰구간이 아닙니다. Graph의 이득도 CPU launch 비용만을 정확히 분리한 값은 아닙니다.',
             '- B-1/B-2는 node38, B-3는 node38/node40/node36에서 수행했습니다. 모두 RTX 4090이지만 B-3의 작은 context 간 시간 차이를 context 효과만으로 단정하지 않습니다.', '',
             '## 실행별 출처', '', '| 실험 | T | 노드 | 결과 폴더 |', '|---|---:|---|---|']
    for r in sorted(manifest,key=lambda r:(r['scenario'],r['context'])):
        text.append(f"| {r['scenario'].upper()} | {r['context']} | {r['node']} | [{r['run']}](../{r['run']}/benchmark/report.md) |")
    text += ['', f'소규모 검증 결과 {len(ignored)}개는 제외했습니다. 출처·hash는 manifest.json, 전체 수치는 combined_summary.csv를 참고하세요.', '',
             '## 재생성 명령', '', '```bash', 'cd /home/hybyun0207/aso-internship/kv-lossless-bench', '.venv/bin/python src/plot_experiment_b.py', '```', '']
    (output/'report.md').write_text('\n'.join(text))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=ROOT/'results')
    p.add_argument('--output',type=Path,default=ROOT/'results/experiment-b-figures')
    args=p.parse_args()
    rows,manifest,ignored=collect(args.results)
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'combined_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (args.output/'manifest.json').write_text(json.dumps(dict(runs=manifest,ignored_smoke_runs=ignored,
                   raw_samples_validated=54000,ratio_definition='median(codec)/median(inference)'),indent=2)+'\n')
    style()
    for timer in TIMERS:
        plot_all(rows,args.output,timer)
    storage(rows,args.output)
    report(rows,manifest,ignored,args.output)
    print(f'Validated 15 final runs, 54,000 raw samples; ignored {len(ignored)} smoke runs.')
    print(f'Wrote 9 figures in PNG, report and merged CSV to {args.output}')


if __name__=='__main__':
    main()
