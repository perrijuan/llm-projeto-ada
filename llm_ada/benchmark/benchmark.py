#!/usr/bin/env python3
"""Measure train/eval phases and render both training and legacy generation JSON.

Example (synchronize is optional; use torch.cuda.synchronize on CUDA):
    with Benchmark('train', 'bench/train.json') as bench:
        with bench.phase('load_data'):
            batch = next(iterator)
        with bench.step(samples=len(batch)):
            with bench.phase('forward'):
                loss = model(batch)
            with bench.phase('backward'):
                loss.backward()
            with bench.phase('optimizer'):
                optimizer.step()

CLI: python -m llm_ada.benchmark.benchmark BENCH_DIR [OUT.txt] [--plots]
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from typing import Callable, Iterator


def stats(values: list[float]) -> dict:
    ordered = sorted(values)
    if not ordered:
        return dict(count=0, total_ms=0.0, mean_ms=None, p95_ms=None, min_ms=None, max_ms=None)
    # Linear interpolation, including small batches (no NumPy dependency).
    rank = (len(ordered) - 1) * 0.95
    lo, hi = math.floor(rank), math.ceil(rank)
    return dict(count=len(values), total_ms=sum(values), mean_ms=sum(values) / len(values),
                p95_ms=ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo),
                min_ms=ordered[0], max_ms=ordered[-1])


def peak_rss_bytes() -> int | None:
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak if sys.platform == 'darwin' else peak * 1024)
    except (ImportError, AttributeError):
        return None


class Benchmark:
    """One train/eval run. Timings include warmup unless explicitly done beforehand.

    phase() and step() support nesting. Phase totals are inclusive and must not
    be summed as a wall-clock total. synchronize() runs at timing boundaries;
    on asynchronous devices it improves attribution but adds synchronization cost.
    RSS is the process lifetime high-water mark, not this run's allocation.
    Failed runs are saved with status='failed' and the exception is propagated.
    """

    def __init__(self, mode: str, output: str | Path, *, name: str | None = None,
                 synchronize: Callable[[], None] | None = None, metadata: dict | None = None):
        if mode not in ('train', 'eval'):
            raise ValueError("mode must be 'train' or 'eval'")
        self.mode, self.output = mode, Path(output)
        self.name = name or self.output.stem
        self.synchronize = synchronize or (lambda: None)
        self.metadata = metadata or {}
        self.phases: dict[str, list[float]] = {}
        self.steps: list[dict] = []
        self._running = False
        self._used = False
        self._in_step = False

    def __enter__(self) -> Benchmark:
        if self._used:
            raise RuntimeError('Create a new Benchmark for each run')
        self.synchronize()
        self.started_at = datetime.now(timezone.utc).isoformat()
        self._start = perf_counter()
        self._running = self._used = True
        return self

    def _check(self) -> None:
        if not self._running:
            raise RuntimeError('Use timers inside with Benchmark(...)')

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        self._check()
        self.synchronize()
        start = perf_counter()
        try:
            yield
        finally:
            self.synchronize()
            self.phases.setdefault(name, []).append((perf_counter() - start) * 1000)

    @contextmanager
    def step(self, *, samples: int = 0, tokens: int = 0) -> Iterator[None]:
        self._check()
        if self._in_step:
            raise RuntimeError('Steps cannot be nested')
        if any(type(v) is not int or v < 0 for v in (samples, tokens)):
            raise ValueError('samples and tokens must be nonnegative integers')
        self.synchronize()
        start = perf_counter()
        self._in_step = True
        try:
            yield
        except BaseException:
            raise
        else:
            self.synchronize()
            self.steps.append(dict(index=len(self.steps) + 1,
                                   latency_ms=(perf_counter() - start) * 1000,
                                   samples=samples, tokens=tokens))
        finally:
            self._in_step = False

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self.synchronize()
        elapsed = perf_counter() - self._start
        self._running = False
        samples = sum(s['samples'] for s in self.steps)
        tokens = sum(s['tokens'] for s in self.steps)
        data = dict(schema_version=1, mode=self.mode, run_label=self.name,
                    started_at=self.started_at, status='failed' if exc_type else 'completed',
                    error=str(exc) if exc_type else None, metadata=self.metadata,
                    timing=dict(total_ms=elapsed * 1000,
                                steps=stats([s['latency_ms'] for s in self.steps]),
                                phases={k: stats(v) for k, v in self.phases.items()}),
                    throughput=dict(completed_steps=len(self.steps), samples=samples, tokens=tokens,
                                    steps_per_sec=len(self.steps) / elapsed if elapsed else None,
                                    samples_per_sec=samples / elapsed if elapsed and samples else None,
                                    tokens_per_sec=tokens / elapsed if elapsed and tokens else None),
                    memory=dict(peak_rss_bytes=peak_rss_bytes(), scope='process_lifetime'),
                    steps=self.steps, phase_samples_ms=self.phases)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        return False


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def load_runs(directory: Path) -> list[dict]:
    runs = []
    for path in sorted(directory.rglob('*.json')):
        d = load(path)
        if not isinstance(d, dict):
            continue
        if ('timing' in d and d.get('mode') in ('train', 'eval')) or all(
                k in d for k in ('prefill', 'decode', 'end_to_end', 'generation', 'input', 'memory')):
            runs.append({**d, '_stem': path.relative_to(directory).with_suffix('').as_posix()})
    return runs


def fmt(value, digits: int = 2) -> str:
    return 'n/a' if value is None else f'{value:.{digits}f}'


def render_run(name: str, d: dict) -> str:
    lines = ['\n' + '=' * 72, name, '=' * 72]
    if 'timing' in d:
        t, rates = d['timing'], d['throughput']
        lines += [f"mode: {d['mode']} | status: {d['status']}",
                  f"total_ms: {fmt(t['total_ms'])}",
                  f"completed_steps: {rates['completed_steps']}",
                  f"step mean_ms: {fmt(t['steps']['mean_ms'])} | p95_ms: {fmt(t['steps']['p95_ms'])}"]
        for key in ('steps_per_sec', 'samples_per_sec', 'tokens_per_sec'):
            lines.append(f'{key}: {fmt(rates.get(key))}')
        lines += ['', '[PHASES — inclusive; nested times overlap]',
                  f"{'phase':<24} {'count':>7} {'total ms':>12} {'mean ms':>12} {'p95 ms':>12}"]
        for key, s in sorted(t['phases'].items(), key=lambda item: item[1]['total_ms'], reverse=True):
            lines.append(f"{key:<24} {s['count']:7d} {fmt(s['total_ms']):>12} {fmt(s['mean_ms']):>12} {fmt(s['p95_ms']):>12}")
        lines.append(f"peak_rss_bytes (process lifetime): {d['memory'].get('peak_rss_bytes')}")
        if d.get('error'):
            lines.append(f"error: {d['error']}")
    else:
        io, gen = d.get('io') or {}, d['generation']
        strategy = (f"sampling T={gen['temperature']} top_p={gen.get('top_p')} "
                    f"top_k={gen.get('top_k')} seed={gen.get('seed')}"
                    if gen.get('temperature', 0) > 0 else 'greedy')
        lines += ['[I/O]', f"  prompt: {io.get('prompt_text', '(missing)')}",
                  f"  completion: {io.get('completion_text', '(missing)')}"]
        if io.get('generated_suffix_text') is not None:
            lines.append(f"  suffix only: {io['generated_suffix_text']!r}")
        lines += ['', '[GENERATION]', f'  {strategy}',
                  f"  repetition_penalty: {gen.get('repetition_penalty', 'n/a')}", '', '[METRICS]']
        for label, value in [('prefill_ms', d['prefill'].get('latency_ms')),
                             ('decode_mean_ms', d['decode'].get('mean_ms')),
                             ('decode_p95_ms', d['decode'].get('p95_ms')),
                             ('ttft_ms', d['end_to_end'].get('ttft_ms')),
                             ('overall_tok/s', d['end_to_end'].get('overall_tokens_per_sec'))]:
            lines.append(f'  {label}: {fmt(value)}')
        lines += [f"  peak_rss_bytes: {d['memory'].get('peak_rss_bytes')}",
                  f"  prompt_tokens: {d['input'].get('prompt_tokens')}",
                  f"  generated_tokens: {d['input'].get('generated_tokens')}"]
    return '\n'.join(lines) + '\n'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bench_dir', type=Path)
    parser.add_argument('output', nargs='?', type=Path)
    parser.add_argument('--plots', action='store_true')
    args = parser.parse_args()
    if not args.bench_dir.is_dir():
        parser.error(f'Directory does not exist: {args.bench_dir}')
    runs = load_runs(args.bench_dir)
    if not runs:
        parser.error(f'No benchmark JSON found in {args.bench_dir}')
    body = ''.join(render_run(d['_stem'], d) for d in runs)
    output = args.output or args.bench_dir / 'report.txt'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(body, encoding='utf-8')
    print(body)
    print(f'Wrote {output}')
    if args.plots:
        from llm_ada.benchmark.benchmark_plots import save_pngs
        for path in save_pngs(runs, args.bench_dir / 'assets').values():
            print(args.bench_dir / path)



def cuda_synchronize() -> None:
    """Use torch only if already imported, preserving Unsloth import order."""
    torch = sys.modules.get('torch')
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def instrument_trainer(trainer, bench: Benchmark) -> None:
    """Time existing Trainer methods, preserving their results and exceptions.

    A step is one training_step call (a microbatch, not an optimizer update).
    Forward/backward remain combined: Unsloth owns the internal training loop.
    Evaluation/checkpoint phases also cover calls made automatically by Trainer.
    """
    from functools import wraps

    def wrap(method_name, phase_name, count_step=False):
        original = getattr(trainer, method_name)

        @wraps(original)
        def measured(*args, **kwargs):
            from contextlib import nullcontext
            with bench.step() if count_step else nullcontext():
                with bench.phase(phase_name):
                    return original(*args, **kwargs)
        setattr(trainer, method_name, measured)

    wrap('training_step', 'train_forward_backward', count_step=True)
    wrap('prediction_step', 'eval_forward')
    wrap('evaluate', 'trainer_evaluation')
    wrap('_save_checkpoint', 'checkpoint_saving')


@contextmanager
def benchmark_run(mode: str, output_dir: str | Path, *, metadata: dict | None = None):
    """Create a unique run directory and write JSON, report and optional PNGs."""
    import uuid
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    directory = Path(output_dir) / 'benchmarks' / f'{mode}_{stamp}_{uuid.uuid4().hex[:8]}'
    bench = Benchmark(mode, directory / f'{mode}.json', name=f'{mode}_{stamp}', synchronize=cuda_synchronize,
                      metadata=metadata)
    try:
        with bench:
            yield bench
    finally:
        # Reporting must not hide a training exception or fail a completed train.
        if bench.output.is_file():
            try:
                data = load(bench.output)
                report = render_run(bench.name, data)
                (directory / 'report.txt').write_text(report, encoding='utf-8')
                print(report)
                print(f'Benchmark salvo em {directory}')
                try:
                    from llm_ada.benchmark.benchmark_plots import save_pngs
                except ImportError:
                    print('Gráficos indisponíveis: instale matplotlib e execute benchmark_plots.py.',
                          file=sys.stderr)
                else:
                    save_pngs([data], directory / 'assets')
            except Exception as error:
                print(f'Falha ao gerar relatório/gráficos do benchmark: {error}', file=sys.stderr)


if __name__ == '__main__':
    main()
