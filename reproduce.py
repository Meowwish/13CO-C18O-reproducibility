"""Verify and replay the current manuscript's small tables and figures."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--plots', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    inventory = json.loads((ROOT/'FILE_SHA256.json').read_text())
    for name, digest in inventory.items():
        assert sha(ROOT/name) == digest, name
    if args.verify_only:
        print('Verified', len(inventory), 'candidate files.')
        return
    assert args.output is not None, 'Specify a fresh output directory with --output'
    if args.plots and os.uname().nodename.startswith('gadi-'):
        assert os.environ.get('PBS_JOBID'), 'Plot in PBS on Gadi'
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'figs').mkdir()
    sys.path.insert(0, str(ROOT/'scripts'))
    spec = importlib.util.spec_from_file_location('paper_analysis', ROOT/'scripts/analysis.py')
    analysis = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analysis)
    analysis.ROOT = args.output.resolve()
    native, model = ROOT/'results/native', ROOT/'results/model'
    def load(path):
        return json.loads(path.read_text())
    profiles = load(native/'profiles.json')['rows']
    controls = load(native/'controls.json')['rows']
    slopes = load(native/'radial_covariance_and_shapes.json')['outer_slopes']
    sfr = load(native/'SFR_controls.json')['rows']
    observed = analysis.aligned_observations()
    models = load(model/'model_three_line_profiles.json')['rows']
    analysis.manuscript_numbers(profiles, controls, slopes, sfr, observed, models)
    for name in ('numbers.tex', 'global_table.tex', 'disk_table.tex'):
        assert sha(args.output/name) == sha(ROOT/'paper'/name), name
    figures = 0
    if args.plots:
        analysis.plot_reference(profiles, sfr)
        import disk_publication
        disk_publication.ROOT = args.output/'figs'
        disk_publication.draw(observed, models)
        for extension in ('png', 'pdf'):
            (args.output/'figs'/f'disk_inner_boundary.{extension}').rename(args.output/'figs'/f'disk.{extension}')
        for name in ('radial', 'chain', 'sfr', 'disk'):
            assert sha(args.output/'figs'/f'{name}.png') == sha(ROOT/'paper/figs'/f'{name}.png'), name
            figures += 1
    result = dict(passed=True, files_verified=len(inventory), tables_byte_identical=3,
        PNGs_byte_identical=figures, current_velocity_aligned_observations=True,
        independent_chemistry_recomputed=False, physical_accuracy_claim=False)
    (args.output/'replay_report.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
