"""Run the verified reproduction levels of this release and write a report.

Level 1 always; level 2 when --bundle points at direct-states-and-operators.tar.
Also parses every released Python source (syntax only; nothing is imported).
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parent


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(*args):
    result = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, (args, result.stdout[-2000:], result.stderr[-2000:])
    return result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ''


def close(a, b, path=''):
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), path
        return sum(close(a[k], b[k], f'{path}/{k}') for k in a)
    if isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        return sum(close(x, y, f'{path}[{i}]') for i, (x, y) in enumerate(zip(a, b)))
    if isinstance(a, float) or isinstance(b, float):
        assert abs(a - b) <= 1e-12 + 1e-10 * abs(b), (path, a, b)
        return 1
    assert a == b, (path, a, b)
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if os.uname().nodename.startswith('gadi-'):
        assert os.environ.get('PBS_JOBID'), 'run under PBS on Gadi'
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(release=json.loads((ROOT / 'RELEASE_STATUS.json').read_text())['release'],
                  inventory_sha256=sha(ROOT / 'FILE_SHA256.json'))
    report['inventory'] = run('reproduce.py', '--verify-only')
    report['level_1'] = json.loads(run('reproduce.py', '--plots', '--output', args.output / 'level1'))
    run('scripts/plot_annuli.py', '--results', ROOT / 'results/radial/annular_comparison.json',
        '--output', args.output / 'level1')
    assert sha(args.output / 'level1/annuli.png') == sha(ROOT / 'paper/figs/annuli.png'), 'annuli.png'
    report['level_1_annular_figure_PNG_byte_identical'] = True
    sources = sorted(p for p in ROOT.rglob('*.py') if '.git' not in p.parts)
    for path in sources:
        ast.parse(path.read_text(), filename=str(path))
    report['python_sources_parsed'] = len(sources)
    if args.bundle:
        catalogue = json.loads((ROOT / 'DATA_CATALOGUE.json').read_text())['bundles'][0]
        assert sha(args.bundle) == catalogue['sha256'], 'bundle hash differs from DATA_CATALOGUE.json'
        with tarfile.open(args.bundle) as archive:
            members = archive.getmembers()
            for member in members:
                # Plain relative files and directories only (Python 3.11.0 has no extraction filter).
                assert (member.isfile() or member.isdir()) and not member.name.startswith(('/', '..')) \
                    and '..' not in Path(member.name).parts, member.name
            archive.extractall(args.output / 'bundle', members=members)
        workflow = next((args.output / 'bundle').rglob('sigmaNT_fullparent_20261124')).parent
        manifest = args.bundle.with_name('PAYLOAD_MANIFEST.json')
        if manifest.exists():
            payload = json.loads(manifest.read_text())
            base = workflow.parent
            for name, record in payload.items():
                assert sha(base / name) == record['sha256'], name
            report['bundle_payload_files_verified'] = len(payload)
        run('independent_replay.py', '--workflow', workflow, '--results', ROOT / 'results',
            '--report', args.output / 'cached_report.json')
        cached = json.loads((args.output / 'cached_report.json').read_text())
        assert cached['passed']
        report['level_2_independent_replay'] = cached
        run('scripts/submission_diagnostics.py', '--workflow', workflow, '--results', ROOT / 'results',
            '--output', args.output / 'submission_diagnostics.json')
        new = json.loads((args.output / 'submission_diagnostics.json').read_text())
        old = json.loads((ROOT / 'results/diagnostics/submission_diagnostics.json').read_text())
        compared = sum(close(new[k], old[k], k) for k in
                       ('inputs_sha256', 'A_failure_by_density', 'B_isotope_inputs', 'C_observational_replay'))
        report['level_2_submission_diagnostics'] = dict(passed=True, values_compared=compared)
    if args.bundle:
        run('scripts/radial_annuli.py', '--workflow', workflow, '--results', ROOT / 'results',
            '--output', args.output / 'annular_comparison.json')
        new = json.loads((args.output / 'annular_comparison.json').read_text())
        old = json.loads((ROOT / 'results/radial/annular_comparison.json').read_text())
        compared = sum(close(new[k], old[k], k) for k in
                       ('pixel_counts_nested', 'observed', 'observed_contrast_4_6_minus_0p5_2', 'model'))
        report['level_2_annular_comparison'] = dict(passed=True, values_compared=compared)
    if args.bundle:
        run('scripts/joint_noise.py', '--workflow', workflow, '--results', ROOT / 'results',
            '--output', args.output / 'joint_noise.json')
        new = json.loads((args.output / 'joint_noise.json').read_text())
        old = json.loads((ROOT / 'results/radial/joint_noise.json').read_text())
        report['level_2_joint_annular_noise'] = dict(passed=True, values_compared=close(new['rows'], old['rows'], 'rows'))
        run('scripts/luminosity_concentration.py', '--workflow', workflow, '--output', args.output / 'luminosity_concentration.json')
        new = json.loads((args.output / 'luminosity_concentration.json').read_text())
        old = json.loads((ROOT / 'results/diagnostics/luminosity_concentration.json').read_text())
        report['level_2_luminosity_concentration'] = dict(passed=True, values_compared=close(new['rows'], old['rows'], 'rows'))
        run('scripts/variants_common.py', '--workflow', workflow, '--results', ROOT / 'results',
            '--output', args.output / 'common_domain.json')
        new = json.loads((args.output / 'common_domain.json').read_text())
        old = json.loads((ROOT / 'results/variants/common_domain.json').read_text())
        compared = sum(close(new[k], old[k], k) for k in
                       ('common_draws', 'attempted_draws', 'per_variant_qualified', 'annuli_and_apertures',
                        'contrast_4_6_minus_0p5_2', 'known_fiducial_light_domain_loss'))
        report['level_2_sensitivity_probes'] = dict(passed=True, values_compared=compared)
        report['verification_scope'] = dict(
            carried_over_from_r2_and_rerun_here=['inventory', 'level_1', 'level_1_annular_figure_PNG_byte_identical',
                                                 'level_2_independent_replay', 'level_2_submission_diagnostics',
                                                 'level_2_annular_comparison'],
            new_in_this_release=['level_2_joint_annular_noise', 'level_2_sensitivity_probes', 'level_2_luminosity_concentration'],
            not_verified=['chemical solutions (reference and probes) on an independent system',
                          'observational reduction from the public cubes on an independent system'])
    report['levels_3_and_4'] = 'not executed: source provided, portable rerun not verified'
    report['physical_accuracy_claim'] = False
    (args.output / 'verify_report.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: report[k] for k in report if k.startswith('level') or k == 'inventory'})[:600])


if __name__ == '__main__':
    main()
