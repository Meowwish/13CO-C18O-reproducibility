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
    parser.add_argument('--empire',type=Path)
    parser.add_argument('--maps', type=Path)
    parser.add_argument('--matched', type=Path)
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.empire and not args.bundle: parser.error('--empire requires --bundle')
    if args.maps and not args.bundle: parser.error('--maps requires --bundle')
    if args.matched and not args.bundle: parser.error('--matched requires --bundle')
    if os.uname().nodename.startswith('gadi-'):
        assert os.environ.get('PBS_JOBID'), 'run under PBS on Gadi'
    args.output=args.output.resolve()
    if args.matched: args.matched=args.matched.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(release=json.loads((ROOT / 'RELEASE_STATUS.json').read_text())['release'],
                  inventory_sha256=sha(ROOT / 'FILE_SHA256.json'))
    report['inventory'] = run('reproduce.py', '--verify-only')
    report['level_1'] = json.loads(run('reproduce.py', '--plots', '--output', args.output / 'level1'))
    def extraction(key,*opts):
        path=args.output/(key+'.tex')
        run('scripts/extraction.py',ROOT/'results/radial',path,*opts)
        assert sha(path)==sha(ROOT/'paper/extraction.tex')
        report[key]=True
    extraction('level_1_extraction_tex')
    run('scripts/empire_tex.py', ROOT/'results/radial/empire.json', args.output/'empire_table.tex')
    assert sha(ROOT/'paper/empire_table.tex')==sha(args.output/'empire_table.tex')
    report['level_1_empire_table']=True
    report['level_2_empire']=False
    run('scripts/gas_budget.py', ROOT/'results/radial/gas_budget.json','--tex',args.output/'gas.tex')
    assert sha(ROOT/'paper/gas.tex')==sha(args.output/'gas.tex')
    report['level_1_gas_tex']=True
    report['level_2_gas']=False
    def inventory(key,*args):
        tex=args_out/(key+'.tex')
        result=args_out/(key+'.json')
        run('scripts/census_check.py',ROOT/'results/radial',result,'--tex',tex,*args)
        assert sha(tex)==sha(ROOT/'paper/inventory.tex')
        count=close(json.loads(result.read_text()),json.loads((ROOT/'results/radial/inventory.json').read_text()))
        report[key]=dict(values_checked=count,reprojected_raw_snapshot=False)
    args_out=args.output
    inventory('level_1_mass_budget')
    report['remeasured_CLAWS_maps']=False
    run('scripts/plot_annuli.py', '--results', ROOT / 'results/radial/annular_comparison.json',
        '--output', args.output / 'level1')
    assert sha(args.output / 'level1/annuli.png') == sha(ROOT / 'paper/figs/annuli.png'), 'annuli.png'
    report['level_1_annular_figure_PNG_byte_identical'] = True
    run('scripts/paired_tex.py', ROOT/'results/native/paired_science.json', args.output/'level1/paired.tex')
    assert sha(args.output/'level1/paired.tex')==sha(ROOT/'paper/paired.tex')
    report['level_1_paired_tex_byte_identical']=True
    run('scripts/shielding_tex.py',ROOT/'results/native/shielding.json',args.output/'level1/shielding.tex')
    assert sha(args.output/'level1/shielding.tex')==sha(ROOT/'paper/shielding.tex')
    report['level_1_shielding_tex_byte_identical']=True
    report['shielding_replayed']=False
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
        if args.empire:
            meta=json.loads((ROOT/'DATA_CATALOGUE.json').read_text())
            assert sha(args.empire)==next(x['sha256'] for x in meta['bundles'] if x['id']=='empire')
            replay=args.output/'empire.json'
            run('scripts/empire_check.py',workflow,args.empire.resolve(),replay)
            cached_empire=json.loads((ROOT/'results/radial/empire.json').read_text())
            count=close(json.loads(replay.read_text()),cached_empire)
            report['level_2_empire']=dict(galaxies=len(cached_empire),values_checked=count)
            inventory('level_2_mass_budget','--workflow',workflow,'--empire',args.empire.resolve())
            gas=args.output/'gas_budget.json'
            run('scripts/gas_budget.py',gas,'--workflow',workflow,'--empire',args.empire.resolve())
            archive_gas=json.loads((ROOT/'results/radial/gas_budget.json').read_text())
            report['level_2_gas']=dict(targets=len(archive_gas),values_checked=close(json.loads(gas.read_text()),archive_gas))
        optional=['--maps',args.maps.resolve()] if args.maps else []
        extraction('level_2_integrate_spectra','--spectra',workflow/'observational_bridge_unitfix_20261125/aligned_spectra.npz',*optional)
        report['remeasured_CLAWS_maps']=bool(args.maps)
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
        if args.matched:
            entry=json.loads((ROOT/'DATA_CATALOGUE.json').read_text())['bundles'][1]
            assert sha(args.matched)==entry['sha256']
            primary=args.output/'shielding.json'
            secondary=args.output/'mechanisms.json'
            checks=args.output/'shielding_checks.json'
            run('scripts/shielding.py',workflow,args.matched,primary)
            run('scripts/mechanisms.py','--workflow',workflow,'--matched',args.matched,
                '--control',ROOT/'results/native/control.json','--results',ROOT/'results','--output',secondary)
            run('crosscheck.py',primary,secondary,checks)
            report['shielding_replay_values']=close(json.loads(primary.read_text()),json.loads((ROOT/'results/native/shielding.json').read_text()))
            report['shielding_crosscheck']=json.loads(checks.read_text())
            close(report['shielding_crosscheck'],json.loads((ROOT/'results/native/shielding_checks.json').read_text()))
            report['shielding_replayed']=True
        assert cached['paired_sfr_slopes_checked']==20
        run('scripts/paired_science.py','--workflow',workflow,'--results',ROOT/'results',
            '--output',args.output/'paired_science.json')
        extra=json.loads((args.output/'paired_science.json').read_text())
        stored=json.loads((ROOT/'results/native/paired_science.json').read_text())
        n=close(extra,stored)
        contrast=extra['native']['outer']['uniform_off_minus_full_dex_per_kpc']
        for key in ['point','standard_error']:
            close(contrast[key],cached['common_outer_delta'][key])
            for effect,row in cached['paired_outer_slopes'].items():
                close(extra['native']['outer']['paired_slopes_dex_per_kpc'][effect][key],row[key])
        report['level_2_additional_paired_outer_slopes']=len(cached['paired_outer_slopes'])
        report['level_2_paired_science']=dict(rerun_values=n,common_outer_delta_independently_checked=True)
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
        run('scripts/shielding_range.py', '--workflow', workflow, '--output', args.output / 'shielding_range.json')
        new = json.loads((args.output / 'shielding_range.json').read_text())
        old = json.loads((ROOT / 'results/diagnostics/shielding_range.json').read_text())
        report['level_2_shielding_range'] = dict(passed=True, values_compared=close(new['rows'], old['rows'], 'rows'))
        run('scripts/variants_common.py', '--workflow', workflow, '--results', ROOT / 'results',
            '--output', args.output / 'common_domain.json')
        new = json.loads((args.output / 'common_domain.json').read_text())
        old = json.loads((ROOT / 'results/variants/common_domain.json').read_text())
        compared = sum(close(new[k], old[k], k) for k in
                       ('common_draws', 'attempted_draws', 'per_variant_qualified', 'annuli_and_apertures',
                        'contrast_4_6_minus_0p5_2', 'known_fiducial_light_domain_loss'))
        report['level_2_sensitivity_probes'] = dict(passed=True, values_compared=compared)
        report['verification_scope'] = dict(
            carried_over_and_rerun_here=['inventory', 'level_1', 'level_1_annular_figure_PNG_byte_identical',
                                         'level_2_independent_replay', 'level_2_submission_diagnostics',
                                         'level_2_annular_comparison', 'level_2_joint_annular_noise',
                                         'level_2_sensitivity_probes', 'level_2_luminosity_concentration'],
            new_in_this_release=['level_1_mass_budget','level_2_mass_budget with --empire','level_1_gas_tex','level_2_gas with --empire','level_1_empire_table','level_2_empire with --empire','level_1_extraction_tex','level_2_integrate_spectra','remeasured_CLAWS_maps when --maps is supplied','level_1_shielding_tex_byte_identical','shielding_crosscheck when --matched is supplied','level_2_shielding_range','level_2_paired_science','level_1_paired_tex_byte_identical','20 paired SFR checks within independent replay'],
            not_verified=['chemical solutions (reference and probes) on an independent system',
                          'observational reduction from the public cubes on an independent system'])
    report['levels_3_and_4'] = 'not executed: source provided, portable rerun not verified'
    report['physical_accuracy_claim'] = False
    (args.output / 'verify_report.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: report[k] for k in report if k.startswith('level') or k == 'inventory'})[:600])


if __name__ == '__main__':
    main()
