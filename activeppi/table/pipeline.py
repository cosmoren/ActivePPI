"""Measure and verify a tabletop independently of lighting calibration."""

import argparse
import fcntl
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

from activeppi.files import load, save
from activeppi.paths import ROOT
from activeppi.workcell.calibration_run import IncompleteMeasurement, run_module, stage_runner


def run_table_stages(stage, worker, source, *, source_option):
    """Use a rough project USD or a completed lighting stage as the starting asset."""
    def measure(out):
        worker('activeppi.table.clutter_session', out, '--plates', log=out/'plates.log')
        worker('activeppi.table.clutter_session', out, source_option, source, log=out/'touch.log')
        if not (out/'frozen-geometry.json').is_file():
            raise IncompleteMeasurement('Tactile stage finished without a frozen tabletop fit; see touch.log')

    touch = stage('touch', measure, ['episode.json', 'frozen-geometry.json', 'after.usda'])

    def edges(out):
        worker('activeppi.table.wrist_edge_calibration', out, '--touch', touch, log=out/'wrist.log')

    visual = stage('wrist', edges, ['frozen.json', 'holdout/front/sensors.json'])

    def report(out):
        # Render the frozen fit at the reserved sensor viewpoints before scoring.
        worker('activeppi.table.render_wrist_edges', visual, '--touch', touch, source_option, source, log=out/'render.log')
        worker('activeppi.table.verify_workcell', visual, touch, out, log=out/'review.log')

    review = stage('report', report, ['verification.json', visual/'after.usda', visual/'whole-table.png'])
    evidence = load(review/'verification.json')
    result = dict(status='complete' if evidence['complete'] else 'partial',
                  asset=str(visual/'after.usda'), whole_table=str(visual/'whole-table.png'),
                  verification=str(review/'verification.json'))
    if 'dimensions_m' in evidence:
        result['dimensions_m'] = evidence['dimensions_m']
    return result


def publish(result, manifest, checkpoint):
    manifest.update(result)
    checkpoint()
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0 if result['status'] == 'complete' else 2


def main():
    parser = argparse.ArgumentParser(prog='calibrate-table', description=__doc__)
    location = parser.add_mutually_exclusive_group()
    location.add_argument('--output', type=Path, metavar='NEW_RUN', help='new calibration run directory')
    location.add_argument('--resume', type=Path, metavar='RUN', help='reuse completed stages of a table-only run')
    parser.add_argument('--prior', type=Path, help='rough workcell prior JSON')
    args = parser.parse_args()
    if args.resume and args.prior:
        parser.error('a resumed run already has its original prior')
    if args.resume:
        root = args.resume.resolve()
        if not (root/'status.json').is_file():
            parser.error(f'no run status in {root}')
    else:
        prior = load(args.prior or ROOT/'config/workcell_prior.json')
        if args.output:
            root = args.output.resolve()
            if root.exists():
                parser.error(f'output already exists: {root}')
            root.mkdir(parents=True)
        else:
            runs = ROOT/'runs'
            runs.mkdir(exist_ok=True)
            root = Path(mkdtemp(prefix='table-', dir=runs))

    print(f'Run: {root}', flush=True)
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = load(root/'status.json') if args.resume else dict(mode='table-only', prior=prior, stages={})
        if manifest.get('mode') != 'table-only':
            parser.error('--resume requires a run created by calibrate-table')
        stage, checkpoint = stage_runner(root, manifest)

        def prepare(out):
            save(out/'project-prior.json', manifest['prior'])
            run_module('activeppi.lighting.calibrate_lighting', out, '--prepare-project', log=out/'project.log')

        source = stage('project', prepare, ['before.usda', 'project-prior.json'])
        try:
            result = run_table_stages(stage, run_module, source, source_option='--project')
        except IncompleteMeasurement as exc:
            print(exc, file=sys.stderr)
            return 2
        result['initial_asset'] = str(source/'before.usda')
        return publish(result, manifest, checkpoint)


if __name__ == '__main__':
    sys.exit(main())
