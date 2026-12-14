"""Scan the surroundings, stitch an HDRI and locate apparent light sources."""

import argparse
from importlib import import_module
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

from activeppi.files import load
from activeppi.lighting.robot_sky import IncompleteHemisphere, survey
from activeppi.paths import ROOT


def adapter_factory(spec):
    module, separator, factory = spec.partition(':')
    if not (separator and all(part.isidentifier() for part in module.split('.')) and factory.isidentifier()):
        raise argparse.ArgumentTypeError('expected a local adapter in MODULE:FACTORY form')
    return module, factory


def add_scan_options(parser):
    parser.add_argument('--adapter', type=adapter_factory, metavar='MODULE:FACTORY',
                        help='local wrist sensor and motion adapter')
    parser.add_argument('--sphere', action='store_true', help='scan both hemispheres')
    parser.add_argument('--start-center', type=float, nargs=3, metavar=('X', 'Y', 'Z'),
                        help='first optical center in base metres')


def run_scan(*, output=None, adapter=None, full=False, start_center=None, review_sources=False):
    if adapter is not None:
        module, factory = adapter
        if module == 'ur5e_sky_adapter':
            module = 'activeppi.robot.ur5e_sky_adapter'
        adapter = getattr(import_module(module), factory)()
    if output is None:
        runs = ROOT / 'runs'
        runs.mkdir(exist_ok=True)
        folder = Path(mkdtemp(prefix='hemisphere-', dir=runs))
    else:
        folder = output.resolve()
        folder.mkdir(parents=True, exist_ok=False)
    print(f'Run: {folder}', flush=True)

    reports = folder / 'wrist-survey'
    try:
        result = survey(folder, adapter, full=full, start_center=start_center)
    except IncompleteHemisphere as exc:
        print(exc, file=sys.stderr)
        result = load(reports / 'survey.json')
    angular = result['angular']
    complete = angular['complete']
    print(json.dumps({
        'status': 'complete' if complete else 'partial',
        'observed_solid_angle_fraction': angular['solid_angle_fraction'],
        'candidate_count': len(angular['sources']),
        'hdri': str(reports / 'environment.hdr'),
        'preview': str(reports / ('full-sphere.png' if full else 'upper-hemisphere.png')),
        'coverage_mask': str(reports / 'environment-mask.png'),
        'candidate_map': str(reports / 'source-directions.png'),
        'candidates': str(reports / 'source-directions.json'),
        'candidate_masks': str(reports / 'source-regions.png'),
    }, ensure_ascii=False, indent=2), flush=True)
    if not complete:
        return 2

    if review_sources:
        from activeppi.lighting.review_sky_sources import review

        review(folder)
        print(f'Qwen source review: {reports / "source-gallery.html"}', flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(prog='scan-hdri', description=__doc__)
    add_scan_options(parser)
    parser.add_argument('--output', type=Path, metavar='NEW_RUN',
                        help='new run directory (default: create one under runs)')
    parser.add_argument('--review-sources', action='store_true',
                        help='after a complete scan, classify candidates using local Qwen')
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error(f'output already exists: {args.output}')
    return run_scan(output=args.output, adapter=args.adapter, full=args.sphere,
                    start_center=args.start_center, review_sources=args.review_sources)


if __name__ == '__main__':
    sys.exit(main())
