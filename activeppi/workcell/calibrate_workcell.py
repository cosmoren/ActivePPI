"""Run both calibration stages against the local sim_check fixture."""
import argparse
from datetime import datetime
import fcntl
import shutil
from pathlib import Path
import sys
import tempfile

from activeppi.files import load, save
from activeppi.lighting.calibrate_lighting import run_loop
from activeppi.lighting.lighting_render import invoke_renderer
from activeppi.lighting.scan_hdri import add_scan_options, run_scan
from activeppi.models.gb10 import GB10
from activeppi.paths import ROOT
from activeppi.table.pipeline import publish, run_table_stages
from activeppi.workcell.calibration_run import IncompleteMeasurement, run_module, stage_runner


def import_scan(source, folder):
    """Copy the frozen measurements, keeping later project edits in the new run."""
    from activeppi.lighting.robot_sky import LEGACY, PATTERN
    survey_dir=source/'wrist-survey'
    data=load(survey_dir/'survey.json')
    if (data.get('pattern') not in (LEGACY,PATTERN) or not data['angular']['complete']
            or data.get('adapter','sim_check-ur5e')!='sim_check-ur5e' or data.get('target','upper')!='upper'):
        raise ValueError('A complete fixed upper-hemisphere scan is required')
    dest=folder/'wrist-survey'
    dest.mkdir()
    for name in ('scan-plan.json','survey.json','source-directions.json','source-directions.png',
                 'source-regions.png','upper-hemisphere.png','environment.hdr','environment-mask.png',
                 'view-count.png','wrist-photos.jpg'):
        shutil.copy2(survey_dir/name,dest/name)
    (folder/'observations').mkdir()
    for key in data['views']:
        if not key.startswith('r') or Path(key).name!=key:
            raise ValueError(f'Invalid scan view ID: {key}')
        shutil.copytree(source/'observations'/key,folder/'observations'/key)
    shutil.copy2(source/'directional-rgb.png',folder/'directional-rgb.png')
    save(dest/'provenance.json',dict(sensor_run=str(source.resolve())))


def lighting(folder, prior):
    from activeppi.lighting.robot_sky import IncompleteHemisphere, survey
    try:
        survey(folder)
    except IncompleteHemisphere as exc:
        raise IncompleteMeasurement(str(exc)) from exc
    model = GB10(ROOT / 'config/gb10.toml')
    if model.model not in model.status()['models']:
        raise RuntimeError(f'{model.model} unavailable on {model.host}')
    save(folder / 'initial-lights.json', prior['lights'])
    save(folder / 'project-prior.json', prior)
    views = {'home': {'type': 'home'}, 'overview': {'type': 'overview'}}
    invoke_renderer(folder, folder / 'sensor-initial', views)
    invoke_renderer(folder, folder / 'project-initial', views, {'before': prior['lights']})
    run_loop(folder, wrist_first=True)


def run_pipeline(root, manifest):
    stage, checkpoint = stage_runner(root, manifest)

    def calibrate_light(out):
        if 'scan_source' in manifest:
            import_scan(Path(manifest['scan_source']),out)
        lighting(out,manifest['prior'])
    light = stage('lighting', calibrate_light,
                  ['result.json', 'wrist-survey/survey.json', 'after.usda', 'whole-table.png'])

    result = run_table_stages(stage, run_module, light, source_option='--lighting')
    return publish(result, manifest, checkpoint)


def main():
    parser = argparse.ArgumentParser(prog='calibrate-workcell', description=__doc__)
    parser.add_argument('--resume', type=Path, metavar='RUN', help='reuse completed stages of an interrupted run')
    parser.add_argument('--prior', type=Path, help='project-side lights, tabletop transform and ordered corners')
    parser.add_argument('--scan-only', action='store_true', help='capture the upper hemisphere without GB10 or table calibration')
    parser.add_argument('--from-scan',type=Path,metavar='RUN',help='fit lights and table using a completed scan')
    add_scan_options(parser)
    args = parser.parse_args()
    if not args.scan_only and (args.adapter or args.sphere or args.start_center):
        parser.error('--adapter, --sphere and --start-center apply to --scan-only')
    if args.from_scan and (args.resume or args.scan_only):
        parser.error('--from-scan starts a new calibration from saved wrist measurements')
    if args.scan_only:
        if args.prior or args.resume:
            parser.error('--scan-only starts a new sensor scan and takes no project prior or pipeline resume directory')
        return run_scan(adapter=args.adapter, full=args.sphere, start_center=args.start_center)
    if args.resume and args.prior:
        parser.error('A resumed run already has its original prior.')
    if args.resume:
        root = args.resume.resolve()
        if not (root/'status.json').is_file():
            parser.error(f'No pipeline status in {root}')
    else:
        prior = load(args.prior or ROOT/'config/workcell_prior.json')
        (ROOT/'runs').mkdir(exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix=datetime.now().strftime('workcell-%Y%m%d-%H%M%S-'),dir=ROOT/'runs'))
    print(f'Run: {root}', flush=True)
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = load(root/'status.json') if args.resume else dict(prior=prior, stages={})
        if args.from_scan:
            manifest['scan_source']=str(args.from_scan.resolve())
        try:
            return run_pipeline(root, manifest)
        except IncompleteMeasurement as exc:
            print(exc, file=sys.stderr)
            return 2


if __name__ == '__main__':
    sys.exit(main())
