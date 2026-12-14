"""Checkpoint calibration stages and launch their simulator workers."""

import subprocess
import sys

from activeppi.files import save
from activeppi.paths import ROOT


class IncompleteMeasurement(Exception):
    """A stage ended without the evidence required for the next stage."""


def run_module(module, *args, log):
    with log.open('a') as stream:
        subprocess.run([sys.executable, '-u', '-m', module, *map(str, args)],
                       cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)


def stage_runner(root, manifest):
    state_path = root / 'status.json'

    def checkpoint():
        temporary = state_path.with_suffix('.tmp')
        save(temporary, manifest)
        temporary.replace(state_path)

    def stage(name, execute, required):
        previous = manifest['stages'].get(name, {})
        if previous.get('status') == 'done':
            folder = root / previous['folder']
            if all((folder / artifact).is_file() for artifact in required):
                return folder
            raise RuntimeError(f'Completed stage has missing artifacts: {folder}')

        attempt = previous.get('attempt', 0) + 1
        folder = root / f'{name}-{attempt:02}'
        record = dict(status='running', attempt=attempt, folder=folder.name)
        manifest['stages'][name] = record
        manifest['status'] = 'running'
        checkpoint()
        print(f'{name} → {folder}', flush=True)
        try:
            folder.mkdir()
            execute(folder)
            for artifact in required:
                if not (folder / artifact).is_file():
                    raise RuntimeError(f'Missing {folder / artifact}; see stage logs')
        except BaseException as exc:
            status = 'partial' if isinstance(exc, IncompleteMeasurement) else 'failed'
            record.update(status=status, error=str(exc))
            manifest['status'] = status
            checkpoint()
            raise
        record['status'] = 'done'
        checkpoint()
        return folder

    return stage, checkpoint
