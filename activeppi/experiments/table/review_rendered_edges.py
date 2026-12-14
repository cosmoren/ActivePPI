"""Compare the visible tabletop boundaries across co-registered RGB images."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from activeppi.files import load, save
from activeppi.table.review_wrist_edges import localize
from activeppi.table.surface_estimates import project_plane


def review(run):
    fit = load(run / 'frozen.json')
    observed = load(run / 'verification.json')['observations']
    annotations = load(run / 'render-annotations.json')
    measurements = []
    for ref in observed:
        view, side = ref['view'], ref['side']
        folder = run / 'holdout' / view
        sensor = load(folder / 'sensors.json')
        axis = np.array(fit['basis'])[:, int(side in ('front', 'back'))]
        for version in ('before', 'after'):
            line = annotations[view][version][side]
            with Image.open(folder / (version + '.png')) as im:
                uv, _ = localize(np.asarray(im), line)
            xy = np.array([project_plane(p, np.array(sensor['K']),
                                         np.array(sensor['base_from_camera']), fit['plane'])[:2]
                           for p in uv])
            value = float(np.median(xy @ axis))
            measurements.append(dict(view=view, side=side, version=version, samples=len(uv),
                                     projected_m=value, discrepancy_mm=1000*(value-ref['observed_m'])))
    scores = {}
    for side in ('left', 'right', 'back', 'front'):
        scores[side] = {v: float(np.mean([abs(m['discrepancy_mm']) for m in measurements
                                           if m['version'] == v and m['side'] == side]))
                        for v in ('before', 'after')}
    save(run / 'render-verification.json', dict(observations=measurements, mean_absolute_error_mm=scores))


if __name__ == '__main__':
    review(Path(sys.argv[1]))
