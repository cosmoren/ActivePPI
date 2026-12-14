"""Regression checks for run-local asset handoffs and safe stage restarts."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from activeppi.workcell import calibrate_workcell as flow


class PipelineChecks(unittest.TestCase):
    def test_contact_takes_precedence_and_reachable_edges_are_attempted(self):
        from activeppi.table.touch import edge_routes, touch_fit
        from activeppi.table.table_edges import SIDES

        prior = [[-.8,.4,0], [.8,.4,0], [.8,1.1,0], [-.8,1.1,0]]
        plane = [0,0,-.13]
        brackets = {side: [] for side in SIDES}
        candidates = {'O-R1': {'side':'right','coord':.81,'span_m':.7}}
        routes = edge_routes(prior, candidates, brackets, [])
        self.assertEqual(routes['front']['status'], 'needs_touch_attempt')
        self.assertEqual({routes[s]['status'] for s in ('left','right','back')}, {'outside_probe_envelope'})
        with self.assertRaisesRegex(ValueError, 'front'):
            touch_fit(prior, plane, brackets, routes)

        request = {'type':'bracket','side':'front','a':[0,.83],'b':[0,.37],'precision_mm':5}
        blocked = {'request':request,'error':'obstacle','prefix':'call-02/'}
        routes = edge_routes(prior, candidates, brackets, [blocked])
        self.assertEqual(routes['front']['status'], 'needs_touch_attempt')
        request['a'] = [0,.43]
        routes = edge_routes(prior, candidates, brackets, [blocked])
        self.assertEqual(routes['front']['status'], 'touch_inconclusive')
        self.assertEqual(routes['front']['attempts'][0]['outcome'], 'obstacle')
        self.assertEqual(touch_fit(prior, plane, brackets, routes)['edge_sources']['front'], 'prior')

        brackets['front'] = [{'edge_range_m':[.38,.39]}]
        candidates['O-F1'] = {'side':'front','coord':.44,'span_m':1.2}
        routes = edge_routes(prior, candidates, brackets, [blocked])
        fit = touch_fit(prior, plane, brackets, routes)
        self.assertEqual(routes['front']['status'], 'touch_confirmed')
        self.assertEqual(fit['edge_sources']['front'], 'touch')
        self.assertAlmostEqual(fit['fit_bounds']['front'], .385)
        self.assertEqual(fit['plane'], plane)

    def test_boundary_routing_applies_to_each_side(self):
        from activeppi.table.touch import edge_routes
        from activeppi.table.table_edges import SIDES

        prior = [[-.4,.35,0], [.4,.35,0], [.4,.65,0], [-.4,.65,0]]
        routes = edge_routes(prior, {}, {side: [] for side in SIDES}, [])
        self.assertEqual({r['status'] for r in routes.values()}, {'needs_touch_attempt'})

    def test_validation_rejects_trim_that_shifts_between_two_cameras(self):
        from activeppi.table.verify_workcell import supported_options
        def candidates(*positions):
            return {'raw':[{'side':'back','coord':x} for x in positions]}
        images={'rear-a':candidates(.90,1.19), 'rear-b':candidates(.902,1.13)}
        supported=supported_options(images,'rear-a','raw','back')
        self.assertEqual([c['coord'] for c,_ in supported],[.90])
        images.pop('rear-b')
        self.assertEqual(supported_options(images,'rear-a','raw','back'),[])

    def test_failed_stage_restarts_without_reusing_partial_contact_data(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            manifest={'prior':{},'stages':{}}
            def make(folder,*files):
                for f in files:
                    path=folder/f
                    path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_text('{}')
            def lights(out,prior):
                make(out,'after.usda','result.json','whole-table.png','wrist-survey/survey.json')
            def worker(script,folder,*args,log):
                if script=='activeppi.table.clutter_session':
                    if '--plates' in args:
                        return
                    self.assertEqual(args,('--lighting',root/'lighting-01'))
                    if folder.name=='touch-01':
                        raise RuntimeError('test interruption')
                    make(folder,'frozen-geometry.json','after.usda','episode.json')
                elif script=='activeppi.table.wrist_edge_calibration':
                    self.assertEqual(args,('--touch',root/'touch-02'))
                    make(folder,'frozen.json','holdout/front/sensors.json')
                elif script=='activeppi.table.render_wrist_edges':
                    self.assertEqual(args,('--touch',root/'touch-02','--lighting',root/'lighting-01'))
                    make(folder,'whole-table.png','after.usda')
                elif script=='activeppi.table.verify_workcell':
                    touch,report=args
                    self.assertEqual(touch,root/'touch-02')
                    self.assertEqual(folder,root/'wrist-01')
                    (report/'verification.json').write_text('{"complete":false}')
                else:
                    self.fail(script)
            with patch.object(flow,'lighting',side_effect=lights) as light, patch.object(flow,'run_module',side_effect=worker):
                with self.assertRaisesRegex(RuntimeError,'test interruption'):
                    flow.run_pipeline(root,manifest)
                manifest=json.loads((root/'status.json').read_text())
                self.assertEqual(manifest['stages']['touch']['status'],'failed')
                self.assertEqual(flow.run_pipeline(root,manifest),2)
                self.assertEqual(manifest['status'],'partial')
                light.assert_called_once()
                self.assertTrue(Path(manifest['asset']).is_file())
                self.assertTrue(Path(manifest['whole_table']).is_file())
                self.assertTrue((root/'touch-01').is_dir())

    def test_standalone_table_uses_run_local_rough_project(self):
        from activeppi.table.pipeline import main

        with tempfile.TemporaryDirectory() as name:
            root = Path(name)/'standalone'
            project = root/'project-01'
            touch = root/'touch-01'
            workers = []

            def worker(script, folder, *args, log):
                workers.append((script, args))
                if script == 'activeppi.lighting.calibrate_lighting' and args == ('--prepare-project',):
                    (folder/'before.usda').write_text('#usda 1.0\n')
                elif script == 'activeppi.table.clutter_session' and args == ('--project', project):
                    for file in ('episode.json', 'frozen-geometry.json', 'after.usda'):
                        (folder/file).write_text('{}')
                elif script == 'activeppi.table.wrist_edge_calibration':
                    (folder/'frozen.json').write_text('{}')
                    (folder/'holdout/front').mkdir(parents=True)
                    (folder/'holdout/front/sensors.json').write_text('{}')
                elif script == 'activeppi.table.render_wrist_edges':
                    (folder/'after.usda').write_text('#usda 1.0\n')
                    (folder/'whole-table.png').touch()
                elif script == 'activeppi.table.verify_workcell':
                    (args[1]/'verification.json').write_text('{"complete":true}')

            with patch('activeppi.table.pipeline.run_module', side_effect=worker), \
                 patch.object(sys, 'argv', ['calibrate-table', '--output', str(root)]):
                self.assertEqual(main(), 0)
            self.assertEqual(workers[:4], [
                ('activeppi.lighting.calibrate_lighting', ('--prepare-project',)),
                ('activeppi.table.clutter_session', ('--plates',)),
                ('activeppi.table.clutter_session', ('--project', project)),
                ('activeppi.table.wrist_edge_calibration', ('--touch', touch)),
            ])
            self.assertEqual(workers[4], ('activeppi.table.render_wrist_edges', ('--touch', touch, '--project', project)))
            state = json.loads((root/'status.json').read_text())
            self.assertEqual(set(state['stages']), {'project', 'touch', 'wrist', 'report'})
            self.assertEqual(Path(state['initial_asset']), project/'before.usda')


if __name__=='__main__':
    unittest.main()
