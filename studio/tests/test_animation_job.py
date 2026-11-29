"""3D animation job pieces that run without Blender, providers or Kaggle: script reading, the Kaggle notebook and
render flow (with a stand-in Kaggle client), the queue carrying the output style, and the technical checks."""
import ast
import base64
import io
import json
import os
import re
import sys
import types
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from animation import job as J
from animation import kaggle_backend as K
from animation import plan as P


def small_plan():
    plan, _ = P.validate({'title': 'Test', 'steps': [
        {'step': 1, 'text': 'Add 100 uL to each well.', 'template': 'fill_plate'},
        {'step': 2, 'text': 'Seal and incubate.', 'shots': [{'template': 'seal_plate'}, {'template': 'incubate'}]}]})
    return P.assign_frames(plan, [(0.0, 5.0), (5.0, 12.0)])


def notebook_files(src):
    code = ast.literal_eval(re.search(r"^CODE = ('.*')$", src, re.M).group(1))
    return zipfile.ZipFile(io.BytesIO(base64.b64decode(code)))


class Script(unittest.TestCase):
    def test_numbered_steps(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 's.txt'
            path.write_text('Title line\n1. Add buffer.\n2) Mix gently.\n\nNotes\n10. Read the plate.\n', encoding='utf-8')
            self.assertEqual(J.read_script(path), [(1, 'Add buffer.'), (2, 'Mix gently.'), (10, 'Read the plate.')])
            path.write_text('no steps here', encoding='utf-8')
            with self.assertRaises(ValueError):
                J.read_script(path)


class KaggleNotebook(unittest.TestCase):
    def test_notebook_is_valid_python_with_code_plan_and_shots(self):
        plan = small_plan()
        src = K.notebook_source(plan, 'final')
        ast.parse(src)
        shots = ast.literal_eval(re.search(r'^SHOTS = (\[.*?\])', src, re.M).group(1))
        self.assertEqual(sorted(s for s, _ in shots), sorted(s['id'] for s in plan['steps']))
        self.assertEqual([f for _, f in shots], sorted((f for _, f in shots), reverse=True))   # longest first
        names = notebook_files(src).namelist()
        for needed in ('engine.py', 'world.py', 'fly_assay.py', 'plate_assay.py', 'lab_props.py', 'general.py', 'plan.json'):
            self.assertIn(needed, names)
        self.assertNotIn('KAGGLE_KEY', src)
        self.assertNotIn('KAGGLE_API_TOKEN', src)
        self.assertIn("('cycles', 8, '1280x720')", src)
        self.assertIn("'--device', 'gpu'", src)                     # never a crawl on the processor
        self.assertIn(K.NO_GPU, src)

    def test_script_text_stays_in_the_app(self):
        plan = small_plan()
        sent = json.loads(notebook_files(K.notebook_source(plan, 'final')).read('plan.json'))
        self.assertNotIn('title', sent)
        self.assertEqual([s['id'] for s in sent['steps']], [s['id'] for s in plan['steps']])
        for shot in sent['steps']:
            for field in K.PRIVATE_FIELDS:
                self.assertNotIn(field, shot)
            for needed in ('template', 'params', 'state', 'frames'):
                self.assertIn(needed, shot)


class Status:
    def __init__(self, name):
        self.name = name


class FakeKaggle:
    """Stands in for the Kaggle client: one dropped status call, then running, then the given end state."""

    def __init__(self, plan, push_error=None, finish='COMPLETE', shot_code=0):
        self.plan, self.push_error, self.finish, self.shot_code = plan, push_error, finish, shot_code
        self.config_values = {'username': 'someone'}
        self.metadata, self.pages, self.deleted, self.polls = None, [], [], 0

    def kernels_push(self, folder):
        self.metadata = json.loads((Path(folder) / 'kernel-metadata.json').read_text(encoding='utf-8'))
        return types.SimpleNamespace(error=self.push_error)

    def kernels_status(self, ref):
        self.polls += 1
        if self.polls == 1:
            raise ConnectionError('connection dropped')
        return types.SimpleNamespace(status=Status('RUNNING' if self.polls < 3 else self.finish), failure_message='')

    def kernels_output(self, ref, path, force=False, page_token=None):
        self.pages.append(page_token)
        path = Path(path)
        if page_token is None:                                  # first page: the shot zips
            for s in self.plan['steps']:
                with zipfile.ZipFile(path / f"step-{s['id']}.zip", 'w') as z:
                    z.writestr(f"step-{s['id']}/f_0001.jpg", b'jpeg')
            return [], 'next-page'
        results = [dict(id=s['id'], code=self.shot_code, frames=s['frames'], seconds=1.0) for s in self.plan['steps']]
        (path / 'results.json').write_text(json.dumps(results), encoding='utf-8')
        return [], ''

    def kernels_delete(self, ref, no_confirm=False):
        self.deleted.append((ref, no_confirm))


class QueueKaggle(FakeKaggle):
    """Kaggle whose GPU queue stalls for the first run, refuses some GPU types, and still lists an earlier run."""

    def __init__(self, plan, stall_first=True, refuse=(), earlier=()):
        super().__init__(plan)
        self.stall_first, self.refuse, self.earlier = stall_first, set(refuse), list(earlier)
        self.machines, self.refs = [], []

    def kernels_list(self, search=None, mine=False, page_size=20, **kwargs):
        return [types.SimpleNamespace(ref=ref) for ref in self.earlier]

    def kernels_push(self, folder):
        meta = json.loads((Path(folder) / 'kernel-metadata.json').read_text(encoding='utf-8'))
        self.machines.append(meta['machine_shape'])
        if meta['machine_shape'] in self.refuse:
            return types.SimpleNamespace(error=f"{meta['machine_shape']} is not available to this account")
        self.metadata = meta
        self.refs.append(meta['id'])
        return types.SimpleNamespace(error=None)

    def kernels_status(self, ref):
        if ref in self.earlier or (self.stall_first and ref == self.refs[0]):
            return types.SimpleNamespace(status=Status('QUEUED'), failure_message='')
        return types.SimpleNamespace(status=Status('COMPLETE'), failure_message='')


class KaggleRun(unittest.TestCase):
    def run_with(self, client, **kwargs):
        with TemporaryDirectory() as tmp:
            renders = Path(tmp) / 'renders'
            results = K.render_kaggle(client.plan, None, renders, 'final', log=lambda m: None, poll=0, client=client,
                                      **kwargs)
            frames = sorted(p.relative_to(renders).as_posix() for p in renders.glob('step-*/f_*'))
            saved = json.loads((renders / 'render-results.json').read_text(encoding='utf-8'))
        return results, frames, saved

    def test_job_runs_in_its_own_private_notebook_and_brings_every_shot_back(self):
        client = FakeKaggle(small_plan())
        results, frames, saved = self.run_with(client)
        ids = sorted(s['id'] for s in client.plan['steps'])
        self.assertEqual(frames, [f'step-{i}/f_0001.jpg' for i in ids])
        self.assertEqual(sorted(r['id'] for r in results), ids)
        self.assertTrue(all(r['code'] == 0 for r in results))
        self.assertEqual(saved, results)
        meta = client.metadata
        self.assertRegex(meta['id'], r'^someone/jove-3d-\d{8}-\d{6}-[0-9a-f]{6}$')
        self.assertEqual(meta['title'], meta['id'].split('/')[1])
        self.assertTrue(meta['is_private'] and meta['enable_gpu'] and meta['enable_internet'])
        self.assertEqual(meta['machine_shape'], 'NvidiaTeslaT4')
        self.assertEqual(client.pages, [None, 'next-page'])         # every page of the output
        self.assertEqual(client.deleted, [(meta['id'], True)])     # cleaned up without a prompt

    def test_two_jobs_never_share_a_notebook(self):
        self.assertNotEqual(K.job_slug(), K.job_slug())

    def test_a_stalled_gpu_queue_is_cancelled_and_retried_on_the_next_gpu_type(self):
        client = QueueKaggle(small_plan(), stall_first=True)
        results, frames, _ = self.run_with(client, patience=0)
        self.assertEqual(client.machines, ['NvidiaTeslaT4', 'NvidiaL4X1'])
        first, second = client.refs
        self.assertTrue(second.endswith('-2') and second.startswith(first))
        self.assertIn((first, True), client.deleted)                 # the stalled run is cancelled
        self.assertIn((second, True), client.deleted)                # the finished run is cleaned up
        self.assertTrue(all(r['code'] == 0 for r in results))
        self.assertEqual(len(frames), len(client.plan['steps']))

    def test_gpu_types_the_account_cannot_use_are_skipped(self):
        client = QueueKaggle(small_plan(), stall_first=False, refuse={'NvidiaTeslaT4'})
        results, _, _ = self.run_with(client)
        self.assertEqual(client.machines, ['NvidiaTeslaT4', 'NvidiaL4X1'])
        self.assertTrue(all(r['code'] == 0 for r in results))
        with self.assertRaisesRegex(RuntimeError, 'accepted none of the GPU types: T4 x2: .*not available'):
            self.run_with(QueueKaggle(small_plan(), refuse=set(K.MACHINES)))

    def test_an_earlier_run_left_in_the_queue_is_removed_first(self):
        earlier = ['someone/jove-3d-20261129-122404-311f29', 'someone/my-other-notebook']
        client = QueueKaggle(small_plan(), stall_first=False, earlier=earlier)
        self.run_with(client)
        self.assertEqual(client.deleted[0], (earlier[0], True))      # a stopped job's run, still queued
        self.assertNotIn((earlier[1], True), client.deleted)         # never anything that is not a Studio render

    def test_an_earlier_run_still_rendering_is_removed_first(self):
        earlier = 'someone/jove-3d-20261129-152608-632b50-3'
        client = QueueKaggle(small_plan(), stall_first=False, earlier=[earlier])
        queued = client.kernels_status
        client.kernels_status = lambda ref: (types.SimpleNamespace(status=Status('RUNNING'), failure_message='')
                                             if ref == earlier else queued(ref))
        results, _, _ = self.run_with(client)
        self.assertEqual(client.deleted[0], (earlier, True))         # a timed-out job's run, still using GPU time
        self.assertTrue(all(r['code'] == 0 for r in results))

    def test_a_machine_without_a_working_gpu_is_dropped_and_the_next_gpu_type_tried(self):
        client = QueueKaggle(small_plan(), stall_first=False)
        rendered = client.kernels_output

        def output(ref, path, force=False, page_token=None):
            if ref == client.refs[0]:                                # the first machine came without a usable GPU
                (Path(path) / K.NO_GPU).write_text(json.dumps({'reason': 'this Kaggle machine has no graphics card'}))
                return [], ''
            return rendered(ref, path, force, page_token)

        client.kernels_output = output
        results, frames, _ = self.run_with(client)
        self.assertEqual(client.machines, ['NvidiaTeslaT4', 'NvidiaL4X1'])
        self.assertIn((client.refs[0], True), client.deleted)
        self.assertTrue(all(r['code'] == 0 for r in results))
        self.assertEqual(len(frames), len(client.plan['steps']))
        client = QueueKaggle(small_plan(), stall_first=False)
        client.kernels_output = lambda ref, path, force=False, page_token=None: (
            (Path(path) / K.NO_GPU).write_text('{"reason": "Blender could not use any graphics card"}'), ([], ''))[1]
        with self.assertRaisesRegex(RuntimeError, 'no working GPU: .*Blender could not use'):
            self.run_with(client)
        self.assertEqual(client.machines, list(K.MACHINES))          # every GPU type tried once, then a clear error

    def test_a_run_past_the_time_limit_is_cancelled_on_kaggle(self):
        client = FakeKaggle(small_plan())
        client.kernels_status = lambda ref: types.SimpleNamespace(status=Status('RUNNING'), failure_message='')
        with self.assertRaises(TimeoutError):
            self.run_with(client, timeout=0.05)
        self.assertEqual(client.deleted, [(client.metadata['id'], True)])

    def test_refused_push_and_failed_shots_are_reported(self):
        with self.assertRaisesRegex(RuntimeError, 'GPU quota'):
            self.run_with(FakeKaggle(small_plan(), push_error='Weekly GPU quota used up'))
        client = FakeKaggle(small_plan(), shot_code=1)
        results, _, _ = self.run_with(client)
        self.assertTrue(all(r['code'] == 1 for r in results))
        self.assertEqual(client.deleted, [])                        # kept on Kaggle for its logs
        client = FakeKaggle(small_plan(), finish='ERROR')
        client.kernels_output = lambda ref, path, force=False, page_token=None: ([], '')   # nothing came back
        results, frames, _ = self.run_with(client)
        self.assertEqual(frames, [])
        self.assertTrue(all(r['code'] == 'missing' and 'error' in r['error'] for r in results))

    def test_new_api_token_signs_in_and_a_failed_sign_in_is_a_clear_error(self):
        seen = {}

        class FakeApi:
            fail = False

            def authenticate(self):
                seen['token'] = os.environ.get('KAGGLE_API_TOKEN')
                if FakeApi.fail:
                    raise SystemExit(1)

        module = types.ModuleType('kaggle.api.kaggle_api_extended')
        module.KaggleApi = FakeApi
        fakes = {'kaggle': types.ModuleType('kaggle'), 'kaggle.api': types.ModuleType('kaggle.api'),
                 'kaggle.api.kaggle_api_extended': module}
        with mock.patch.dict(sys.modules, fakes), mock.patch.dict(os.environ, {}):
            K.api({'KAGGLE_API_TOKEN': '  KGAT_example  '})
            self.assertEqual(seen['token'], 'KGAT_example')
            FakeApi.fail = True
            with self.assertRaisesRegex(RuntimeError, 'KAGGLE_API_TOKEN'):
                K.api({'KAGGLE_API_TOKEN': 'KGAT_example'})


class Block:
    """An import finder that makes the named top-level modules unimportable, as on a host that lacks them."""

    def __init__(self, *names):
        self.names = set(names)

    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in self.names:
            raise ModuleNotFoundError(f'No module named {name!r}', name=name)
        return None


def fake_kaggle(folder, first_line=''):
    """A stand-in kaggle package on disk whose client module runs `first_line` before defining KaggleApi."""
    (folder / 'kaggle' / 'api').mkdir(parents=True, exist_ok=True)
    (folder / 'kaggle' / '__init__.py').write_text('', encoding='utf-8')
    (folder / 'kaggle' / 'api' / '__init__.py').write_text('', encoding='utf-8')
    (folder / 'kaggle' / 'api' / 'kaggle_api_extended.py').write_text(f'{first_line}\nclass KaggleApi:\n    pass\n',
                                                                       encoding='utf-8')


OK = types.SimpleNamespace(returncode=0, stdout='', stderr='')


class KaggleTool(unittest.TestCase):
    """Loading Kaggle's client on a host that lacks it, or lacks a helper it imports (six, in kaggle 2.2.5)."""

    def host(self, *missing):
        """Isolated imports for one test: the named modules are unimportable until a fake install provides them."""
        blocker = Block(*missing)
        for patch in (mock.patch.dict(sys.modules), mock.patch.object(sys, 'meta_path', [blocker] + sys.meta_path),
                      mock.patch.object(sys, 'path', list(sys.path))):
            patch.start()
            self.addCleanup(patch.stop)
        for name in [n for n in sys.modules if n.split('.')[0] in {'kaggle', *missing}]:
            del sys.modules[name]
        folder = Path(self.enterContext(TemporaryDirectory()))
        return blocker, folder

    def installs(self, blocker, calls):
        """A fake installer: records each package and makes it importable from the --target folder."""
        def run(command, **kwargs):
            if '--target' not in command:                            # "is pip there?" check
                return OK
            package, target = command[-1], Path(command[command.index('--target') + 1])
            calls.append(package)
            if package.startswith('kaggle'):
                fake_kaggle(target)
                blocker.names.discard('kaggle')
            else:
                target.mkdir(parents=True, exist_ok=True)
                (target / f'{package}.py').write_text('', encoding='utf-8')
                blocker.names.discard(package)
            return OK
        return run

    def test_missing_client_is_installed_once_into_a_temporary_folder(self):
        blocker, folder = self.host('kaggle')
        calls = []
        found = K.load_kaggle(log=lambda m: None, target=folder / 'packages', run=self.installs(blocker, calls))
        self.assertEqual(found.__name__, 'KaggleApi')
        self.assertEqual(calls, ['kaggle>=2.2,<3'])

    def test_a_missing_helper_like_six_is_installed_and_the_client_loads(self):
        blocker, folder = self.host('six')                        # the client is there, six is not: the real failure
        fake_kaggle(folder / 'site', 'import six')
        sys.path.insert(0, str(folder / 'site'))
        calls = []
        found = K.load_kaggle(log=lambda m: None, target=folder / 'packages', run=self.installs(blocker, calls))
        self.assertEqual(found.__name__, 'KaggleApi')
        self.assertEqual(calls, ['six'])

    def test_unknown_modules_are_never_installed_and_other_problems_name_the_versions(self):
        _, folder = self.host()
        never = lambda *a, **k: self.fail('should not install')
        fake_kaggle(folder / 'unknown', 'import leftpad_lookalike')
        sys.path.insert(0, str(folder / 'unknown'))
        with self.assertRaisesRegex(RuntimeError, r"No module named 'leftpad_lookalike' \(kaggle (missing|[\d.]+), kagglesdk"):
            K.load_kaggle(log=lambda m: None, target=folder / 'packages', run=never)
        sys.path.remove(str(folder / 'unknown'))
        for name in [n for n in sys.modules if n.split('.')[0] == 'kaggle']:
            del sys.modules[name]
        fake_kaggle(folder / 'broken', 'from json import does_not_exist')
        sys.path.insert(0, str(folder / 'broken'))
        with self.assertRaisesRegex(RuntimeError, r"cannot import name 'does_not_exist'.*\(kaggle"):
            K.load_kaggle(log=lambda m: None, target=folder / 'packages', run=never)

    def test_a_failed_install_says_why(self):
        refused = types.SimpleNamespace(returncode=1, stdout='', stderr='ERROR: No matching distribution found for kaggle')
        seen = []

        def no_pip_then_refused(command, **kwargs):                  # no pip: ensurepip is tried, then the install
            seen.append(command[1:4])
            return refused

        _, folder = self.host('kaggle')
        with mock.patch.object(K.shutil, 'which', lambda name: None):
            with self.assertRaisesRegex(RuntimeError, 'could not be installed here: .*No matching distribution'):
                K.load_kaggle(log=lambda m: None, target=folder, run=no_pip_then_refused)
        self.assertEqual([c[1] for c in seen], ['pip', 'ensurepip', 'pip'])


class Queue(unittest.TestCase):
    def test_output_style_travels_with_the_job_and_changes_its_fingerprint(self):
        from pipeline.job_queue import SAFE_CONFIG
        self.assertIn('OUTPUT_STYLE', SAFE_CONFIG)
        for secret in ('KAGGLE_KEY', 'KAGGLE_API_TOKEN'):          # credentials stay in worker memory
            self.assertNotIn(secret, SAFE_CONFIG)


class Checks(unittest.TestCase):
    def test_failed_and_short_renders_are_reported(self):
        plan = small_plan()
        a, b, c = plan['steps']
        results = [dict(id=a['id'], code=0, frames=a['frames']), dict(id=b['id'], code=1, frames=0, error='Traceback'),
                   dict(id=c['id'], code=0, frames=c['frames'] - 10)]
        issues = J.technical_checks(plan, results, dict(frames=plan['frames']))
        self.assertEqual(len(issues), 2)
        self.assertIn('did not render', issues[0]['issue'])
        self.assertIn('rendered', issues[1]['issue'])


if __name__ == '__main__':
    unittest.main()
