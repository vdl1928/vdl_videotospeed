import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
from fastapi.testclient import TestClient

from tests.support import core
from app.main import app


class AuthAndPipelineApiTests(unittest.TestCase):
    def setUp(self):
        core.init_db()
        with core.db() as c:
            c.execute('DELETE FROM projects')
        cfg_file = core.DATA / 'pipeline_api.json'
        if cfg_file.exists():
            cfg_file.unlink()
        self.client = TestClient(app)

    def tearDown(self):
        cfg_file = core.DATA / 'pipeline_api.json'
        if cfg_file.exists():
            cfg_file.unlink()

    def test_cookie_login_me_and_logout(self):
        # Unauthenticated
        self.assertEqual(self.client.get('/api/auth/me').json()['authenticated'], False)
        self.assertEqual(self.client.get('/api/projects').status_code, 401)
        # Index page still loads so Login UI can render
        self.assertEqual(self.client.get('/').status_code, 200)

        # Wrong password
        r_bad = self.client.post('/api/auth/login', json={'username': 'admin', 'password': 'wrong'})
        self.assertEqual(r_bad.status_code, 401)

        # Correct password sets session cookie
        r_ok = self.client.post('/api/auth/login', json={'username': 'admin', 'password': 'test-password'})
        self.assertEqual(r_ok.status_code, 200)
        self.assertEqual(self.client.get('/api/auth/me').json()['authenticated'], True)
        self.assertEqual(self.client.get('/api/projects').status_code, 200)

        # Logout clears cookie
        self.assertEqual(self.client.post('/api/auth/logout').status_code, 200)
        self.assertEqual(self.client.get('/api/auth/me').json()['authenticated'], False)
        self.assertEqual(self.client.get('/api/projects').status_code, 401)

    def test_pipeline_api_settings_crud_and_key_preservation(self):
        self.client.auth = ('admin', 'test-password')
        r = self.client.get('/api/settings/pipeline-apis')
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertFalse(data['stt']['enabled'])
        self.assertTrue(data['stt']['fallback_local'])
        self.assertFalse(data['translate']['enabled'])
        self.assertTrue(data['translate']['fallback_local'])

        r_put = self.client.put('/api/settings/pipeline-apis', json={
            'stt': {
                'enabled': True,
                'base_url': 'https://api.openai.com/v1',
                'api_key': 'sk-stt-secret-1234',
                'model': 'whisper-1',
                'fallback_local': True,
            },
            'translate': {
                'enabled': True,
                'base_url': 'https://api.openai.com/v1',
                'api_key': 'sk-tr-secret-5678',
                'model': 'gpt-4o-mini',
                'fallback_local': False,
            },
        })
        self.assertEqual(r_put.status_code, 200)
        saved = r_put.json()
        self.assertTrue(saved['stt']['enabled'])
        self.assertTrue(saved['stt']['has_api_key'])
        self.assertEqual(saved['translate']['fallback_local'], False)

        # Updating without resending api_key preserves existing key when keep_api_key=True
        r_keep = self.client.put('/api/settings/pipeline-apis', json={
            'stt': {
                'enabled': True,
                'base_url': 'https://api.groq.com/openai/v1',
                'api_key': '',
                'keep_api_key': True,
                'model': 'whisper-large-v3',
                'fallback_local': True,
            },
        })
        self.assertEqual(r_keep.status_code, 200)
        raw = core.get_pipeline_apis()
        self.assertEqual(raw['stt']['api_key'], 'sk-stt-secret-1234')
        self.assertEqual(raw['stt']['base_url'], 'https://api.groq.com/openai/v1')

    def test_stt_api_and_fallback_to_local(self):
        from app.model_worker import transcribe
        self.client.auth = ('admin', 'test-password')
        pid = self.client.post('/api/projects', files={'file': ('a.mp4', b'v', 'video/mp4')}).json()['id']
        p = core.folder(pid)
        core.create_silent_wav(p / 'stt.wav', 2.0)

        core.save_pipeline_apis({
            'stt': {
                'enabled': True,
                'base_url': 'https://api.openai.com/v1',
                'api_key': 'sk-test',
                'model': 'whisper-1',
                'fallback_local': True,
            }
        })

        fake_local = MagicMock()
        fake_local.transcribe.return_value = ([SimpleNamespace(start=0.0, end=1.5, text='Fallback local text')], None)

        with patch('app.model_worker.run') as mock_run, \
             patch('app.model_worker.duration', return_value=2.0), \
             patch('app.model_worker.transcribe_chunk_openai', side_effect=RuntimeError('API down')), \
             patch('app.model_worker.load_stt', return_value=fake_local) as mock_load:
            mock_run.side_effect = lambda cmd: core.create_silent_wav(p / 'chunk.wav', 2.0)
            transcribe(pid)

        mock_load.assert_called_once()
        segs = core.read_json(p / 'segments.json')
        self.assertEqual(segs[0]['source'], 'Fallback local text')

    def test_translate_api_fallback_and_no_fallback(self):
        from app.translate import translate
        self.client.auth = ('admin', 'test-password')
        pid = self.client.post('/api/projects', files={'file': ('b.mp4', b'v', 'video/mp4')}).json()['id']
        p = core.folder(pid)
        core.write_json(p / 'segments.json', [{'id': 'seg_00001', 'start': 0, 'end': 2, 'source': 'Hello', 'translation': ''}])

        # 1. Fallback disabled -> raises error when API fails
        core.save_pipeline_apis({
            'translate': {
                'enabled': True,
                'base_url': 'https://api.openai.com/v1',
                'api_key': 'sk-test',
                'model': 'gpt-4o-mini',
                'fallback_local': False,
            }
        })
        with patch('app.translate.OpenAIChatAdapter.post', side_effect=httpx.ConnectError('down')):
            with self.assertRaises(RuntimeError):
                translate(pid)

        # 2. Fallback enabled -> seamlessly switches to local engine()
        core.save_pipeline_apis({
            'translate': {
                'enabled': True,
                'base_url': 'https://api.openai.com/v1',
                'api_key': 'sk-test',
                'model': 'gpt-4o-mini',
                'fallback_local': True,
            }
        })
        fake_resp = MagicMock()
        fake_resp.raise_for_status.return_value = None
        fake_resp.json.return_value = {
            'choices': [{'message': {'content': json.dumps({'translations': [{'id': 'seg_00001', 'text': 'Xin chào local'}]})}}]
        }
        fake_local_client = MagicMock()
        fake_local_client.post.return_value = fake_resp

        class _FakeEngine:
            def __enter__(self): return fake_local_client
            def __exit__(self, *a): pass

        with patch('app.translate.OpenAIChatAdapter.post', side_effect=httpx.ConnectError('down')), \
             patch('app.translate.engine', return_value=_FakeEngine()):
            translate(pid)

        segs = core.read_json(p / 'segments.json')
        self.assertEqual(segs[0]['translation'], 'Xin chào local')

    def test_detect_openai_context_length_and_default_256k(self):
        from app.translate import detect_openai_context_length, OpenAIChatAdapter

        # 1. Provider exposes context_length (e.g. OpenRouter / LM Studio)
        resp_ctx = MagicMock()
        resp_ctx.raise_for_status.return_value = None
        resp_ctx.json.return_value = {'data': [{'id': 'gemini-2.5-flash', 'context_length': 1048576}]}
        with patch('app.translate.httpx.get', return_value=resp_ctx):
            ctx, detected = detect_openai_context_length('https://openrouter.ai/api/v1', 'sk-x', 'gemini-2.5-flash')
        self.assertTrue(detected)
        self.assertEqual(ctx, 1048576)

        # 2. Provider exposes max_model_len (vLLM)
        resp_vllm = MagicMock()
        resp_vllm.raise_for_status.return_value = None
        resp_vllm.json.return_value = {'data': [{'id': 'qwen3-8b', 'max_model_len': 65536}]}
        with patch('app.translate.httpx.get', return_value=resp_vllm):
            ctx, detected = detect_openai_context_length('http://localhost:8000/v1', '', 'qwen3-8b')
        self.assertTrue(detected)
        self.assertEqual(ctx, 65536)

        # 3. Standard OpenAI /models without context_length -> defaults to 262144 (256k)
        resp_openai = MagicMock()
        resp_openai.raise_for_status.return_value = None
        resp_openai.json.return_value = {'data': [{'id': 'gpt-4o-mini', 'object': 'model'}]}
        with patch('app.translate.httpx.get', return_value=resp_openai):
            ctx, detected = detect_openai_context_length('https://api.openai.com/v1', 'sk-x', 'gpt-4o-mini')
        self.assertFalse(detected)
        self.assertEqual(ctx, 262144)

        # 4. Adapter scales batch_size and max_tokens from 256k context
        adapter = OpenAIChatAdapter('https://api.openai.com/v1', 'sk-x', 'gpt-4o-mini', context_length=262144, batch_size=0)
        self.assertEqual(adapter.batch_size, 80)
        self.assertGreaterEqual(adapter.max_tokens, 9600)
        adapter.close()


if __name__ == '__main__':
    unittest.main()
