"""Preload model assets using the actual runtime APIs, not guessed repository files."""
import os

from app.core import ROOT

if __name__ == '__main__':
    from huggingface_hub import hf_hub_download
    target = ROOT / 'models'
    target.mkdir(exist_ok=True)
    model = hf_hub_download('Qwen/Qwen3-8B-GGUF', 'Qwen3-8B-Q4_K_M.gguf', local_dir=target)
    print(f'Translation model: {model}')
    # ONNX CPU warm-up downloads default VieNeu-TTS v3 assets without reserving GPU.
    from vieneu import Vieneu
    mode = os.getenv('TTS_MODE', 'v3turbo').strip() or 'v3turbo'
    precision = os.getenv('TTS_PRECISION', '').strip()
    tts_kwargs = {'mode': mode, 'backend': 'onnx'}
    if precision:
        tts_kwargs['precision'] = precision
    tts = Vieneu(**tts_kwargs)
    tts.infer('Xin chào.', voice=os.getenv('TTS_VOICE', 'Hải Đăng'))
    print(f'VieNeu-TTS v3 ({mode}, onnx) CPU assets cached. Whisper downloads on first use.')
