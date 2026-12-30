import argparse
import torch
import torchaudio
from torchaudio.models.decoder import ctc_decoder, download_pretrained_files
from transformers import Wav2Vec2ForCTC

TARGET_SR = 16000
HF_SPECIAL_TOKENS = 4

def to_decoder_vocab(logits: torch.Tensor) -> torch.Tensor:
    blank = logits[..., :1]
    letters = logits[..., HF_SPECIAL_TOKENS:]
    return torch.cat([blank, letters], dim=-1)

def normalize_batch(waveforms: torch.Tensor) -> torch.Tensor:
    mean = waveforms.mean(dim=1, keepdim=True)
    std = waveforms.std(dim=1, keepdim=True)
    return (waveforms - mean) / (std + 1e-7)

def transcribe_audio(audio_path: str, weights_path: str = "best_ssl_ctc.pt") -> str:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    vocab = [ch.lower() for ch in bundle.get_labels()]

    # Загрузка сохранённой модели
    model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h")
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model = model.to(device)
    model.eval()

    # Декодер с языковой моделью (идентичный ноутбуку)
    lm_files = download_pretrained_files("librispeech-4-gram")
    decoder = ctc_decoder(
        lexicon=lm_files.lexicon,
        tokens=vocab,
        lm=lm_files.lm,
        nbest=1,
        beam_size=50,
        lm_weight=1.5,
        word_score=-0.5,
        blank_token="-",
        sil_token="|",
        unk_word="<unk>",
    )

    # Загрузка и предобработка аудио
    waveform, sr = torchaudio.load(audio_path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != TARGET_SR:
        waveform = torchaudio.functional.resample(waveform, sr, TARGET_SR)

    norm_wav = normalize_batch(waveform).to(device)
    attn_mask = torch.ones_like(norm_wav, dtype=torch.long, device=device)

    with torch.no_grad():
        logits = model(input_values=norm_wav, attention_mask=attn_mask).logits
        decoder_logits = to_decoder_vocab(logits)
        emissions = torch.log_softmax(decoder_logits.cpu(), dim=-1)
        beam_results = decoder(emissions)

    words = beam_results[0][0].words
    return " ".join(words).lower().strip()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ASR-скрипт распознавания фрагмента лекции")
    parser.add_argument("audio_path", type=str, help="Путь к аудиофайлу (.wav / .flac)")
    parser.add_argument("--weights", type=str, default="best_ssl_ctc.pt", help="Путь к весам модели")
    args = parser.parse_args()

    text = transcribe_audio(args.audio_path, args.weights)
    print(f"Распознанный текст: {text}")
