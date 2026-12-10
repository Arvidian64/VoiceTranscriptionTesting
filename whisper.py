from faster_whisper import WhisperModel
import jiwer
import io
import os
import site
import time


def register_cuda_dlls():
    # Add pip-installed NVIDIA cuBLAS/cuDNN bin folders to the Windows DLL search path.
    # Install using command: pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
    for sp in site.getsitepackages():
        for lib in ("cublas", "cudnn", "cuda_runtime"):
            bin_dir = os.path.join(sp, "nvidia", lib, "bin")
            if os.path.isdir(bin_dir):
                os.add_dll_directory(bin_dir)
                os.environ["PATH"] = bin_dir + os.pathsep + os.environ["PATH"]

register_cuda_dlls()

text_transform = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemovePunctuation(),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
])

def evaluate_model_against_subset(model: WhisperModel, subset, language: str | None = None) -> dict:
    # Transcribes every clip in the subset and stores, per clip, the raw WER
    # components (substitutions, deletions, insertions, hits) and the inference time.
    # WER is then computed using these variables
    per_clip = []

    if len(subset) == 0:
        return {"wer": float("nan"), "clips": per_clip,
                "total_inference_time": 0.0, "avg_inference_time": float("nan")}

    for x, sample in enumerate(subset):
        audio_input = (
            io.BytesIO(sample["audio"]["bytes"])
            if sample["audio"].get("bytes") is not None
            else sample["audio"]["path"]
        )

        # transcribe() returns a lazy generator: the actual decoding happens while
        # the segments are iterated, so the join must be inside the timed block.
        start = time.perf_counter()
        segments, _ = model.transcribe(audio_input, language=language, vad_filter=False)
        predicted_text = " ".join(seg.text.strip() for seg in segments)
        inference_time = time.perf_counter() - start

        ref_norm = text_transform(sample["transcription"])
        hyp_norm = text_transform(predicted_text)

        # An empty reference has no words to score against (avoids ZeroDivisionError)
        if not ref_norm.strip():
            print(f"Empty reference for clip {x}, skipped in WER")
            per_clip.append({"id": sample.get("id"), "inference_time": inference_time,
                             "substitutions": 0, "deletions": 0, "insertions": 0, "hits": 0,
                             "skipped": True})
            continue

        out = jiwer.process_words(ref_norm, hyp_norm)
        per_clip.append({
            "id": sample.get("id"),
            "reference": ref_norm,
            "hypothesis": hyp_norm,
            "substitutions": out.substitutions,
            "deletions": out.deletions,
            "insertions": out.insertions,
            "hits": out.hits,
            "inference_time": inference_time,
            "skipped": False,
        })

        if (x + 1) % 20 == 0:
            print(f"finished with {x + 1}/{len(subset)} clips")

    # Aggregate the raw counts across all clips
    S = sum(c["substitutions"] for c in per_clip)
    D = sum(c["deletions"] for c in per_clip)
    I = sum(c["insertions"] for c in per_clip)
    H = sum(c["hits"] for c in per_clip)
    n_ref_words = S + D + H
    wer = (S + D + I) / n_ref_words if n_ref_words > 0 else float("nan")

    # Timing covers every clip that went through the model, including skipped ones
    total_time = sum(c["inference_time"] for c in per_clip)
    avg_time = total_time / len(per_clip)

    return {
        "wer": wer,
        "substitutions": S,
        "deletions": D,
        "insertions": I,
        "hits": H,
        "reference_words": n_ref_words,
        "total_inference_time": total_time,
        "avg_inference_time": avg_time,
        "clips": per_clip,
    }

def print_results(language: str, subset_name: str, results: dict):
    print(f"\n=== {language} | {subset_name} ===")
    print(f"Clips:              {len(results['clips'])}")
    if "reference_words" in results:
        print(f"Reference words:    {results['reference_words']}")
        print(f"S / D / I / H:      {results['substitutions']} / {results['deletions']} / "
              f"{results['insertions']} / {results['hits']}")
    print(f"WER:                {results['wer']:.4f}")
    print(f"Total inference:    {results['total_inference_time']:.2f} s")
    print(f"Average per clip:   {results['avg_inference_time']:.3f} s")

def main():
    import fleurs

    # You need an external huggingface token unless you want to be rate limited
    with open("tokens.txt") as f:
        token = f.read().strip()

    fleurs.os.environ["HF_TOKEN"] = token

    language = "en_us"
    short_clips, long_clips = fleurs.load_and_filter_dataset(7, 14, language)

    # stt = sound-to-text
    # Note: vad_filter is an argument to transcribe(), not to the WhisperModel constructor
    stt_model = WhisperModel(model_size_or_path="tiny", device="cuda", compute_type="int8")

    # FLEURS codes are like "en_us"; Whisper wants the ISO code "en"
    whisper_lang = language.split("_")[0]

    short_results = evaluate_model_against_subset(stt_model, short_clips, language=whisper_lang)
    print_results(language, "short clips", short_results)

    long_results = evaluate_model_against_subset(stt_model, long_clips, language=whisper_lang)
    print_results(language, "long clips", long_results)


if __name__ == "__main__":
    main()
