import os
import time

# You need an external huggingface token unless you want to be rate limited
with open("tokens.txt") as f:
    os.environ["HF_TOKEN"] = f.read().strip()

import gc
import json
import math
from datetime import datetime

import matplotlib
matplotlib.use("Agg")  # render to file, no window needed
import matplotlib.pyplot as plt
from faster_whisper import WhisperModel

import fleurs
import whisper # Local whisper code

# ---------------------------------------------------------------- configuration

MODELS = ["tiny", "base", "small", "medium"]

# FLEURS code -> display name. The Whisper code is the part before "_".
LANGUAGES = {
    "sv_se": "Swedish",
    "en_us": "English",
    "hi_in": "Hindi",
    "es_419": "Spanish",
    "ar_eg": "Arabic",
    "fr_fr": "French",
}

SHORTER_THAN = 7   # seconds
LONGER_THAN = 14   # seconds

DEVICE = "cuda"
COMPUTE_TYPE = "int8"

RESULTS_ROOT = "results"


def clean_for_json(obj):
    """json can't represent NaN in standard JSON, so store it as null."""
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if isinstance(obj, dict):
        return {k: clean_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean_for_json(v) for v in obj]
    return obj


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean_for_json(data), f, ensure_ascii=False, indent=2)


def summarize(results: dict) -> dict:
    """Everything in a result dict except the long per-clip list."""
    summary = {k: v for k, v in results.items() if k != "clips"}
    summary["num_clips"] = len(results["clips"])
    return summary


SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",
                 "#ee7fac", "#008a17", "#7d5cd6", "#d63b3b"]
TEXT_PRIMARY = "#1f1f1f"
TEXT_SECONDARY = "#6b6b6b"
GRID = "#e4e4e4"


def _style_axis(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_metric(summary_rows, metric, ylabel, title, path, scale=1.0):
    """
    Grouped bar chart: languages on the x axis, one bar per model,
    one panel per clip subset (short / long).
    """
    models = [m for m in MODELS if any(r["model"] == m for r in summary_rows)]
    langs = [l for l in LANGUAGES if any(r["language"] == l for r in summary_rows)]
    subsets = [("short", f"Clips ≤ {SHORTER_THAN} s"), ("long", f"Clips ≥ {LONGER_THAN} s")]

    lookup = {(r["model"], r["language"], r["subset"]): r for r in summary_rows}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    group_width = 0.8
    bar_width = group_width / len(models)

    for ax, (subset, subset_title) in zip(axes, subsets):
        for i, model in enumerate(models):
            xs, ys = [], []
            for j, lang in enumerate(langs):
                row = lookup.get((model, lang, subset))
                value = row.get(metric) if row else None
                if value is None or (isinstance(value, float) and math.isnan(value)):
                    continue
                xs.append(j - group_width / 2 + bar_width * (i + 0.5))
                ys.append(value * scale)
            ax.bar(xs, ys, width=bar_width, color=SERIES_COLORS[i % len(SERIES_COLORS)],
                   edgecolor="white", linewidth=1.5, label=model)

        ax.set_xticks(range(len(langs)))
        ax.set_xticklabels([LANGUAGES[l] for l in langs], color=TEXT_PRIMARY)
        ax.set_title(subset_title, color=TEXT_PRIMARY, fontsize=11, loc="left")
        _style_axis(ax)

    axes[0].set_ylabel(ylabel, color=TEXT_SECONDARY)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Model", loc="upper right", ncol=len(models),
               frameon=False, labelcolor=TEXT_PRIMARY)
    fig.suptitle(title, x=0.01, ha="left", color=TEXT_PRIMARY, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved graph: {path}")


def make_graphs(summary_rows, run_dir):
    plot_metric(summary_rows, "wer", "Word error rate (%)",
                "Whisper word error rate by language and model (FLEURS train split)",
                os.path.join(run_dir, "wer_comparison.png"), scale=100)
    plot_metric(summary_rows, "avg_inference_time", "Average inference time per clip (s)",
                f"Whisper inference time by language and model ({DEVICE}, {COMPUTE_TYPE})",
                os.path.join(run_dir, "inference_time_comparison.png"))


def main():
    run_dir = os.path.join(RESULTS_ROOT, datetime.now().strftime("run_%Y-%m-%d_%H-%M-%S"))
    os.makedirs(run_dir, exist_ok=True)
    print(f"Saving results to {run_dir}")

    # Load each language once and reuse it for every model
    datasets = {}
    for lang in LANGUAGES:
        print(f"Loading FLEURS {lang} ...")
        datasets[lang] = fleurs.load_and_filter_dataset(SHORTER_THAN, LONGER_THAN, lang)

    summary_rows = []

    for model_name in MODELS:
        print(f"\nLoading Whisper model '{model_name}' ...")
        model = WhisperModel(model_size_or_path=model_name, device=DEVICE, compute_type=COMPUTE_TYPE)
        print("Running on:", model.model.device)

        for lang, (short_clips, long_clips) in datasets.items():
            whisper_lang = lang.split("_")[0]
            run_result = {
                "model": model_name,
                "language": lang,
                "language_name": LANGUAGES[lang],
                "whisper_language": whisper_lang,
                "device": DEVICE,
                "compute_type": COMPUTE_TYPE,
                "shorter_than_s": SHORTER_THAN,
                "longer_than_s": LONGER_THAN,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }

            for subset_name, subset in (("short", short_clips), ("long", long_clips)):
                results = whisper.evaluate_model_against_subset(model, subset, language=whisper_lang)
                whisper.print_results(f"{model_name} / {lang}", f"{subset_name} clips", results)
                run_result[subset_name] = results
                summary_rows.append({"model": model_name, "language": lang,
                                     "subset": subset_name, **summarize(results)})

            # One JSON per model/language combination, with all per-clip data
            save_json(run_result, os.path.join(run_dir, f"{model_name}_{lang}.json"))

            # Keep the summary up to date, so a crash halfway still leaves usable results
            save_json(summary_rows, os.path.join(run_dir, "summary.json"))

            # Small sleep to slightly reduce risk of overheating between languages affecting results
            time.sleep(1)
        # Free GPU memory before loading the next model
        del model
        gc.collect()

    make_graphs(summary_rows, run_dir)

if __name__ == "__main__":
    main()