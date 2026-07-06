#!/usr/bin/env python3

"""
Image model training pipeline (SDXL / Flux / Z-Image / Qwen-Image).
"""

import argparse
import asyncio
import os
import subprocess
import sys
import re
import threading
import time
import yaml
import toml

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.append(project_root)

import core.constants as cst
import trainer.constants as train_cst
import trainer.utils.training_paths as train_paths
from core.config.config_handler import save_config, save_config_toml
from core.dataset.prepare_diffusion_dataset import prepare_dataset
from core.models.utility_models import ImageModelType
from trainer.utils.style_detection import detect_styles_in_prompts
from trainer.utils.category_detection import read_caption_prompts, detect_image_category, zayden_detect_trigger
from core.zayden_recipe import zayden_build_recipe, zayden_build_aitoolkit_config
from core.zayden_dedup import dedup_dataset
from auto_caption import auto_caption_dataset


def get_model_path(path: str) -> str:
    if os.path.isdir(path):
        files = [f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))]
        if len(files) == 1 and files[0].endswith(".safetensors"):
            return os.path.join(path, files[0])
    return path


def count_images_in_directory(directory_path: str) -> int:
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif'}
    count = 0
    
    try:
        if not os.path.exists(directory_path):
            print(f"Directory not found: {directory_path}", flush=True)
            return 0
        
        for root, dirs, files in os.walk(directory_path):
            for file in files:
                if file.startswith('.'):
                    continue
                
                _, ext = os.path.splitext(file.lower())
                if ext in image_extensions:
                    count += 1
    except Exception as e:
        print(f"Error counting images in directory: {e}", flush=True)
        return 0
    
    return count



def create_config(task_id, model_path, model_name, model_type, expected_repo_name, trigger_word: str | None = None, category: str | None = None):
    """Get the training data directory"""
    train_data_dir = train_paths.get_image_training_images_dir(task_id)

    """Create the diffusion config file"""
    config_template_path, is_style = train_paths.get_image_training_config_template_path(model_type, train_data_dir)

    is_ai_toolkit = model_type in [ImageModelType.Z_IMAGE.value, ImageModelType.QWEN_IMAGE.value, ImageModelType.KREA2.value]

    dataset_size = 0
    if os.path.exists(train_data_dir):
        dataset_size = count_images_in_directory(train_data_dir)

    if is_ai_toolkit:
        # Generate the ai-toolkit config (adaptive step budget) instead of reading
        # a frozen per-arch YAML template.
        config = zayden_build_aitoolkit_config(model_type, dataset_size, category=category)
        if 'config' in config and 'process' in config['config']:
            for process in config['config']['process']:
                if 'model' in process:
                    process['model']['name_or_path'] = model_path
                    if 'training_folder' in process:
                        output_dir = train_paths.get_checkpoints_output_path(task_id, expected_repo_name or "output")
                        if not os.path.exists(output_dir):
                            os.makedirs(output_dir, exist_ok=True)
                        process['training_folder'] = output_dir
                
                if 'datasets' in process:
                    for dataset in process['datasets']:
                        dataset['folder_path'] = train_data_dir

                if trigger_word:
                    process['trigger_word'] = trigger_word
        
        config_path = os.path.join(train_cst.IMAGE_CONTAINER_CONFIG_SAVE_PATH, f"{task_id}.yaml")
        save_config(config, config_path)
        print(f"Created ai-toolkit config at {config_path}", flush=True)
        return config_path
    else:
        with open(config_template_path, "r") as file:
            config = toml.load(file)

        # Recipe: assemble the per-task training plan (epochs, batch, LR, optimizer,
        # scheduler, regularisation, LoRA capacity) from base model + style/subject
        # shape + dataset-size bucket. Falls back to safe rank-32 defaults on unseen
        # / anonymised base models instead of crashing on a missing lookup key.
        recipe = zayden_build_recipe(model_type, model_name, is_style, dataset_size,
                                     category=category, trigger_word=trigger_word,
                                     train_data_dir=train_data_dir)
        for key, value in recipe.items():
            config[key] = value
        size_config_loaded = bool(recipe)

        config["pretrained_model_name_or_path"] = model_path
        config["train_data_dir"] = train_data_dir
        output_dir = train_paths.get_checkpoints_output_path(task_id, expected_repo_name)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        config["output_dir"] = output_dir

        if dataset_size > 0 and not size_config_loaded:
             print(f"Warning: No size-specific configuration (xs/s/m/l/xl) found for model '{model_name}' with {dataset_size} images. Using model defaults.", flush=True)

        # Let the recipe own caption_dropout_rate (subject path sets 0.2, the
        # winner-confirmed value); fall back to 0.1 only when the recipe is silent.
        config.setdefault("caption_dropout_rate", 0.1)

        config_path = os.path.join(train_cst.IMAGE_CONTAINER_CONFIG_SAVE_PATH, f"{task_id}.toml")
        save_config_toml(config, config_path)
        print(f"Created config at {config_path}", flush=True)
        return config_path


def run_training(model_type, config_path):
    print(f"Starting training with config: {config_path}", flush=True)

    is_ai_toolkit = model_type in [ImageModelType.Z_IMAGE.value, ImageModelType.QWEN_IMAGE.value, ImageModelType.KREA2.value]
    
    if is_ai_toolkit:
        training_command = [
            "python3",
            "/app/ai-toolkit/run.py",
            config_path
        ]
    else:
        if model_type == "sdxl":
            training_command = [
                "accelerate", "launch",
                "--dynamo_backend", "no",
                "--dynamo_mode", "default",
                "--mixed_precision", "bf16",
                "--num_processes", "1",
                "--num_machines", "1",
                "--num_cpu_threads_per_process", "2",
                f"/app/sd-script/{model_type}_train_network.py",
                "--config_file", config_path
            ]
        elif model_type == "flux":
            training_command = [
                "accelerate", "launch",
                "--dynamo_backend", "no",
                "--dynamo_mode", "default",
                "--mixed_precision", "bf16",
                "--num_processes", "1",
                "--num_machines", "1",
                "--num_cpu_threads_per_process", "2",
                f"/app/sd-scripts/{model_type}_train_network.py",
                "--config_file", config_path
            ]

    try:
        print("Starting training subprocess...\n", flush=True)
        process = subprocess.Popen(
            training_command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        for line in process.stdout:
            print(line, end="", flush=True)

        return_code = process.wait()
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, training_command)

        print("Training subprocess completed successfully.", flush=True)

    except subprocess.CalledProcessError as e:
        print("Training subprocess failed!", flush=True)
        print(f"Exit Code: {e.returncode}", flush=True)
        print(f"Command: {' '.join(e.cmd) if isinstance(e.cmd, list) else e.cmd}", flush=True)
        raise RuntimeError(f"Training subprocess failed with exit code {e.returncode}")

async def main():
    print("---STARTING IMAGE TRAINING SCRIPT---", flush=True)
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Image Model Training Script")
    parser.add_argument("--task-id", required=True, help="Task ID")
    parser.add_argument("--model", required=True, help="Model name or path")
    parser.add_argument("--dataset-zip", required=True, help="Link to dataset zip file")
    parser.add_argument("--model-type", required=True, choices=["sdxl", "flux", "qwen-image", "z-image", "krea2"], help="Model type")
    parser.add_argument("--expected-repo-name", help="Expected repository name")
    parser.add_argument("--trigger-word", help="Trigger word for the training")
    parser.add_argument("--hours-to-complete", type=float, required=True, help="Number of hours to complete the task")
    args = parser.parse_args()

    os.makedirs(train_cst.IMAGE_CONTAINER_CONFIG_SAVE_PATH, exist_ok=True)
    os.makedirs(train_cst.IMAGE_CONTAINER_IMAGES_PATH, exist_ok=True)

    model_path = train_paths.get_image_base_model_path(args.model)

    print("Preparing dataset...", flush=True)

    prepare_dataset(
        training_images_zip_path=train_paths.get_image_training_zip_save_path(args.task_id),
        training_images_repeat=cst.DIFFUSION_SDXL_REPEATS if args.model_type == ImageModelType.SDXL.value else cst.DIFFUSION_FLUX_REPEATS,
        instance_prompt=cst.DIFFUSION_DEFAULT_INSTANCE_PROMPT,
        class_prompt=cst.DIFFUSION_DEFAULT_CLASS_PROMPT,
        job_id=args.task_id,
        output_dir=train_cst.IMAGE_CONTAINER_IMAGES_PATH
    )

    train_data_dir = train_paths.get_image_training_images_dir(args.task_id)
    # Perceptual near-duplicate removal BEFORE captioning: a duplicated synthetic
    # frame otherwise gets the full per-image repeat weight and the LoRA memorises
    # it (the overfitting the pixel-L2 metric punishes). Removing redundant copies
    # first also reclaims caption + overhead time. Fully guarded — never break a run.
    try:
        _dd = dedup_dataset(train_data_dir)
        if _dd.get("n_removed"):
            print(f"[dedup] removed {_dd['n_removed']} near-duplicate images "
                  f"({_dd['n_before']}->{_dd['n_after']}, dup_rate={_dd['dup_rate']})", flush=True)
        if _dd.get("note"):
            print(f"[dedup] {_dd['note']}", flush=True)
    except Exception as e:
        print(f"[dedup] skipped ({e})", flush=True)
    # Six-category detection (person/style/logo/social/design/product) drives both
    # the training config (via get_image_training_config_template_path) and the
    # caption mode below, from one shared detector.
    _caption_prompts = read_caption_prompts(train_data_dir)
    _styles = detect_styles_in_prompts([p.strip() for p in _caption_prompts])
    cat_str = detect_image_category(_caption_prompts, _styles)
    # A/B override: force the category label (e.g. baseline 'style' vs per-category
    # 'logo') on the same dataset. Unset in production -> detection runs normally.
    _forced_cat = os.getenv("ZAYDEN_FORCE_CATEGORY", "").strip().lower()
    if _forced_cat:
        print(f"[recipe] category override active", flush=True)
        cat_str = _forced_cat
    # Prefer a validator-sent trigger; otherwise recover it from the captions.
    trigger = args.trigger_word or zayden_detect_trigger(_caption_prompts)
    if trigger:
        src = "request" if args.trigger_word else "caption-detected"
        print(f"[trainer] trigger active (source: {src})", flush=True)
    # Text-encoder truncation window: SDXL/CLIP keeps 75 tokens, Flux/T5 keeps 220.
    # Z-Image/Qwen-Image/Krea 2 all condition on a Qwen3-VL text encoder, which
    # takes a far longer window than CLIP's 75 -- they used to silently fall
    # into the `else` branch below and get truncated to 75 tokens, discarding
    # most of the caption for every ai-toolkit model. ZAYDEN_QWEN_CAPTION_BUDGET
    # lets this be tuned per-arch without a code change once real numbers are
    # confirmed; 512 is a conservative default, comfortably under the 1024-token
    # window diffusers' own Qwen-Image pipeline pads prompts to.
    _QWEN_TE_FAMILY = {ImageModelType.Z_IMAGE.value, ImageModelType.QWEN_IMAGE.value, ImageModelType.KREA2.value}
    if args.model_type == ImageModelType.FLUX.value:
        _caption_budget = 220
    elif args.model_type in _QWEN_TE_FAMILY:
        _caption_budget = int(os.getenv("ZAYDEN_QWEN_CAPTION_BUDGET", "512"))
    else:
        _caption_budget = 75
    auto_caption_dataset(train_data_dir, cat_str, trigger_word=trigger, token_budget=_caption_budget)

    config_path = create_config(
        args.task_id,
        model_path,
        args.model,
        args.model_type,
        args.expected_repo_name,
        trigger,
        category=cat_str,
    )

    run_training(args.model_type, config_path)


if __name__ == "__main__":
    asyncio.run(main())