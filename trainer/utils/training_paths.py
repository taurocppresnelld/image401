from pathlib import Path
import os
import trainer.constants as train_cst
from trainer.utils.style_detection import detect_styles_in_prompts
from trainer.utils.category_detection import (
    read_caption_prompts,
    detect_image_category,
    category_is_style,
)
from core.models.utility_models import DpoDatasetType
from core.models.utility_models import GrpoDatasetType
from core.models.utility_models import InstructTextDatasetType
from core.models.utility_models import ChatTemplateDatasetType
from core.models.utility_models import ImageModelType

def get_checkpoints_output_path(task_id: str, repo_name: str) -> str:
    return str(Path(train_cst.OUTPUT_CHECKPOINTS_PATH) / task_id / repo_name)

def get_image_base_model_path(model_id: str) -> str:
    model_folder = model_id.replace("/", "--")
    base_path = str(Path(train_cst.CACHE_MODELS_DIR) / model_folder)
    if os.path.isdir(base_path):
        files = [f for f in os.listdir(base_path) if os.path.isfile(os.path.join(base_path, f))]
        if len(files) == 1 and files[0].endswith(".safetensors"):
            return os.path.join(base_path, files[0])
    return base_path

def get_image_training_images_dir(task_id: str) -> str:
    return str(Path(train_cst.IMAGE_CONTAINER_IMAGES_PATH) / task_id / "img")

def get_image_training_config_template_path(model_type: str, train_data_dir: str) -> tuple[str, bool]:
    model_type = model_type.lower()
    if model_type == ImageModelType.SDXL.value:
        prompts = read_caption_prompts(os.path.join(train_data_dir, "5_lora style"))
        styles = detect_styles_in_prompts([p.strip() for p in prompts])
        # Recipe routing follows the proven binary: art-style vocabulary present in
        # the captions => style aesthetic transfer (AdamW); otherwise a single
        # subject/identity (Prodigy). Anchoring on the style-vocabulary test means a
        # person/product task — which carries no style words — never falls through to
        # the style recipe. The six-category label (below) still refines caption +
        # trigger handling downstream, but it must NOT flip this recipe binary.
        category = detect_image_category(prompts, styles)
        is_style = bool(styles)
        toml = "base_diffusion_sdxl_style.toml" if is_style else "base_diffusion_sdxl_person.toml"
        return str(Path(train_cst.IMAGE_CONTAINER_CONFIG_TEMPLATE_PATH) / toml), is_style

    elif model_type == ImageModelType.FLUX.value:
        # Flux tasks can also be style/logo/social/design — not just person. Run
        # the same six-category detector on the Flux caption folder (REPEATS=1 ->
        # "1_lora style") so is_style is set correctly for the downstream caption
        # mode and config.
        flux_is_style = False
        try:
            flux_prompts = read_caption_prompts(os.path.join(train_data_dir, "1_lora style"))
            if flux_prompts:
                flux_styles = detect_styles_in_prompts([p.strip() for p in flux_prompts])
                flux_category = detect_image_category(flux_prompts, flux_styles)
                flux_is_style = category_is_style(flux_category)
        except Exception:
            pass
        return str(Path(train_cst.IMAGE_CONTAINER_CONFIG_TEMPLATE_PATH) / "base_diffusion_flux.toml"), flux_is_style
    elif model_type == ImageModelType.Z_IMAGE.value:
        # ai-toolkit config is generated in code (zayden_build_aitoolkit_config), no template file
        return "", False
    elif model_type == ImageModelType.QWEN_IMAGE.value:
        return "", False
    elif model_type == ImageModelType.KREA2.value:
        return "", False
    raise ValueError(f"unsupported image model_type: {model_type!r}")

def get_image_training_zip_save_path(task_id: str) -> str:
    return str(Path(train_cst.CACHE_DATASETS_DIR) / f"{task_id}_tourn.zip")

def get_text_dataset_path(task_id: str) -> str:
    return str(Path(train_cst.CACHE_DATASETS_DIR) / f"{task_id}_train_data.json")

def get_axolotl_dataset_paths(dataset_filename: str) -> tuple[str, str]:
    data_path = str(Path(train_cst.AXOLOTL_DIRECTORIES["data"]) / dataset_filename)
    root_path = str(Path(train_cst.AXOLOTL_DIRECTORIES["root"]) / dataset_filename)
    return data_path, root_path

def get_axolotl_base_config_path(dataset_type) -> str:
    root_dir = Path(train_cst.AXOLOTL_DIRECTORIES["root"])
    if isinstance(dataset_type, (InstructTextDatasetType, DpoDatasetType)):
        return str(root_dir / "base.yml")
    elif isinstance(dataset_type, GrpoDatasetType):
        return str(root_dir / "base_grpo.yml")
    else:
        raise ValueError(f"Unsupported dataset type: {type(dataset_type)}")

def get_text_base_model_path(model_id: str) -> str:
    model_folder = model_id.replace("/", "--")
    return str(Path(train_cst.CACHE_MODELS_DIR) / model_folder)