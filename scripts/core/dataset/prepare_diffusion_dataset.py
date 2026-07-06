import os
import shutil
import zipfile

from core import constants as cst
from core.dataset.sanitize_images import sanitize_dataset


def prepare_dataset(
    training_images_zip_path: str,
    training_images_repeat: int,
    instance_prompt: str,
    class_prompt: str,
    job_id: str,
    regularization_images_dir: str = None,
    regularization_images_repeat: int = None,
    output_dir: str = None,
):
    extraction_dir = f"{cst.DIFFUSION_DATASET_DIR}/tmp/{job_id}/"
    os.makedirs(extraction_dir, exist_ok=True)
    with zipfile.ZipFile(training_images_zip_path, "r") as zip_ref:
        zip_ref.extractall(extraction_dir)

    extracted_items = [entry for entry in os.listdir(extraction_dir)]
    if len(extracted_items) == 1 and os.path.isdir(os.path.join(extraction_dir, extracted_items[0])):
        training_images_dir = os.path.join(extraction_dir, extracted_items[0])
    else:
        training_images_dir = extraction_dir

    # Pre-flight sanitization: fix EXIF orientation, normalise non-RGB modes,
    # drop corrupt/too-small/near-blank frames and orphan sidecars, BEFORE the
    # set is copied into the training layout and BEFORE captioning/dedup see it.
    try:
        _san = sanitize_dataset(training_images_dir)
        if _san.get("error"):
            print(f"[sanitize] skipped due to error: {_san['error']}", flush=True)
        else:
            print(
                f"[sanitize] {_san['n_before']} -> {_san['n_after']} images "
                f"(corrupt={_san['n_corrupt']}, too_small={_san['n_too_small']}, "
                f"blank_removed={_san['n_blank_removed']}, resaved={_san['n_resaved']}, "
                f"orphan_sidecars_removed={_san['n_orphan_sidecars_removed']})",
                flush=True,
            )
            if _san.get("note"):
                print(f"[sanitize] {_san['note']}", flush=True)
    except Exception as e:
        print(f"[sanitize] skipped ({e})", flush=True)

    if output_dir is None:
        output_dir = f"{cst.DIFFUSION_DATASET_DIR}/{job_id}/"
    else:
        output_dir = f"{output_dir}/{job_id}/"
    os.makedirs(output_dir, exist_ok=True)

    training_dir = os.path.join(
        output_dir,
        f"img/{training_images_repeat}_{instance_prompt} {class_prompt}",
    )

    if os.path.exists(training_dir):
        shutil.rmtree(training_dir)

    shutil.copytree(training_images_dir, training_dir)

    if regularization_images_dir is not None:
        regularization_dir = os.path.join(
            output_dir,
            f"reg/{regularization_images_repeat}_{class_prompt}",
        )

        if os.path.exists(regularization_dir):
            shutil.rmtree(regularization_dir)
        shutil.copytree(regularization_images_dir, regularization_dir)

    if not os.path.exists(os.path.join(output_dir, "log")):
        os.makedirs(os.path.join(output_dir, "log"))

    if not os.path.exists(os.path.join(output_dir, "model")):
        os.makedirs(os.path.join(output_dir, "model"))

    if os.path.exists(extraction_dir):
        shutil.rmtree(extraction_dir)

    if os.path.exists(training_images_zip_path) and "tourn" not in os.path.basename(training_images_zip_path):
        os.remove(training_images_zip_path)
