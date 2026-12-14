import json
import subprocess
from pathlib import Path


def save_lora_config(
    output_dir,
    model_id,
    dataset_dir,
    manifest_path,
    lora_config,
):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = {
        "model_id": model_id,
        "dataset_dir": str(dataset_dir),
        "manifest_path": str(manifest_path),
        **lora_config,
    }

    with open(
        output_dir / "config.json",
        "w",
    ) as f:
        json.dump(
            config,
            f,
            indent=4,
        )

    print(f"Saved configuration to {output_dir / 'config.json'}")


def trainLoRA(
    dataset_dir,
    manifest_path,
    output_dir,
    trainer_script_path,
    model_id,
    lora_config,
):

    dataset_dir = Path(dataset_dir)
    manifest_path = Path(manifest_path)
    output_dir = Path(output_dir)
    trainer_script_path = Path(trainer_script_path)

    save_lora_config(
        output_dir=output_dir,
        model_id=model_id,
        dataset_dir=dataset_dir,
        manifest_path=manifest_path,
        lora_config=lora_config,
    )

    cmd = [
        "accelerate",
        "launch",
        str(trainer_script_path),
        "--pretrained_model_name_or_path",
        model_id,
        "--train_data_dir",
        str(dataset_dir),
        "--dataset_manifest",
        str(manifest_path),
        "--resolution",
        str(lora_config["resolution"]),
        "--train_batch_size",
        str(lora_config["batch_size"]),
        "--gradient_accumulation_steps",
        str(lora_config["gradient_accumulation_steps"]),
        "--learning_rate",
        str(lora_config["learning_rate"]),
        "--max_train_steps",
        str(lora_config["max_train_steps"]),
        "--checkpointing_steps",
        str(lora_config["checkpointing_steps"]),
        "--rank",
        str(lora_config["rank"]),
        "--mixed_precision",
        lora_config["mixed_precision"],
        "--seed",
        str(lora_config["seed"]),
        "--validation_prompt",
        lora_config["validation_prompt"],
        "--gradient_checkpointing",
        "--enable_xformers_memory_efficient_attention",
        "--output_dir",
        str(output_dir),
    ]

    print("\nLaunching SDXL LoRA Training\n")

    print("\n".join(cmd))

    subprocess.run(
        cmd,
        check=True,
    )
