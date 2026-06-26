"""
config.py
-------------------------------------------------------
Global configuration for DisasterM3 + InternVL3 LoRA
-------------------------------------------------------
"""

import os
import torch

# ==========================================================
# Project Directories
# ==========================================================

BASE_DIR = r"E:\DisasterM3"

INSTRUCT_DIR = os.path.join(BASE_DIR, "DisasterM3_Instruct")
BENCH_DIR = os.path.join(BASE_DIR, "DisasterM3_Bench")

TRAIN_JSON = os.path.join(INSTRUCT_DIR, "train_release.json")
BENCH_JSON = os.path.join(BENCH_DIR, "benchmark_release.json")

TRAIN_IMAGES = os.path.join(INSTRUCT_DIR, "train_images")
BENCH_IMAGES = os.path.join(BENCH_DIR, "sample_eval")

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")
RESULT_DIR = os.path.join(OUTPUT_DIR, "results")

for folder in [
    OUTPUT_DIR,
    CHECKPOINT_DIR,
    LOG_DIR,
    FIGURE_DIR,
    RESULT_DIR,
]:
    os.makedirs(folder, exist_ok=True)

# ==========================================================
# Model
# ==========================================================

MODEL_NAME = "OpenGVLab/InternVL3-2B"

USE_4BIT = True

USE_FLASH_ATTENTION = False
# Set True only if flash-attn is successfully installed

TRUST_REMOTE_CODE = True

# ==========================================================
# LoRA
# ==========================================================

LORA_R = 8

LORA_ALPHA = 16

LORA_DROPOUT = 0.05

LORA_BIAS = "none"

TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
]

# ==========================================================
# Training
# ==========================================================

EPOCHS = 1

TRAIN_SAMPLES = 3000

LEARNING_RATE = 2e-4

WEIGHT_DECAY = 0.01

WARMUP_RATIO = 0.03

MAX_SEQ_LENGTH = 512

BATCH_SIZE = 1

GRADIENT_ACCUMULATION = 32

GRADIENT_CHECKPOINTING = True

MAX_GRAD_NORM = 1.0

SAVE_STEPS = 100

LOGGING_STEPS = 10

SEED = 42

NUM_WORKERS = 0

PIN_MEMORY = True

# ==========================================================
# Evaluation
# ==========================================================

NUM_EVAL_SAMPLES = 20

DISASTERS = [
    "bata_explosion",
    "hurricane_harvey",
    "mexico_earthquake",
    "palu_tsunami",
    "woolsey_fire",
]

TASK_MAP = {
    "bearing_body": "Disaster Bearing Bodies Recognition",
    "building_damage_counting": "Building Damage Counting",
    "caption": "Disaster Report",
    "disaster_type": "Disaster Type Recognition",
    "recovery": "Disaster Restoration Advice",
    "road_damage_counting": "Road Damage Counting",
    "relational_reasoning_qa": "Relational Reasoning",
    "landuse": "Disaster Scene Recognition",
}

# ==========================================================
# Generation
# ==========================================================

MAX_NEW_TOKENS_MCQ = 10

MAX_NEW_TOKENS_CAPTION = 200

TEMPERATURE = 0.0

DO_SAMPLE = False

TOP_P = 1.0

# ==========================================================
# Device
# ==========================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DTYPE = (
    torch.bfloat16
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    else torch.float16
)

# ==========================================================
# Logging
# ==========================================================

PRINT_CONFIG = True

if PRINT_CONFIG:

    print("=" * 60)
    print("DisasterM3 Configuration")
    print("=" * 60)

    print(f"Model           : {MODEL_NAME}")
    print(f"Device          : {DEVICE}")
    print(f"Precision       : {DTYPE}")

    print()

    print(f"Training Samples: {TRAIN_SAMPLES}")
    print(f"Epochs          : {EPOCHS}")
    print(f"Batch Size      : {BATCH_SIZE}")
    print(f"Grad Accum      : {GRADIENT_ACCUMULATION}")

    print()

    print(f"LoRA Rank       : {LORA_R}")
    print(f"Learning Rate   : {LEARNING_RATE}")

    print("=" * 60)
