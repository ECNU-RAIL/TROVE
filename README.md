# TROVE: Meta-Learning for Token-level Visual Evidence Selection in On-Policy Self-Distillation

[中文说明](README_zh.md)

TROVE learns which tokens from a local crop help a student answer questions about the original image. During training, a Router weights crop tokens for an EMA teacher. At inference, the student receives the original image and question.

## Method

1. The student samples one response from the original image and question. The teacher and student score the same generated prefixes.
2. The frozen teacher encodes the crop and question. The Router combines projected visual keys, a question-conditioned query and relative row/column biases to assign one sigmoid weight per crop token.
3. The inner step updates the student's LoRA parameters using equal-weight Jensen–Shannon divergence over the full vocabulary. Valid response positions are averaged within each sample before averaging across samples.
4. Starting from the same pre-update student and optimizer state, two virtual AdamW steps use the same rollout. One teacher receives the projected crop evidence in addition to the original input; the other sees the original input alone. On a separate batch, the Router minimizes reference-answer CE in the evidence branch plus `softplus(stopgrad(p_off) - p_on)`. Each p is the batch mean probability of the reference answer sequence.
5. Update the EMA teacher from the real student. The Router and teacher are used during training only.

## Configuration

| Component | Default |
|---|---|
| Student / EMA teacher | Qwen3.5-9B; train LoRA with rank 8 and alpha 16 |
| Router | Hidden width 512; sigmoid gates; spatial coefficient 0.5 |
| Training | 8 × NVIDIA H200; 2 epochs; seed 42 |
| Inner / outer batch | 8 / 8 questions per update; one student rollout per question |
| Optimizers | AdamW; student LR 3e-5, Router LR 1e-4; EMA rate 0.05 |
| Length limits | Student prompt 4,608; teacher prompt 6,144; training response 128 tokens |
| Inference | Student only; vLLM; thinking off; temperature 0; up to 4,096 output tokens |

[Training configuration](verl/trainer/config/trove.yaml) · [Router](verl/models/vision_router.py) · [Evidence injection](verl/workers/trove_teacher.py) · [Bilevel updates](verl/workers/actor/dp_actor.py)

## Installation

Use Linux x86-64, glibc 2.34 or newer, Python 3.12 and a driver supporting CUDA 12.9. The requirements select PyTorch 2.11.0+cu129, Transformers 5.13.0, PEFT 0.18.0 and the CUDA 12.9 build of vLLM 0.21.0. Run these commands after unpacking the repository:

```bash
cd TROVE
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation --no-deps -e .
python -m pip check
```

## Data preparation

Download [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) and [Vision-OPD-6K](https://huggingface.co/datasets/yuanqianhao/Vision-OPD-6K). Extract the original images and teacher crops according to the dataset instructions. The source dataset contains 6,241 examples. Recommended layout:

```text
workspace/
  TROVE/
  Models/Qwen3.5-9B/
  Models/openai/gpt-oss-120b/
  Vision-OPD-6K/
    train.jsonl
    original_images/
    teacher_images/
```

`train.sh` converts the unpacked source to `train_trove.parquet` if that file is missing. It reads the original images for the student and the local crops for privileged evidence. The loader logs the number of examples retained under the prompt limits. Set `MODEL_PATH`, `DATASET_DIR` or `TASK_TRAIN_FILE` to use other locations.

## Training

```bash
bash train.sh
```

Student adapters, optimizer state and Router checkpoints are written under `checkpoints/TROVE/`. Resume uses a compatible checkpoint in that run directory. Set `TRAINER_DEFAULT_LOCAL_DIR` and `TRAINER_ROLLOUT_DATA_DIR` for a separate run.

## Evaluation

Evaluate on V*, ZoomBench, HR-Bench 4K/8K and MME-RealWorld EN/CN, and on the transfer benchmarks MMVP, CV-Bench, MMStar and POPE. Use the existing JSON files and images in `eval/`, or run `python eval/prepare_data.py --benchmark vstar --data_dir eval` for a single benchmark. The judge uses [GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b) with [the Harmony vocabulary](https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken) in `eval/harmony_vocab/`. Alternative locations can be set using `DATA_DIR`, `JUDGE_PATH` and `HARMONY_VOCAB_DIR`.

The following commands use the latest saved step. Run the student and judge services in successive phases on the same GPUs.

```bash
bash eval.sh check
step=$(cat checkpoints/TROVE/latest_checkpointed_iteration.txt)
bash eval.sh merge "checkpoints/TROVE/global_step_${step}"
bash eval.sh model         # terminal A
bash eval.sh infer         # terminal B
# Stop the student server in terminal A, then:
bash eval.sh judge-server  # terminal A
bash eval.sh judge         # terminal B
bash eval.sh summary
```

The scorer first applies Vision-OPD answer extraction and matching rules, then sends unmatched answers to the judge. Results under `eval/results/TROVE/` include per-benchmark scores and the macro averages in `summary.json`.

## Repository layout

- [train.sh](train.sh) and [eval.sh](eval.sh): training, export, inference and evaluation entry points.
- [trove_batch.py](verl/trainer/ppo/trove_batch.py): crop and question inputs for the Router.
- [trove.py](verl/models/trove.py): evidence slots and global outer-batch reduction.
- [tests/test_trove_paper.py](tests/test_trove_paper.py): formula, separate-view and gradient tests, including a small Qwen3.5 model.

## Acknowledgments and license

TROVE builds on [verl / HybridFlow](https://github.com/volcengine/verl) and uses the Vision-OPD dataset and scoring protocol. The code is distributed under the [Apache License 2.0](LICENSE).

