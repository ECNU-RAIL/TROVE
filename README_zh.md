# TROVE：通过元学习为在线自蒸馏选择 token 级视觉证据

[English](README.md)

TROVE 学习局部裁剪图里的哪些视觉 token 能帮助学生更准确地回答原图问题。训练时，Router 给裁剪图的 token 分配权重，供 EMA 教师指导学生；推理时只需学生、原图和问题。

## 方法

1. 学生从原图和问题采样一条回答。学生和教师沿同一回答前缀计算下一个 token 的分布。
2. 冻结教师编码裁剪图和问题。Router 结合视觉 token 投影、问题条件查询和行列相对位置偏置，通过 sigmoid 给每个裁剪 token 一个权重。
3. 内层使用全词表、等权的 Jensen–Shannon 散度更新学生 LoRA。损失先在每个样本的有效回答位置取平均，再对样本取平均。
4. 从更新前的同一学生参数和优化器状态出发，使用同一批 rollout 做两个虚拟 AdamW 更新。on 分支的教师在原图和问题之外接收裁剪证据，off 分支只接收原图和问题。在另一批题上，Router 最小化 on 分支的参考答案交叉熵与 `softplus(stopgrad(p_off) - p_on)` 之和。p 表示先求每道题完整参考答案的概率，再在批次上取平均。
5. 使用真实更新后的学生 LoRA 对教师做 EMA 更新。最终只导出学生用于推理。

## 配置

| 项目 | 默认设置 |
|---|---|
| 学生与 EMA 教师 | 原始 Qwen3.5-9B；LoRA rank 8、alpha 16 |
| Router | 隐藏维度 512，sigmoid 门控，空间偏置系数 0.5 |
| 训练 | 8 张 NVIDIA H200，2 个 epoch，种子 42 |
| 内层 / 外层 | 每步各 8 道题，每题采样一条学生回答 |
| 优化器 | AdamW；学生学习率 3e-5，Router 学习率 1e-4，EMA 系数 0.05 |
| 长度限制 | 学生提示 4,608，教师提示 6,144，训练回答 128 token |
| 推理 | 仅学生，vLLM，关闭 thinking，温度 0，输出上限 4,096 token |

[训练配置](verl/trainer/config/trove.yaml) · [Router](verl/models/vision_router.py) · [教师证据注入](verl/workers/trove_teacher.py) · [双层更新](verl/workers/actor/dp_actor.py)

## 安装

环境为 Linux x86-64、glibc 2.34 或更新版本、Python 3.12，以及支持 CUDA 12.9 的 NVIDIA 驱动。requirements 选择 PyTorch 2.11.0+cu129、Transformers 5.13.0、PEFT 0.18.0 和 vLLM 0.21.0 的 CUDA 12.9 构建。解压项目后运行：

```bash
cd TROVE
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation --no-deps -e .
python -m pip check
```

## 数据准备

下载 [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) 和 [Vision-OPD-6K](https://huggingface.co/datasets/yuanqianhao/Vision-OPD-6K)，按数据集说明解压原图与裁剪图。源数据集含 6,241 个样本。默认目录布局如下：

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

首次运行 `train.sh` 时，如果缺少 `train_trove.parquet`，脚本会从已解包的数据生成它。学生使用原图，Router 使用配对的裁剪图。数据加载日志会打印按提示长度筛选后的实际条数。可通过 `MODEL_PATH`、`DATASET_DIR` 和 `TASK_TRAIN_FILE` 指定其他位置。

## 训练

```bash
bash train.sh
```

学生适配器、优化器状态和 Router 检查点默认写入 `checkpoints/TROVE/`。同一运行目录支持从兼容检查点续训。新建独立实验可设置 `TRAINER_DEFAULT_LOCAL_DIR` 和 `TRAINER_ROLLOUT_DATA_DIR`。

## 评测

细粒度评测包括 V*、ZoomBench、HR-Bench 4K/8K、MME-RealWorld EN/CN；迁移评测包括 MMVP、CV-Bench、MMStar 和 POPE。可以复用 `eval/` 下已有的 JSON 和图片，也可用 `python eval/prepare_data.py --benchmark vstar --data_dir eval` 准备单个基准。裁判使用 [GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b)，将 [Harmony 词表](https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken) 放在 `eval/harmony_vocab/`。评测数据、裁判模型和词表位置可分别通过 `DATA_DIR`、`JUDGE_PATH` 和 `HARMONY_VOCAB_DIR` 修改。

以下命令使用最近一次保存的检查点。学生与裁判依次使用同一组 GPU：

```bash
bash eval.sh check
step=$(cat checkpoints/TROVE/latest_checkpointed_iteration.txt)
bash eval.sh merge "checkpoints/TROVE/global_step_${step}"
bash eval.sh model         # 终端 A
bash eval.sh infer         # 终端 B
# 先在终端 A 停止学生服务，再运行下列命令
bash eval.sh judge-server  # 终端 A
bash eval.sh judge         # 终端 B
bash eval.sh summary
```

先用 Vision-OPD 规则抽取并匹配答案，未匹配的回答交给裁判做语义判定。`eval/results/TROVE/summary.json` 保存各基准成绩与宏平均。

## 代码目录

- [train.sh](train.sh) 与 [eval.sh](eval.sh)：训练、合并、推理和评测入口。
- [trove_batch.py](verl/trainer/ppo/trove_batch.py)：为 Router 构造裁剪图与问题输入。
- [trove.py](verl/models/trove.py)：证据位置和外层批次的全局归约。
- [tests/test_trove_paper.py](tests/test_trove_paper.py)：验证公式、原图与裁剪图分流、Router 梯度，包含小型 Qwen3.5 前向和反向测试。

## 致谢与许可

TROVE 基于 [verl / HybridFlow](https://github.com/volcengine/verl)，使用 Vision-OPD 数据集和评分协议。代码按 [Apache License 2.0](LICENSE) 分发。
