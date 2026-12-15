# FLOWER VLA + MeanFlow Action Heads — Pretraining

**One-step generative action heads for latency-efficient robot control.**

Code for the pretraining stage of the master's thesis
*MeanFlow Action Heads for VLA: One-Step Generative Policies for Latency-Efficient Robot Control*
(Emil Hed, KTH Royal Institute of Technology, 2026 — in collaboration with Modulai).

The thesis takes [FLOWER](https://www.arxiv.org/pdf/2509.04996) (Reuss et al., CoRL 2025),
a compact (~950M parameter) Vision-Language-Action (VLA) policy, replaces only its multi-step
**Rectified Flow (RF)** action head with a single-step **Improved MeanFlow (iMF)** head,
and pretrains both variants from scratch on the same Open X-Embodiment mix.

> **Attribution.** This repository is a copy of
> [intuitive-robots/flower_vla_pret](https://github.com/intuitive-robots/flower_vla_pret)
> by Moritz Reuss et al. (MIT License). **The FLOWER model and codebase are the work of the
> original authors**: the Florence-2 VLM integration, the DiT action expert, the
> Open X-Embodiment data pipeline, and the training and evaluation framework.
>
> **My contribution is the action head:** the MeanFlow / Improved MeanFlow objective and
> decoder (`flower_vla/agents/meanflower.py`), the JVP-compatible DiT blocks it needs
> (`flower_vla/agents/networks/meanflower_transformers.py`), and their configs.
> To run the experiments I also added supporting code (cluster and Docker setup, LIBERO
> evaluation wrappers, logging and checkpointing changes, dataset-mix entries), with minor
> integration edits to the original trainer. The RF baseline is the unmodified FLOWER head.

| Repository | Contents |
|---|---|
| **flower_vla_pret** (this repo) | Pretraining of the RF and iMF backbones on the `flowereef` OXE mix |
| [**flower_vla_calvin**](https://github.com/hedemil/flower_vla_calvin) | Fine-tuning and closed-loop evaluation on LIBERO and CALVIN, latency benchmarks, and the analysis scripts behind the thesis tables |
| [**hedemil/flower-vla-flowereef-pretrain**](https://huggingface.co/hedemil/flower-vla-flowereef-pretrain) | The pretrained RF and iMF backbones (HuggingFace) |

---

## Key results

The single-step iMF head matches the multi-step RF baseline on task success at
**~2× lower latency** (67.0 → 32.9 ms per action chunk on an RTX 4090).

| | RF@4 (FLOWER default) | iMF@1 (ours) |
|---|---:|---:|
| Inference latency (ms, RTX 4090) | 67.00 | **32.85** |
| LIBERO macro success (%) | 95.8 | **96.5** |
| CALVIN-D mean chain length L̄ | **4.350** | 4.307 |

- **LIBERO:** the two heads are statistically interchangeable.
- **CALVIN** (absent from pretraining): at matched one-step compute iMF@1 and RF@1
  are statistically tied at default settings; with the mean-flow fraction tuned
  (`ρ = 0.75`) iMF@1 reaches the four-step baseline's chain length, and its advantage
  over RF@1 grows with task-chain length (+7.8 pp at K = 5 on CALVIN-D).

All runs are single-seed and simulation-only. Full tables, statistics and caveats:
[flower_vla_calvin → Results](https://github.com/hedemil/flower_vla_calvin#results).

---

## Method

Everything except the action head is unchanged FLOWER. The iMF head predicts an **average** velocity field over an interval, so an action
chunk is generated in a single network evaluation (1 NFE) instead of RF's iterative
integration (4 NFE by default).

- **Dual-head architecture:** the 18-layer DiT action expert is split into a shared
  trunk (10 layers) feeding parallel `u`-head (average velocity) and `v`-head
  (instantaneous velocity, used as a regularizer) stacks of 8 layers each.
- **Compound velocity target** `V = u + h·sg(du/dt)`, where `h = t − r` is the
  integration interval, `sg(·)` is stop-gradient, and `du/dt` is computed with a
  Jacobian-vector product (JVP).
- **JVP-compatible attention:** a custom flash-attention Triton kernel that supports
  forward-mode differentiation during training.
- Production config: mean-flow fraction `ρ = 0.5`, head depth `L_head = 8`.

| File | Purpose |
|---|---|
| `flower_vla/agents/flower.py` | RF baseline (upstream FLOWER head) |
| `flower_vla/agents/meanflower.py` | MeanFlow / iMF head |
| `flower_vla/agents/networks/meanflower_transformers.py` | JVP-aware DiT backbone |
| `conf/flower_training.yaml` | RF baseline pretraining config |
| `conf/iMF_training.yaml` | iMF pretraining config (thesis production run) |
| `conf/meanflower_training.yaml` | Naive MeanFlow pretraining (comparison run) |
| `CHANGELOG.md` | Development log of the iMF implementation |

---

## Repository layout

```
flower_vla/
  agents/
    flower.py                          # RF baseline head
    meanflower.py                      # MeanFlow / iMF head
    networks/
      transformers.py                  # standard DiT backbone
      meanflower_transformers.py       # JVP-aware backbone (Triton flash attn)
    lang_encoders/                     # Florence-2 token encoder
    utils/                             # EMA, geometry, optimizer hooks
  dataset/
    oxe/                               # Open X-Embodiment mixes, configs, transforms
    datamodule.py, dataset.py          # data loading
  eval/
    libero/libero_eval.py              # LIBERO evaluation
    simpler/, kitchen/                 # optional SimplerEnv / kitchen eval
  training.py, finetuning.py           # entry points
conf/                                  # Hydra configs (see table above)
scripts/leonardo/                      # SLURM launchers (CINECA Leonardo)
docs/                                  # cluster setup and LIBERO eval notes
```

---

## Installation

Requirements: Python 3.10, CUDA 11.8+, 24 GB+ GPU memory for training (<8 GB for inference).

```bash
conda create -n flower python=3.10
conda activate flower

git clone --recurse-submodules https://github.com/hedemil/flower_vla_pret.git
cd flower_vla_pret

pip install -r requirements_train.txt        # training
# pip install -r requirements_simpler.txt    # optional: SimplerEnv eval
```

> The `SimplerEnv` submodule is only needed for SimplerEnv evaluation. It uses an SSH
> URL, so skip it (`git clone` without `--recurse-submodules`, then
> `git submodule update --init LIBERO`) if you don't have SSH access to GitHub set up.

---

## Pretraining

All thesis pretraining runs used the CINECA
[Leonardo](https://www.hpc.cineca.it/systems/hardware/leonardo/) cluster
(`boost_usr_prod`, 1 node × 4 A100 64 GB) through the SLURM scripts in
[`scripts/leonardo/`](scripts/leonardo/). Training uses HuggingFace `accelerate`
with Hydra configs.

### On CINECA Leonardo (SLURM)

The scripts expect code, checkpoints and wandb on `$LEONARDO_FAST`, and the
virtualenv, datasets and HF cache on `$LEONARDO_WORK`:

```bash
export LEONARDO_FAST=/leonardo_scratch/fast/<ACCOUNT>
export LEONARDO_WORK=/leonardo_work/<ACCOUNT>

sbatch scripts/leonardo/sbatch_debug.sh    [meanflower | flower]       # 30-min sanity job
sbatch scripts/leonardo/sbatch_train.sh    [meanflower | flower | imf] # full pretraining run
sbatch scripts/leonardo/sbatch_ablation.sh [ratio05 | heads12 | both]  # iMF ablations
sbatch scripts/leonardo/sbatch_finetune.sh                             # fine-tuning

squeue -u $USER
tail -f flowervla_*.out
```

Login, environment, log and checkpoint-download instructions are in
[`docs/CINECA.md`](docs/CINECA.md). One-time setup helpers (`setup.sh`,
`download_oxe_data.sh`, `download_hf_models.py`) are in `scripts/leonardo/`.

### Locally or on another cluster

**1. Datasets.** Download the OXE datasets to a central directory. Bridge is not part
of the public OXE bucket and must be fetched separately:

```bash
export DATA_DIR=~/tensorflow_datasets
wget -r -np -nd -A '*' \
  https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/ \
  -P $DATA_DIR/bridge_dataset
```

**2. Accelerate.**

```bash
accelerate config   # multi-GPU, bf16 mixed precision, DDP
```

**3. Train.**

```bash
# Improved MeanFlow (iMF)
accelerate launch flower_vla/training.py --config-name=iMF_training

# RF baseline (upstream FLOWER)
accelerate launch flower_vla/training.py --config-name=flower_training

# Resume from a checkpoint
accelerate launch flower_vla/training.py --config-name=iMF_training \
  +step=100000 +continue_training=/path/to/checkpoint_100000
```

**Debugging the data pipeline:** the TensorFlow transforms are easiest to debug
directly with `python flower_vla/test_dataloader.py` and
`python flower_vla/debug_transforms.py`.

---

## Fine-tuning and evaluation

The thesis fine-tuning and evaluation on LIBERO and CALVIN were run in
[flower_vla_calvin](https://github.com/hedemil/flower_vla_calvin), starting from the
backbones published on
[HuggingFace](https://huggingface.co/hedemil/flower-vla-flowereef-pretrain).
This repo also contains a standalone LIBERO evaluation
(`flower_vla/eval/libero/libero_eval.py`, see [docs/libero_eval.md](docs/libero_eval.md)).

---

## Custom dataset mixes

The OXE data code is based on [Octo](https://github.com/octo-models/octo) and
[OpenVLA](https://github.com/openvla/openvla). To add a dataset:

1. Define a config in `flower_vla/dataset/oxe/configs.py`
2. Define a transform in `flower_vla/dataset/oxe/transforms.py`
3. Add its control frequency to `flower_vla/dataset/utils/frequency_mapping.py`
4. Register it in `flower_vla/dataset/utils/dataset_index.py`
5. Set its action-chunk length in `flower_vla/dataset/utils/act_seq_mapping.py`

Mixes are defined in `flower_vla/dataset/oxe/mixes.py` (the thesis uses `flowereef`).

---

## Citation

```bibtex
@mastersthesis{hed2026meanflowvla,
  title  = {{MeanFlow} Action Heads for {VLA}: One-Step Generative Policies for Latency-Efficient Robot Control},
  author = {Emil Hed},
  school = {KTH Royal Institute of Technology},
  year   = {2026}
}
```

This work builds on FLOWER:

```bibtex
@inproceedings{reuss2025flower,
  title     = {{FLOWER}: Democratizing Generalist Robot Policies with Efficient Vision-Language-Flow Models},
  author    = {Moritz Reuss and Hongyi Zhou and Marcel R{\"u}hle and {\"O}mer Erdin{\c{c}} Ya{\u{g}}murlu and Fabian Otto and Rudolf Lioutikov},
  booktitle = {9th Annual Conference on Robot Learning},
  year      = {2025},
  url       = {https://openreview.net/forum?id=JeppaebLRD}
}
```

The MeanFlow head follows the MeanFlow and Improved MeanFlow formulations (Geng et al., 2025).

---

## License

MIT — see [LICENSE](LICENSE). Original code © 2025 Moritz Reuss; modifications © 2026 Emil Hed, under the same license.

## Acknowledgments

- [FLOWER VLA](https://github.com/intuitive-robots/flower_vla_pret) by Moritz Reuss et al. (Intuitive Robots Lab, KIT): the base model and codebase of this repository
- [Octo](https://github.com/octo-models/octo) and [OpenVLA](https://github.com/openvla/openvla)
- [mimictest](https://github.com/EDiRobotics/mimictest) by [StarCycle](https://github.com/StarCycle)
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and [CALVIN](https://github.com/mees/calvin)
- Supervision at KTH and Modulai, and compute on CINECA Leonardo
