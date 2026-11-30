# CBAGAN-RRT 🧭

**Convolutional Block Attention GAN for sampling-based path planning. A lightweight GAN predicts where a path is likely to be, so RRT samples there instead of everywhere.**

[![Live animated walkthrough](https://img.shields.io/badge/▶_Live_walkthrough-race_RRT_in_your_browser-6c8cff?style=for-the-badge)](https://saiteja12-g.github.io/CBAGAN-RRT/walkthrough.html)
[![Report](https://img.shields.io/badge/Report-PDF-b31b1b?style=for-the-badge)](report.pdf)
[![Slides](https://img.shields.io/badge/Slides-PDF-555?style=for-the-badge)](Presentation.pdf)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![GAN](https://img.shields.io/badge/GAN-CBAM_attention-8b5cf6)
![RRT](https://img.shields.io/badge/Planning-RRT-2a9d8f)

---

## The problem

RRT samples the whole map uniformly. It always finds a path if one exists, but it converges slowly, and in maps with narrow passages or many turns it wastes most of its samples in places the path will never go.

## The idea

Learn where good paths tend to be. A GAN looks at the map, with the start and goal, and predicts a mask of the promising region. RRT then draws its samples from inside that mask, so it reaches the goal with fewer nodes and less time.

▶ **[Try it: plain RRT vs mask-guided RRT, running live in your browser](https://saiteja12-g.github.io/CBAGAN-RRT/walkthrough.html)**

## How it works

1. **Map in.** The map with start and goal points is the input image.
2. **Generator predicts.** A residual generator outputs a mask of the promising region for the path.
3. **Adversarial training.** Map and point discriminators built with convolutional block attention (CBAM) push the masks toward realistic paths. The loss combines binary cross-entropy and Dice terms.
4. **Biased sampling.** RRT samples from inside the predicted mask instead of the whole map.
5. **Evaluate.** Masks are scored with IoU, Dice and FID. Planning is compared with plain RRT and SAGAN-RRT on time cost and number of nodes.

## Results

From the [project report](report.pdf).

**Promising-region quality** (higher IoU and Dice, lower FID is better)

| Model | IoU | Dice | FID | Parameters |
|---|---|---|---|---|
| SAGAN (Zhang et al., 2021) | 88.45 | 93.50 | 66.47 | 1.24M |
| **CBAGAN (ours)** | **89.22** | **94.16** | **62.04** | **0.88M** |

**Path planning** (lower is better)

| Map | Algorithm | Time cost (s) | Nodes |
|---|---|---|---|
| Map 1 | RRT | 2.12 | 202 |
| | SAGAN-RRT | 1.37 | 157 |
| | **CBAGAN-RRT** | **1.26** | **143** |
| Map 2 | RRT | 3.65 | 351 |
| | SAGAN-RRT | 2.40 | 246 |
| | **CBAGAN-RRT** | **2.08** | **218** |
| Map 3 | RRT | 1.85 | 184 |
| | SAGAN-RRT | 1.28 | 129 |
| | **CBAGAN-RRT** | **1.06** | **110** |

RRT is random, so results vary from run to run. In some runs CBAGAN-RRT can take a longer path and more time than plain RRT.

## Tech stack

Python · PyTorch · GANs · CBAM attention · RRT / RRT* · NumPy

## Quick start

```bash
pip install -r requirements.txt
```

| Step | Command |
|---|---|
| Train the CBAGAN model | `python train_sagan.py` |
| Test on a folder of images | `python test_sagan.py` |
| IoU on a folder of images | `python iou.py` |
| Dice on a folder of images | `python dice.py` |
| FID on a folder of images | `python fid.py` |

Run plain RRT on a map:

```bash
cd pathgan/models/rrt
python original_rrt.py
```

Run CBAGAN-RRT:

```bash
cd pathgan
python run_cbagan.py   # an error appears, but the predicted mask is still saved correctly
cd models/rrt
python cbagan_rrt.py
```

## Project structure

| Path | What it is |
|---|---|
| `train_sagan.py`, `test_sagan.py` | Train and test the GAN |
| `iou.py`, `dice.py`, `fid.py` | Evaluation metrics |
| `pathgan/models/gan/` | Generator, discriminators and attention layers |
| `pathgan/models/rrt/` | RRT, RRT* and CBAGAN-RRT |
| `dataset/`, `results/` | Data and outputs |
| `report.pdf`, `Presentation.pdf` | Write-up and slides |

## Authors

Sai Teja Gilukara and Abhinav Sagar, University of Maryland

---

Built by [Sai Teja Gilukara](https://github.com/saiteja12-g)
