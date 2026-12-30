# Margination of Rigid Particles in Biomimetic Microvascular Networks — AI Detection & Tracking Pipeline

[![arXiv](https://img.shields.io/badge/arXiv-2612.18283-B31B1B.svg)](https://arxiv.org/abs/2612.18283)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Ultralytics YOLO](https://img.shields.io/badge/YOLO-v11-00FFFF.svg)](https://docs.ultralytics.com/)

This repository provides the dataset, deep-learning detector (YOLO11), and high-throughput batch detection pipeline developed in:

> **From single junctions to networks: margination of rigid particles in blood flow in a low-cost biomimetic microvascular network-on-a-chip**  
> *Mehdi Abbasi and Marc Leonetti*  
> Aix-Marseille Université, CNRS, CINaM, Turing Centre for Living Systems (CENTURI), Marseille, France.  
> **Preprint:** [arXiv:2612.18283](https://arxiv.org/abs/2612.18283)

---

##Scientific Context & Motivation

Quantifying microparticle margination in dense red blood cell (RBC) suspensions (reservoir hematocrit $Ht = 5\%$ to $40\%$) under brightfield microscopy introduces major imaging challenges:

1. **Optical Occlusion & Contrast Loss:** Increasing hematocrit induces strong optical scattering and hemoglobin absorption, degrading particle contrast against a fluctuating cellular background.
2. **Velocity Blunting & Eulerian Residence-Time Bias:** Due to the steep near-wall velocity gradient, slow-moving near-wall particles persist across multiple consecutive frames. Counting particles on a frame-by-frame (Eulerian) basis overestimates the near-wall population.

To overcome this, we establish a combined **AI Detection + Lagrangian Tracking** framework:
* **Frame-by-Frame Object Detection:** A fine-tuned **YOLO11m** model optimized for small, spherical objects in dense scattering flows.
* **Lagrangian Flux Reconstruction:** Frame-to-frame trajectory linking with **Trackpy**, ensuring each passing particle is counted exactly once to yield a true kinematic mass flux fraction.

---

##Repository Architecture

```

yolo_particles_brightfield/
├── dataset/
│   ├── data.yaml              # Dataset paths and class mapping
│   ├── README.dataset.txt      # Roboflow export metadata
│   ├── README.roboflow.txt     # Image preprocessing parameters
│   ├── images_labels/         # Raw annotated dataset
│   │   ├── images/            # Microchannel brightfield images (.bmp)
│   │   └── labels/            # YOLO bounding-box annotations (<cls> <xc> <yc> <w> <h>)
│   └── dataset_split/         # Generated train/val/test splits (via split_dataset.py)
│       ├── train/             # 75% Training set
│       ├── valid/             # 15% Validation set
│       └── test/              # 10% Unseen Test set
├── split_dataset.py           # Deterministic 75/15/10 dataset partitioner
├── train_and_evaluate_yolo.py # YOLO11 fine-tuning and metric evaluation script
├── batch_yolo_detection.py    # Automated batch 2D particle detector for video sequences
├── yolo11m.pt                 # Pretrained YOLO11 medium weights
├── requirements.txt           # Python dependencies
└── README.md

```

---

##Step-by-Step Usage

Step 1: Split Dataset

:~/$ python split_dataset.py

Creates dataset/dataset_split/{train, valid, test}.

Step 2: Train and Benchmark YOLO11m

:~/$python train_and_evaluate_yolo.py

Saves trained weights, PR curves, and confusion matrices to runs/particle_detector_yolo11m/weights/best.pt.

Step 3: Run High-Throughput Batch Detection

Place your experimental video image folders in the input directory and run:

:~/$ python batch_yolo_detection.py

Generates coordinate tables and batch progress logs in results_yolo/

---

##Citation

If you use this dataset, models, or tracking pipeline in your research, please cite:

@article{abbasi2026margination,
  title={From single junctions to networks: margination of rigid particles in blood flow in a low-cost biomimetic microvascular network-on-a-chip},
  author={Abbasi, Mehdi and Leonetti, Marc},
  journal={arXiv preprint arXiv:2612.18283},
  year={2026}
}

---

##Contact

For questions regarding data processing, model implementation, or raw image datasets:

Mehdi Abbasi: mehdi1abbasi@gmail.com
Marc Leonetti: marc.leonetti@univ-amu.fr
