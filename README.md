# Neural Path Planning on Elevation Maps

**A U-Net trained to imitate the RRT\* motion planner: given an elevation map with start and goal points, it draws a cost-optimal path in a single forward pass.**

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![ROS](https://img.shields.io/badge/ROS_Melodic-22314E?logo=ros&logoColor=white) ![OMPL](https://img.shields.io/badge/OMPL-RRT*-555) ![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white) ![C++](https://img.shields.io/badge/C++-00599C?logo=cplusplus&logoColor=white)

<p align="center">
<img src="doc/planning.gif">
</p>

## Results

Measured on the path mask predicted by the network against the RRT\* path:

| Set | IoU | Dice | Start–goal connected |
|---|---|---|---|
| Validation (1000 samples, best epoch) | 0.677 | 0.791 | 97% |
| Separate test set (500 samples) | 0.671 | 0.787 | 98% |

On the test set, precision is 0.75 and recall 0.83. Trained on 10,000 samples generated with `generate_data.py` (fixed terrain, RRT\* with 3000 iterations).

*Start–goal connected* is the share of samples where the predicted path forms one connected piece that links the start and the goal.

### U-Net vs RRT\*

RRT\* is randomised: two runs on the same map, start and goal give different paths, often of almost the same cost. Mask overlap alone therefore understates the network. `compare.py` scores the U-Net and a **second, independent RRT\* run** against the same reference RRT\* path on a fresh benchmark set:

| Metric | RRT\* (2nd run) | U-Net |
|---|---|---|
| IoU | 0.730 | 0.678 |
| Dice | 0.836 | 0.795 |
| Start–goal connected | 100% | 97% |
| Path cost / reference cost (mean) | _TBD_ | _TBD_ |
| Path cost / reference cost (90th percentile) | _TBD_ | _TBD_ |
| Time per map | 1.6 s (1 CPU core) | 4.6 ms (RTX 3060 Laptop GPU, batch 1) |

300 benchmark maps, fixed terrain, RRT\* with 3000 iterations. _TBD: path cost summary._ A second RRT\* run reaches an IoU of only 0.73, so much of the remaining IoU gap comes from the planner's own randomness. The forward pass is a few hundred times faster than planning (RRT\* time measured with 16 runs in parallel).

*Start–goal connected* is measured on the raw thresholded output. For the path itself, gaps are bridged by the most probable route between start and goal, so every map gets a path. *Path cost* uses the planner's objective (length + 10 × elevation cost) on the cheapest route through each path; 1.00 means as cheap as the reference RRT\* path.

<p align="center"><img src="doc/Comparison.png" width="70%"></p>

## My contribution

This was a university team project, hosted in my teammate's repository. I wrote:

- **Elevation-map generation:** the terrain generator built on ANYbotics `grid_map`, saved to a rosbag
- **The neural network:** the U-Net architecture in PyTorch
- **Training and evaluation:** the data pipeline, training loop, validation metric and output post-processing filters

## Pipeline

### 1. Map generation
A script based on [ANYbotics grid_map](https://github.com/ANYbotics/grid_map) generates a 64×64 px elevation map and saves it to a rosbag file.

<p align="center"><img src="doc/elevation_map.JPG"></p>

### 2. Start and goal points
A node subscribes to the map and places a start and an end point at least 10 px apart, then publishes them to a ROS topic.

<p align="center"><img src="doc/elevation_map_points.JPG"></p>

### 3. Path finding with RRT\*
The planner uses RRT\* from OMPL, with an [optimization objective](https://ompl.kavrakilab.org/optimizationObjectivesTutorial.html) whose cost is based on terrain elevation. It runs once per second, publishing a new point pair and path each time.

<p align="center"><img src="doc/elevation_map_path.JPG"></p>

### 4. Dataset
Each sample is an image pair: the map with points drawn, and the map with the planned path drawn. Map pixels range from 30 to 255, and path pixels are 0.

<p align="center">
<img src="doc/data_point.png" width="256px" height="256px">
<img src="doc/data_path.png" width="256px" height="256px">
</p>

### 5. Model
A convolutional U-Net in PyTorch with residual double-convolution blocks. The input is the grayscale elevation map with the start and goal points. The output is a per-pixel probability that the pixel belongs to the path.

<p align="center"><img src="doc/Model_sieci.PNG"></p>

### 6. Training
The path covers only about 3% of the pixels. A loss over the whole image (such as MSE) is dominated by the background and mostly teaches the network to copy the map, so the model is trained on the **path mask** instead:

- **Loss:** binary cross-entropy with a positive-class weight, plus Dice loss
- **Optimiser:** AdamW (weight decay 0.01) with learning-rate reduction on plateau
- **Split:** shuffled 90/10 train/validation split with a fixed seed
- **Model selection:** the checkpoint with the best validation IoU is kept, with early stopping after 8 epochs without improvement
- **Tracking:** every run gets its own directory with the checkpoint, configuration, per-epoch log, and loss and metric curves refreshed after each epoch

<p align="center"><img src="doc/Loss_figure.png" width="49%"> <img src="doc/Metrics_figure.png" width="49%"></p>

<p align="center"><img src="doc/Validation.png"></p>

### 7. Testing
The model is evaluated on a separately generated test set with:

- **IoU** and **Dice** between the predicted and the RRT\* path masks
- **Precision** and **recall** of path pixels
- **Start–goal connected:** whether the predicted path actually links the start and the goal

To get the final path, the output is thresholded and joined with the start and goal markers, and any remaining gaps are bridged by the most probable route between start and goal (Dijkstra over −log p).

<p align="center"><img src="doc/Testing.png"></p>

## Repository structure

```
mapr_project/
├── scripts/                 # ROS nodes (Python 2, system ROS)
│   ├── elevMap_create.py    #   elevation map -> rosbag
│   └── elevMap_start_end.py #   random start and goal points
├── src/mapr_project.cpp     # ROS node: OMPL RRT* planner with the elevation cost
├── include/, launch/, maps/, rviz/, CMakeLists.txt, package.xml   # ROS package files
├── images/                  # original dataset from the ROS pipeline (images1/, images2/)
├── neural_network/          # Python 3, runs without ROS
│   ├── generate_data.py     #   pure-Python data generator (terrain + NumPy RRT*)
│   ├── preprocessing.py     #   image pairs -> .npy dataset
│   ├── unet.py              #   U-Net model
│   ├── train.py             #   training and testing
│   ├── compare.py           #   U-Net vs RRT* benchmark
│   ├── hyperparameters.py   #   default hyperparameters
│   ├── pytorchGraph.py      #   per-epoch training curves
│   └── requirements.txt
└── doc/                     # figures used in this README
```

## Installation

The neural network part needs only Python 3.8+ and runs on Linux, macOS and Windows. ROS is optional and is only needed for the original data pipeline (option A below).

```bash
git clone https://github.com/Mateusz-Grycmacher/mapr_project.git
cd mapr_project/neural_network

# Debian/Ubuntu: venv is a separate package (use your Python version, e.g. python3.12-venv)
sudo apt install python3-venv

python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

For training on an NVIDIA GPU, install a CUDA build of PyTorch (see [pytorch.org/get-started](https://pytorch.org/get-started/locally/) for the command that matches your driver), then check it:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

All commands below are run from `neural_network/` with the virtual environment active.

## Data generation

Each sample is a pair of PNG images: `images1/mapN.png` (map with start and goal) and `images2/mapN.png` (map with the RRT\* path). There are two ways to produce them.

### Option A: pure Python, no ROS (recommended)

`generate_data.py` reproduces the ROS pipeline with NumPy and OpenCV:

- **Terrain:** the same sinusoidal elevation map as `scripts/elevMap_create.py`, or with `--terrain random` a new random terrain for every sample, to test generalisation to unseen maps
- **Start and goal:** random cells more than 10 cells apart, as in `scripts/elevMap_start_end.py`
- **Planner:** RRT\* (choose-parent and rewiring, 5% goal bias) with the same objective as the C++ planner: path length + 10 × integral of the elevation cost along the path
- **Output:** the same image format as the ROS nodes, so `preprocessing.py` reads it unchanged

```bash
python generate_data.py --out ../data/train --samples 6000
python generate_data.py --out ../data/test  --samples 500 --seed 1
```

| Option | Default | Description |
|---|---|---|
| `--out` | `../data/train` | output folder (gets `images1/` and `images2/`) |
| `--samples` | 6000 | number of samples |
| `--terrain` | `fixed` | `fixed` (original map) or `random` (new map per sample) |
| `--iterations` | 3000 | RRT\* samples per path; more gives smoother, closer-to-optimal paths |
| `--workers` | all CPU cores | parallel processes |
| `--seed` | 0 | random seed; use a different one for the test set |
| `--start-index` | 1 | number of the first `mapN.png`, to append to an existing folder |

Generation takes about 1 s per sample per CPU core. `data/` is ignored by git.

### Option B: the original ROS pipeline

Requires ROS Melodic (Ubuntu 18.04) and a catkin workspace:

```bash
sudo apt-get install ros-melodic-map-server ros-melodic-dwa-local-planner libompl-dev ros-melodic-grid-map
cd ~/catkin_ws/src
git clone https://github.com/Mateusz-Grycmacher/mapr_project.git
cd ~/catkin_ws && catkin_make_isolated
source devel_isolated/setup.bash

roslaunch mapr_project mapr_project.launch        # elevation map
roslaunch mapr_project mapr_project_ompl.launch   # map with RRT* path drawing; saves one sample per second
```

The ROS nodes use the system Python, not the virtual environment above.

## Training and testing

```bash
# 1. image pairs -> NumPy datasets
python preprocessing.py --images ../data/train --output training_data.npy
python preprocessing.py --images ../data/test  --output testing_data.npy

# 2. train
python train.py train --data training_data.npy --publish

# 3. test the newest run on the separate test set
RUN=$(ls -td runs/model-* | head -1)
python train.py test --data testing_data.npy --model $RUN/u_net.pt --publish
```

Then compare the model with RRT\* on a fresh benchmark (generated on the fly, `--seed 2` by default, so it differs from the training and test sets):

```bash
python compare.py --model $RUN/u_net.pt --samples 300 --publish
```

Use the same `--terrain` and `--iterations` as for the training data. It writes `comparison.json` and `comparison.png` to the run directory.

`preprocessing.py --show` plots the first sample as a quick check.

Default hyperparameters (learning rate, weight decay, batch size, epochs, scheduler, early stopping, threshold, seed) live in `neural_network/hyperparameters.py`. These options override them for a single run:

| Option | Default | Description |
|---|---|---|
| `--epochs` | 30 | maximum number of epochs (early stopping after 8 without improvement) |
| `--batch` | 64 | batch size; lower it if the GPU runs out of memory |
| `--lr` | 0.001 | initial AdamW learning rate, halved after 3 epochs without a better validation IoU |
| `--filters` | 64 | filters in the first U-Net layer (64 gives ~47M parameters; 16 or 32 trains much faster on a CPU) |
| `--publish` | off | also copy the figures to `doc/` for this README |

The training curves are redrawn after every epoch, so they can be watched while training runs. `python pytorchGraph.py $RUN` redraws them for a finished run.

Each run is saved in `neural_network/runs/<model name>/`:

| File | Contents |
|---|---|
| `u_net.pt` | best checkpoint (by validation IoU) |
| `config.json` | hyperparameters used by the run and the dataset |
| `epoch_log.csv` | train and validation loss and validation metrics per epoch |
| `loss.png`, `metrics.png` | training curves, refreshed after every epoch |
| `validation.png` | examples from the best model |
| `testing.png`, `test_metrics.json` | written by the test mode |
| `comparison.png`, `comparison.json` | written by `compare.py` |

## Fixes in this version

- **Training target and metrics:** the network now predicts a path mask with BCE + Dice loss and is evaluated with IoU, Dice and start–goal connectivity. The earlier pixel-similarity score was close to 97% even for a network that only copies its input, so it did not measure path quality.
- **Post-processing:** the start and goal markers are joined with the predicted path before it is drawn.
- **Planner:** the clearance function in `src/mapr_project.cpp` read the x coordinate as y.
- **Scripts:** fixed the sinusoid terrain in `elevMap_create.py` and the index bounds check in `elevMap_start_end.py`.
