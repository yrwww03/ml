# How Much Does ImageNet Pretraining Help When Labels Are Scarce?

A study of transfer learning on satellite images, using ResNet-18 and EuroSAT.

- **Experiment 1:** training from scratch, frozen pretrained features, and full fine-tuning, with 10, 50, 200, and 1,000 training images per class.
- **Experiment 2:** at 50 images per class, training only the last one or two stages of the pretrained network.

## Files

| File | Purpose |
|---|---|
| `run_all.py` | Runs everything: learning-rate search, then the final runs |
| `experiment.py` | Experiment grid, data splits, learning-rate search, saving and resuming |
| `train.py` | EuroSAT loading, the ResNet-18 strategies, one training run |
| `analyze.py` | Tables and figures |
| `test_logic.py` | Quick checks that need no PyTorch, data, or GPU |

## How to run

Run this on the computer with the NVIDIA GPU, not on the lab machine. All commands are for PowerShell.

**1. Install.** Get the code and create an environment:

```powershell
git clone https://github.com/yrwww03/ml.git
cd ml
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install `torch` and `torchvision` with the CUDA command from <https://pytorch.org/get-started/locally/>. On Windows, a plain `pip install torch` installs a version that cannot use the GPU. Then:

```powershell
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m unittest test_logic
```

The second command must print `True`.

**2. Test run.** This runs the whole pipeline in miniature. It also downloads EuroSAT (about 90 MB) and the ResNet-18 weights (about 45 MB), and prints a rough time for the full experiment.

```powershell
python run_all.py --smoke --data-dir data
python analyze.py --out-dir results_smoke
```

The accuracy from the test run means nothing, because each model trains for only 50 steps. Push the output so the figures can be checked:

```powershell
git add results_smoke
git commit -m "Add test run output"
git push
```

**3. Full experiment.** This is 42 final runs plus 42 to 56 learning-rate search runs. If it stops, run the same command again and it continues where it left off.

```powershell
python run_all.py --data-dir data --out-dir results
python analyze.py --out-dir results
python -m pip freeze | Out-File -Encoding ascii requirements-lock.txt
```

**If something goes wrong**

| Problem | What to do |
|---|---|
| Out of GPU memory | Add `--batch-size 32` |
| Every run says `DIVERGED` | Add `--no-amp` (some older GPUs have trouble with mixed precision) |
| The estimated time is too long | Add `--image-size 128` |

These options change the experiment, so use the same ones for every run, with a new `--out-dir`.

## What to bring back

Push the results and the exact package versions. The `results` folder is small and has no model weights. Git ignores the dataset and the virtual environment.

```powershell
git add results requirements-lock.txt
git commit -m "Add experiment results"
git push
```

If something failed, also bring back the full traceback.

`python analyze.py --out-dir results --no-figures` rebuilds the tables without installing anything.

## Design choices for the Methods section

- **Data:** EuroSAT RGB, 27,000 images of 64×64 pixels in 10 classes. The fixed test set has 500 images per class and the fixed validation set has 100 per class. Training images come from the rest.
- **Training subsets:** each seed draws its own subset, and all strategies share it. Smaller subsets are contained in larger ones.
- **Preprocessing:** resize to 224×224, ImageNet normalization, and random horizontal and vertical flips during training. This is the same for every strategy.
- **Optimization:** SGD with momentum 0.9, weight decay 1e-4, batch size 64, and 3,000 steps for every run. The learning rate warms up for 5% of the steps, then follows a cosine decay.
- **Learning rate:** chosen separately for each strategy and training size, on validation data, with a seed not used in the final runs. The grid is 0.001, 0.01, and 0.1. If the best value is at an edge, the next power of ten is also tried, between 0.0001 and 1.
- **Frozen layers:** their batch-norm statistics stay fixed too.
- **Reporting:** test accuracy after the last step, never the best step. The test set is used only in the final runs. Results are the mean and standard deviation over 3 seeds.

## Limitations to mention in the paper

- The validation set has 1,000 labelled images, more than the smallest training sets. Someone with truly scarce labels could not tune this carefully.
- Three seeds give only a rough idea of the variation between runs.
- There is one network and one dataset, so the results may not hold for others.
- All strategies get the same number of steps, but training from scratch may still benefit from more. Check whether its learning curves have levelled off.
- The split is random, so training and test images may show nearby places. Accuracy in a new region could be lower.
- Fixed seeds make runs comparable, but GPU results are not identical bit for bit.
