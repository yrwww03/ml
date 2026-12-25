## Test accuracy (%, mean ± standard deviation over seeds)

| Strategy | 10 per class | 50 per class |
|---|---|---|
| From scratch | 57.8 | 56.7 |
| Pretrained, frozen | 81.7 | 87.9 |
| Pretrained, fully fine-tuned | 82.9 | 91.7 |

## Benefit of pretraining (percentage points over training from scratch)

| Strategy | 10 per class | 50 per class |
|---|---|---|
| Pretrained, frozen | +23.9 | +31.2 |
| Pretrained, fully fine-tuned | +25.1 | +35.0 |

## Training time per run (seconds, evaluation excluded)

| Strategy | 10 per class | 50 per class |
|---|---|---|
| From scratch | 2.0 | 2.0 |
| Pretrained, frozen | 0.9 | 0.9 |
| Pretrained, fully fine-tuned | 2.0 | 2.0 |

## Partial unfreezing at 50 images per class

| Trained part | Trained parameters | Test accuracy (%) | Training time (s) |
|---|---|---|---|
| Final layer | 5,130 | 87.9 | 0.9 |
| Last stage | 8,398,858 | 91.6 | 1.1 |
| Last two stages | 10,498,570 | 92.8 | 1.3 |
| All layers | 11,181,642 | 91.7 | 2.0 |

## Learning-rate search (validation accuracy, %)

| Strategy | Images per class | Chosen rate | All rates tried |
|---|---|---|---|
| Pretrained, fully fine-tuned | 10 | 0.01 | 0.001: 75.6, 0.01: 88.4, 0.1: 26.5 |
| Pretrained, fully fine-tuned | 50 | 0.01 | 0.001: 77.7, 0.01: 93.1, 0.1: 17.8 |
| Pretrained, frozen | 10 | 0.1 | 0.001: 54.0, 0.01: 85.8, 0.1: 86.2, 1.0: 83.7 |
| Pretrained, frozen | 50 | 0.1 | 0.001: 54.6, 0.01: 87.6, 0.1: 89.2, 1.0: 87.6 |
| Pretrained, last stage trained | 50 | 0.01 | 0.001: 78.2, 0.01: 92.2, 0.1: 90.4 |
| Pretrained, last two stages trained | 50 | 0.01 | 0.001: 77.4, 0.01: 93.4, 0.1: 81.0 |
| From scratch | 10 | 0.01 | 0.001: 45.8, 0.01: 58.6, 0.1: 41.6 |
| From scratch | 50 | 0.01 | 0.001: 45.8, 0.01: 59.1, 0.1: 39.2 |
