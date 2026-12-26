## Test accuracy (%, mean ± standard deviation over seeds)

| Strategy | 10 per class | 50 per class | 200 per class | 1,000 per class |
|---|---|---|---|---|
| From scratch | 63.1 ± 3.0 | 81.8 ± 0.3 | 91.1 ± 0.3 | 95.4 ± 0.2 |
| Pretrained, frozen | 82.6 ± 0.5 | 89.8 ± 0.5 | 92.7 ± 0.2 | 94.3 ± 0.1 |
| Pretrained, fully fine-tuned | 85.5 ± 1.0 | 94.7 ± 0.3 | 97.1 ± 0.2 | 98.3 ± 0.1 |

## Benefit of pretraining (percentage points over training from scratch)

| Strategy | 10 per class | 50 per class | 200 per class | 1,000 per class |
|---|---|---|---|---|
| Pretrained, frozen | +19.5 ± 2.6 | +8.0 ± 0.7 | +1.6 ± 0.4 | -1.1 ± 0.2 |
| Pretrained, fully fine-tuned | +22.4 ± 2.1 | +12.9 ± 0.3 | +6.0 ± 0.4 | +2.9 ± 0.1 |

## Training time per run (seconds, evaluation excluded)

| Strategy | 10 per class | 50 per class | 200 per class | 1,000 per class |
|---|---|---|---|---|
| From scratch | 181.1 ± 45.6 | 190.5 ± 31.3 | 188.0 ± 29.1 | 160.5 ± 44.0 |
| Pretrained, frozen | 85.9 ± 17.5 | 87.0 ± 18.7 | 74.8 ± 14.1 | 73.1 ± 23.3 |
| Pretrained, fully fine-tuned | 189.5 ± 32.0 | 190.2 ± 30.5 | 171.0 ± 34.2 | 160.0 ± 43.8 |

## Partial unfreezing at 50 images per class

| Trained part | Trained parameters | Test accuracy (%) | Training time (s) |
|---|---|---|---|
| Final layer | 5,130 | 89.8 ± 0.5 | 87.0 ± 18.7 |
| Last stage | 8,398,858 | 93.4 ± 0.3 | 85.2 ± 23.2 |
| Last two stages | 10,498,570 | 94.2 ± 0.5 | 101.7 ± 28.7 |
| All layers | 11,181,642 | 94.7 ± 0.3 | 190.2 ± 30.5 |

## Learning-rate search (validation accuracy, %)

| Strategy | Images per class | Chosen rate | All rates tried |
|---|---|---|---|
| Pretrained, fully fine-tuned | 10 | 0.01 | 0.001: 87.0, 0.01: 87.2, 0.1: 65.0 |
| Pretrained, fully fine-tuned | 50 | 0.01 | 0.001: 94.8, 0.01: 95.2, 0.1: 77.2 |
| Pretrained, fully fine-tuned | 200 | 0.01 | 0.001: 96.6, 0.01: 98.3, 0.1: 89.6 |
| Pretrained, fully fine-tuned | 1000 | 0.01 | 0.001: 98.1, 0.01: 99.1, 0.1: 90.4 |
| Pretrained, frozen | 10 | 0.001 | 0.0001: 84.7, 0.001: 86.5, 0.01: 85.9, 0.1: 86.1 |
| Pretrained, frozen | 50 | 0.01 | 0.001: 91.1, 0.01: 92.0, 0.1: 91.4 |
| Pretrained, frozen | 200 | 0.01 | 0.001: 91.7, 0.01: 94.0, 0.1: 93.7 |
| Pretrained, frozen | 1000 | 0.1 | 0.001: 92.7, 0.01: 95.8, 0.1: 96.2, 1.0: 95.4 |
| Pretrained, last stage trained | 50 | 0.01 | 0.001: 94.2, 0.01: 94.7, 0.1: 94.2 |
| Pretrained, last two stages trained | 50 | 0.01 | 0.001: 94.8, 0.01: 95.1, 0.1: 93.6 |
| From scratch | 10 | 0.01 | 0.001: 64.2, 0.01: 64.5, 0.1: 60.0 |
| From scratch | 50 | 0.01 | 0.001: 81.0, 0.01: 81.9, 0.1: 81.4 |
| From scratch | 200 | 0.01 | 0.001: 88.9, 0.01: 91.0, 0.1: 90.8 |
| From scratch | 1000 | 0.01 | 0.001: 91.1, 0.01: 94.8, 0.1: 94.5 |
