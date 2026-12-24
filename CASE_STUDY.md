# Following the same 16 inputs through training

At epoch 10, most of the baseline grid showed pieces of strokes. By epoch 50 I could pick out a 9 in the top left and a 3 just below it. Following those positions over time helped me see which strokes joined up and which shapes stayed ambiguous.

![Training progression](figures/baseline_progress.gif)

## Why fix the inputs?

Training draws fresh Gaussian noise for each batch. For display I used a separate fixed matrix of 16 rows and 128 columns. The baseline and ReLU take the first 100 coordinates. The custom generator takes all 128. I compare the same positions within each run, but a position across different models need not represent the same digit.

## What the losses measure

The discriminator adds two mean binary cross-entropies, one with target 1 for real images and one with target 0 for generated images. The generator uses the same fake logits with target 1. This non-saturating loss gives a stronger signal when the discriminator confidently rejects a generated image. Each CSV row records the mean batch losses for an epoch.

### Baseline · [100 epochs](results/baseline.csv)
![Baseline loss curves](figures/baseline.png)

The generator loss rose to about 1.36 at epoch 27 before dropping below 1 by epoch 40. The samples became more recognizable even though the loss did not decrease steadily.

### ReLU · [50 epochs](results/relu.csv)
![ReLU loss curves](figures/relu.png)

I changed the generator’s hidden activations from LeakyReLU with slope 0.3 to ReLU. I kept the discriminator unchanged. ReLU sets negative activations to zero. I wanted to see how much that change affected the strokes under the same training schedule.

### Custom · [50 epochs](results/custom.csv)
![Custom loss curves](figures/custom.png)

I increased the latent width to give the generator more input coordinates. That added 28 × 12,544 = 351,232 weights to the first dense layer. Cutting the batch size from 256 to 128 changed the number of updates from 235 to 469 per epoch. I also doubled both learning rates and reduced the Adam betas to give recent gradients more influence.

At 50 epochs the custom run had 23,450 updates per network compared with 11,750 for the baseline. Comparing the same number of epochs therefore answers a different question from comparing the same number of updates. I would control for both in a follow-up.

## Recovering a run

The checkpoint tracks the models, both optimizers, epoch, history, fixed inputs and noise generator. The notebook checks the configuration before restoring and retains three recent checkpoints. I kept those large files local. The recorded grids, histories and comparison table are small enough to inspect directly.
