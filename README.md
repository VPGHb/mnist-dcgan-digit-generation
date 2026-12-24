# Generating handwritten digits with a DCGAN

I wanted to see when random noise would start to look like handwriting. I kept the same 16 inputs and watched how the generator drew each digit as it trained. The biggest change I could see happened between epochs 10 and 50. By epoch 100 some shapes looked cleaner, but a few were still hard to read.

![Baseline digits from the same inputs at epochs 10, 50 and 100](figures/baseline_10_50_100.png)

![The same 16 noise vectors gradually turn into handwritten digits over 100 training epochs](figures/baseline_progress.gif)

[Open the GIF](figures/baseline_progress.gif) · [Experiment notes](CASE_STUDY.md) · [Epoch 50 results](results/comparison_at_50.csv)

## Data and tools

I used 60,000 grayscale MNIST images of handwritten digits. I scaled each pixel with `(x - 127.5) / 127.5` so the real images and generator output shared the same range of −1 to 1. I left the 10,000 test images unused. [Data details](DATA.md)

![Real MNIST training digits](figures/mnist_real_examples.png)

I trained on a Tesla T4 in Google Colab with TensorFlow and Keras. NumPy supplied the fixed inputs. I used pandas, Matplotlib and ImageIO to record losses, compare grids and build the animation.

## How the networks work

```mermaid
flowchart LR
 Z["Gaussian noise · 100 or 128 values"] --> F["Dense 12544 → 7×7×256"]
 F --> A["Transpose conv · 7×7×128"]
 A --> B["Transpose conv · 14×14×64"]
 B --> C["Tanh · 28×28×1"]
```

The generator learns to turn a point in latent space into a digit. I used batch normalization and a hidden activation after the dense layer and first two transposed convolutions. The three 5×5 kernels use strides 1, 2 and 2.

```mermaid
flowchart LR
 R["Real digit"] --> A["Conv 64 · 14×14"]
 G["Generated digit"] --> A
 A --> B["Conv 128 · 7×7"]
 B --> C["Flatten 6272 → one logit"]
```

Each discriminator convolution uses a 5×5 kernel, stride 2, LeakyReLU and 30% dropout. The discriminator tries to give real images a high score and generated images a low score. The generator tries to raise the score of generated images. Two gradient tapes and separate Adam optimizers update the networks on each batch.

## Comparing the first 50 epochs

| Run | Generator activation | Noise width | Batch | Both learning rates | Adam β₁ / β₂ | G loss | D loss | Minutes |
|---|---|---:|---:|---:|---|---:|---:|---:|
| Baseline | LeakyReLU | 100 | 256 | 0.0001 | 0.9 / 0.999 | 0.9953 | 1.2161 | 11.27 |
| ReLU | ReLU | 100 | 256 | 0.0001 | 0.9 / 0.999 | 0.7873 | 1.3319 | 10.86 |
| Custom | LeakyReLU | 128 | 128 | 0.0002 | 0.5 / 0.99 | 0.8263 | 1.3004 | 11.73 |

Minutes sum the logged training times for epochs 1–50. I continued the baseline to epoch 100, where the generator loss was 0.9285 and discriminator loss was 1.2396.

![Baseline, ReLU and custom samples at epoch 50](figures/all_models_at_50.png)

## What I learned

ReLU had the lowest generator loss at epoch 50. I found more digits easy to recognize in the custom grid, especially the 8, 0 and 6 in the third row. That difference made me look at the images alongside the losses. A GAN loss depends on the other network’s performance, so ranking the generators by loss alone can be misleading.

I compared one run per setup and only 16 fixed samples in each grid. I changed several settings together in the custom run. I would next vary one setting at a time, repeat across seeds and check larger samples for variety and repeated shapes.

## Run the project

1. Upload [experiment.ipynb](experiment.ipynb) to Google Colab and select a GPU. See [requirements.txt](requirements.txt) for dependencies. For a local GPU notebook use a TensorFlow-compatible environment and run `python -m pip install -r requirements.txt`.
2. Set ROOT to a writable directory. The default `runs/dcgan` is temporary in Colab. Choose persistent storage before training if you need to resume.
3. Enter an integer seed when prompted. Use the same value to resume. I kept the original seed private because it was a personal identifier. A different seed changes the generated samples.
4. Run the cells in order. The baseline milestones continue the same run. ReLU and custom create independent models. The last two cells compare all three and export the GIF. Keep each run’s full directory to resume later.

## References and code origins

I adapted Kiran Balagani’s supplied `myfirstgan.py` example for the experiment comparisons. I used AI assistance with the training workflow, checkpointing and documentation.

- [Goodfellow et al., Generative Adversarial Nets](https://arxiv.org/abs/1406.2661)
- [Radford et al., Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks](https://arxiv.org/abs/1511.06434)
- [TensorFlow DCGAN tutorial](https://www.tensorflow.org/tutorials/generative/dcgan)
- [MNIST via Keras](https://keras.io/api/datasets/mnist/)
