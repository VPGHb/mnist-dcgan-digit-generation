# MNIST data

The notebook calls [Keras MNIST](https://keras.io/api/datasets/mnist/) through `tf.keras.datasets.mnist.load_data()`. Keras downloads the data into its local cache on first use.

The original training split has 60,000 images of shape 28 × 28. Each image becomes a float32 tensor of shape 28 × 28 × 1. Subtracting 127.5 and dividing by 127.5 maps black to −1 and white to 1. The generator uses tanh for the same range.

I used labels to display one real example of each digit. Training only uses the images. The binary targets identify real and generated samples. The model receives no requested digit class. The 10,000 test examples do not enter training or evaluation.

The real example grid is in figures/. The generated grids and GIF are outputs of the trained generator. No dataset archive or model weights are bundled.
