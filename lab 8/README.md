# Lab 8 --- Image Denoising with a Denoising Autoencoder Aim



To build and train a denoising autoencoder that removes Gaussian noise
from images and reconstructs clean images.



## Dataset Used



MNIST handwritten-digit dataset from `tensorflow.keras.datasets.mnist`.
It contains 28 × 28 grayscale images. Pixel values are scaled to the
range \[0, 1].



## Results



The autoencoder is trained with noisy images as input and the
corresponding clean images as targets, using MSE loss and the Adam
optimizer. The output comparison displays the original, noisy, and
denoised images. The denoised images are expected to be cleaner than the
noisy images, although some blurriness may remain.

