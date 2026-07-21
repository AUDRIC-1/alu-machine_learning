#!/usr/bin/env python3

import numpy as np
convolve_channels = __import__('4-convolve_channels').convolve_channels


if __name__ == '__main__':

    np.random.seed(0)
    images = np.random.randint(0, 256, (2, 32, 32, 3))
    print(images.shape)
    kernel = np.array([[[0, 0, 0], [-1, -1, -1], [0, 0, 0]],
                        [[-1, -1, -1], [5, 5, 5], [-1, -1, -1]],
                        [[0, 0, 0], [-1, -1, -1], [0, 0, 0]]])
    images_conv = convolve_channels(images, kernel, padding='valid')
    print(images_conv.shape)
    