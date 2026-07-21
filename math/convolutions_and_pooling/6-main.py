#!/usr/bin/env python3

import numpy as np
pool = __import__('6-pool').pool


if __name__ == '__main__':

    np.random.seed(0)
    images = np.random.randint(0, 256, (2, 32, 32, 3))
    print(images.shape)
    images_pool = pool(images, (2, 2), (2, 2), mode='avg')
    print(images_pool.shape)