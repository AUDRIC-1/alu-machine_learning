#!/usr/bin/env python3
"""Pooling on images"""
import numpy as np


def pool(images, kernel_shape, stride, mode='max'):
    """Performs pooling on images"""
    m, h, w, c = images.shape
    kh, kw = kernel_shape
    sh, sw = stride

    oh = (h - kh) // sh + 1
    ow = (w - kw) // sw + 1

    output = np.zeros((m, oh, ow, c))

    for i in range(oh):
        for j in range(ow):
            y = i * sh
            x = j * sw
            patch = images[:, y:y + kh, x:x + kw, :]
            if mode == 'max':
                output[:, i, j, :] = np.max(patch, axis=(1, 2))
            else:
                output[:, i, j, :] = np.mean(patch, axis=(1, 2))

    return output
