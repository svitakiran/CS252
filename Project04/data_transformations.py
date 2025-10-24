'''data_transformations.py
YOUR NAME HERE
Performs translation, scaling, and rotation transformations on data
CS 251 / 252: Data Analysis and Visualization
Spring 2025

NOTE: All functions should be implemented from scratch using basic NumPy WITHOUT loops and high-level library calls.
'''
import numpy as np


def normalize(data):
    '''Perform min-max normalization of each variable in a dataset.

    Parameters:
    -----------
    data: ndarray. shape=(N, M). The dataset to be normalized.

    Returns:
    -----------
    ndarray. shape=(N, M). The min-max normalized dataset.
    '''
    min = np.min(data, axis = 0)
    max = np.max(data, axis = 0)
    return (data - min) / (max - min)


def center(data):
    '''Center the dataset.

    Parameters:
    -----------
    data: ndarray. shape=(N, M). The dataset to be centered.

    Returns:
    -----------
    ndarray. shape=(N, M). The centered dataset.
    '''
    mean = np.mean(data, axis=0)
    return data - mean


def rotation_matrix_3d(degrees, axis='x'):
    '''Make a 3D rotation matrix for rotating the dataset about ONE variable ("axis").

    Parameters:
    -----------
    degrees: float. Angle (in degrees) by which the dataset should be rotated.
    axis: str. Specifies the variable about which the dataset should be rotated. Assumed to be either 'x', 'y', or 'z'.

    Returns:
    -----------
    ndarray. shape=(3, 3). The 3D rotation matrix.

    NOTE: This method just CREATES and RETURNS the rotation matrix. It does NOT actually PERFORM the rotation!
    '''
    theta = np.radians(degrees)
    cosT, sinT = np.cos(theta), np.sin(theta)

    if axis == 'x':
        return np.array([
            [1, 0, 0],
            [0, cosT, -sinT],
            [0, sinT, cosT]
        ])
    elif axis == 'y':
        return np.array([
            [cosT, 0, sinT],
            [0, 1, 0],
            [-sinT, 0, cosT]
        ])
    elif axis == 'z':
        return np.array([
            [cosT, -sinT, 0],
            [sinT, cosT, 0],
            [0, 0, 1]
        ])
