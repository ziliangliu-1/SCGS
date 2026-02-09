import numpy as np


def rt2mat(R, T):
    mat = np.eye(4)
    mat[0:3, 0:3] = R
    mat[0:3, 3] = T
    return mat


def skew_sym_mat(x):
    ssm = np.zeros((3, 3))
    ssm[0, 1] = -x[2]
    ssm[0, 2] = x[1]
    ssm[1, 0] = x[2]
    ssm[1, 2] = -x[0]
    ssm[2, 0] = -x[1]
    ssm[2, 1] = x[0]
    return ssm


def SO3_exp(theta):

    W = skew_sym_mat(theta)
    W2 = W @ W
    angle = np.linalg.norm(theta)
    I = np.eye(3)
    if angle < 1e-5:
        return I + W + 0.5 * W2
    else:
        return (
            I
            + (np.sin(angle) / angle) * W
            + ((1 - np.cos(angle)) / (angle**2)) * W2
        )

def V(theta):
    I = np.eye(3)
    W = skew_sym_mat(theta)
    W2 = W @ W
    angle = np.linalg.norm(theta)
    if angle < 1e-5:
        V = I + 0.5 * W + (1.0 / 6.0) * W2
    else:
        V = (
            I
            + W * ((1.0 - np.cos(angle)) / (angle**2))
            + W2 * ((angle - np.sin(angle)) / (angle**3))
        )
    return V


def SE3_exp(tau):

    rho = tau[:3]
    theta = tau[3:]
    R = SO3_exp(theta)
    # print("R:", R)
    t = V(theta) @ rho
    # print("t:", t)

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T

