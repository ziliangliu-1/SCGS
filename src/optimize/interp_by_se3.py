import numpy as np
from scipy.linalg import logm, expm
from scipy.spatial.transform import Rotation
from scipy.spatial.transform import Rotation as R

def homogeneous_matrix_to_pose(matrix):
    position = matrix[:3, 3]
    rotation_quat = R.from_matrix(matrix[:3, :3]).as_quat()
    return np.concatenate((position, rotation_quat))

def pose_to_homogeneous_matrix(pose):
    # x, y, z, qx, qy, qz, qw
    position = np.array(pose[:3])
    rotation_quat = pose[3:]
    rotation_matrix = R.from_quat(rotation_quat).as_matrix()

    homogeneous_matrix = np.eye(4)
    homogeneous_matrix[:3, :3] = rotation_matrix
    homogeneous_matrix[:3, 3] = position

    return homogeneous_matrix

def my_slerp(rotation1, rotation2, alpha):
    quat1 = rotation1.as_quat()
    quat2 = rotation2.as_quat()

    cos_half_theta = np.dot(quat1, quat2)
    if np.abs(cos_half_theta) >= 1.0:
        return rotation1
    if cos_half_theta < 0: 
        quat2 = -quat2
        cos_half_theta = -cos_half_theta

    half_theta = np.arccos(cos_half_theta)
    sin_half_theta = np.sqrt(1 - cos_half_theta * cos_half_theta)

    if np.abs(sin_half_theta) < 1e-6:
        return rotation1

    ratio_a = np.sin((1 - alpha) * half_theta) / sin_half_theta
    ratio_b = np.sin(alpha * half_theta) / sin_half_theta
    
    interpolated_quaternion = (quat1 * ratio_a + quat2 * ratio_b)
    return R.from_quat(interpolated_quaternion)

def interpolate_pose(pose1, pose2, timestamp1, timestamp2, current_timestamp):
    alpha = (current_timestamp - timestamp1) / (timestamp2 - timestamp1)

    position1 = np.array(pose1[:3])
    position2 = np.array(pose2[:3])
    interpolated_position = (1 - alpha) * position1 + alpha * position2
    rotation1 = R.from_quat(pose1[3:])
    rotation2 = R.from_quat(pose2[3:])
    interpolated_rotation = my_slerp(rotation1, rotation2, alpha).as_quat()

    return np.concatenate((interpolated_position, interpolated_rotation))

def se3_matrix_to_vector(xi_matrix):
    omega_hat = xi_matrix[:3, :3]
    v = xi_matrix[:3, 3]
    
    omega = np.array([omega_hat[2,1], omega_hat[0,2], omega_hat[1,0]])
    
    twist = np.concatenate([v, omega])
    return twist.reshape(6, 1)

def pose_interpolation_with_gradient(T1, T2, t1, t2, t):

    alpha = (t - t1) / (t2 - t1)
    

    xi = logm(np.linalg.inv(T1) @ T2)

    T = T1 @ expm(alpha * xi)
    
    dT_dalpha = se3_matrix_to_vector(xi)
    dalpha_dt = 1.0 / (t2 - t1)
    dT_dt = dT_dalpha * dalpha_dt
    
    return T, dT_dt



def pose_interpolation_with_gradient_twist(T1, T2, t1, t2, t):
    alpha = (t - t1) / (t2 - t1)
    
    xi = logm(np.linalg.inv(T1) @ T2)
    
    T = T1 @ expm(alpha * xi)
    
    dalpha_dt = 1.0 / (t2 - t1)
    
    twist = se3_matrix_to_vector(xi)  
    twist_dt = twist * dalpha_dt  # (6×1)
    
    return T, twist_dt



    
