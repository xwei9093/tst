"""
卡尔曼滤波器
用于目标跟踪的状态预测
"""

import numpy as np
import scipy.linalg


class KalmanFilter:
    """
    卡尔曼滤波器
    状态向量: [cx, cy, w, h, vx, vy, vw, vh]
    8维状态，包含位置、尺寸和速度
    """

    def __init__(self):
        ndim = 4
        dt = 1.0

        self._motion_mat = np.eye(2 * ndim, 2 * ndim)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt

        self._update_mat = np.eye(ndim, 2 * ndim)

        self._std_weight_position = 1.0 / 20
        self._std_weight_velocity = 1.0 / 160

    def initiate(self, measurement):
        """创建跟踪状态"""
        mean_pos = measurement
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]

        std = np.array([
            self._std_weight_position * measurement[2],
            self._std_weight_position * measurement[3],
            self._std_weight_position * measurement[2],
            self._std_weight_position * measurement[3],
            self._std_weight_velocity * measurement[2],
            self._std_weight_velocity * measurement[3],
            self._std_weight_velocity * measurement[2],
            self._std_weight_velocity * measurement[3],
        ])
        covariance = np.diag(std ** 2)
        return mean, covariance

    def predict(self, mean, covariance):
        """预测下一步状态"""
        std_pos = np.array([
            self._std_weight_position * mean[2],
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[2],
            self._std_weight_position * mean[3],
        ])
        std_vel = np.array([
            self._std_weight_velocity * mean[2],
            self._std_weight_velocity * mean[3],
            self._std_weight_velocity * mean[2],
            self._std_weight_velocity * mean[3],
        ])

        motion_cov = np.diag(np.r_[std_pos, std_vel] ** 2)

        mean = np.dot(self._motion_mat, mean)
        covariance = np.dot(np.dot(self._motion_mat, covariance), self._motion_mat.T) + motion_cov

        return mean, covariance

    def project(self, mean, covariance):
        """投影到测量空间"""
        std = np.array([
            self._std_weight_position * mean[2],
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[2],
            self._std_weight_position * mean[3],
        ])
        innovation_cov = np.diag(std ** 2)

        mean = np.dot(self._update_mat, mean)
        covariance = np.dot(np.dot(self._update_mat, covariance), self._update_mat.T)

        return mean, covariance + innovation_cov

    def update(self, mean, covariance, measurement):
        """更新状态"""
        projected_mean, projected_cov = self.project(mean, covariance)

        chol_factor, lower = scipy.linalg.cho_factor(
            projected_cov, lower=True, check_finite=False
        )
        kalman_gain = scipy.linalg.cho_solve(
            (chol_factor, lower),
            np.dot(projected_cov, self._update_mat.T).T,
            check_finite=False,
        ).T

        innovation = measurement - projected_mean

        new_mean = mean + np.dot(kalman_gain, innovation)
        new_covariance = covariance - np.dot(kalman_gain, projected_cov)

        return new_mean, new_covariance

    def gating_distance(self, mean, covariance, measurements, only_position=False):
        """计算马氏距离"""
        mean, covariance = self.project(mean, covariance)

        if only_position:
            mean = mean[:2]
            covariance = covariance[:2, :2]
            measurements = measurements[:, :2]

        cholesky_factor = np.linalg.cholesky(covariance)
        d = measurements - mean
        z = scipy.linalg.solve_triangular(
            cholesky_factor, d.T, lower=True, check_finite=False, overwrite_b=True
        )
        squared_maha = np.sum(z * z, axis=0)
        return squared_maha
