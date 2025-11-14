# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
import logging
import os
import os.path as osp
import pickle
import re
import numpy as np
from sklearn.model_selection import train_test_split
from scipy.interpolate import interp1d
from sklearn.preprocessing import OneHotEncoder

root_path = './'
raw_skes_joints_pkl = osp.join(root_path, 'raw_skes_data.pkl')
save_path = './'

if not osp.exists(save_path):
    os.mkdir(save_path)

if __name__ == '__main__':
    with open(raw_skes_joints_pkl, 'rb') as fr:
        skes_joints = pickle.load(fr)  # a list

    num_skes = len(skes_joints)
    max_frames = max([ske_joints['num_frames'] for ske_joints in skes_joints])
    aligned_skes_joints = np.zeros((num_skes, max_frames, 42), dtype=np.float32)

    # 使用列表推导式提取动作类型和被试者编号
    matches = [re.match(r"\w+_\d+_\d+_(\d+)_(\d+)_\d+_\d+", ske_joints['name']) for ske_joints in skes_joints]
    actions_types = [int(match.group(1)) for match in matches if match]
    subject_ids = [int(match.group(2)) for match in matches if match]

    for idx, ske_joints in enumerate(skes_joints):
        joints = ske_joints['joints']
        joints = joints - np.tile(joints.iloc[:, :3].values, 14)
        aligned_skes_joints[idx,:joints.shape[0]] = joints

    # 将 actions_types 转换为二维数组，因为 OneHotEncoder 期望输入二维数组
    actions_types = np.array(actions_types).reshape(-1, 1)
    # 创建 OneHotEncoder 实例
    encoder = OneHotEncoder(sparse_output=False)
    # 进行 one-hot 编码
    label = encoder.fit_transform(actions_types)

    ##### cross-subject
    # 对 subject_ids 去重
    unique_subject_ids = np.unique(subject_ids)
    # 随机打乱唯一的 subject_ids
    np.random.shuffle(unique_subject_ids)

    train_size = int(len(unique_subject_ids) * 0.2)

    # 划分 train_ids 和 test_ids
    train_ids = unique_subject_ids[:train_size]
    test_ids = unique_subject_ids[train_size:]

    # Get indices of test data
    test_indices = np.empty(0)
    train_indices = np.empty(0)

    for idx in test_ids:
        temp = np.where(subject_ids == idx)[0]  # 0-based index
        test_indices = np.hstack((test_indices, temp)).astype(np.int32)

    # Get indices of training data
    for train_id in train_ids:
        temp = np.where(subject_ids == train_id)[0]  # 0-based index
        train_indices = np.hstack((train_indices, temp)).astype(np.int32)

    train_x = aligned_skes_joints[train_indices]
    train_y = label[train_indices]
    test_x = aligned_skes_joints[test_indices]
    test_y = label[test_indices]

    np.savez('tennis.npz', x_train=train_x, y_train=train_y, x_test=test_x, y_test=test_y)