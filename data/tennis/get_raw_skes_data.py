# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
import logging
import os
import os.path as osp
import pickle

import numpy as np
import pandas as pd

def get_raw_bodies_data(skes_path, ske_name):
    ske_file = osp.join(skes_path, ske_name + '.csv')
    skes = pd.read_csv(ske_file, header=None)
    return {'name': ske_name, 'joints': skes, 'num_frames': skes.shape[0]}


def get_raw_skes_data():
    skes_name = np.array([x.split('.')[0] for x in os.listdir(skes_path)])
    num_files = skes_name.size
    print('Found %d available skeleton files.' % num_files)

    raw_skes_data = []

    for (idx, ske_name) in enumerate(skes_name):
        bodies_data = get_raw_bodies_data(skes_path, ske_name)
        raw_skes_data.append(bodies_data)
        if (idx + 1) % 1000 == 0:
            print('Processed: %.2f%% (%d / %d)' % \
                  (100.0 * (idx + 1) / num_files, idx + 1, num_files))

    with open(save_data_pkl, 'wb') as fw:
        pickle.dump(raw_skes_data, fw, pickle.HIGHEST_PROTOCOL)

    print('Saved data into %s' % save_data_pkl)


if __name__ == '__main__':
    save_path = './'
    skes_path = '/mnt/c/datasets/tennis_data/'

    save_data_pkl = osp.join(save_path, 'raw_skes_data.pkl')
    get_raw_skes_data()