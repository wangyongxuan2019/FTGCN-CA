#读取tennis.npz文件
import numpy as np

data = np.load('ttmd_cut_hum.npz')
print(data.files)
x_train = data['x_train']
print(x_train.shape)
y_train = data['y_train']
print(y_train.shape)
x_test = data['x_test']
print(x_test.shape)
y_test = data['y_test']
print(y_test.shape)