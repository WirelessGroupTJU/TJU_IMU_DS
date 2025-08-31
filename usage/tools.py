import numpy as np
import math
import os.path as osp
import torch
import h5py
import ipdb as pdb
from itertools import compress

def read_file(file_name, encoding=None):
    file_=open(file_name, 'r', encoding=encoding)
    str_list = file_.read().splitlines()
    file_.close()
    return str_list

def str2np(s):
    return np.array(s, dtype='S')

def save_h5(filename, obj, utf=False, mode='w'):
    f=h5py.File(filename,mode)
    if hasattr(obj, '__dict__'):
        __dict__ = obj.__dict__
    else:
        __dict__ = obj
    for v,k in zip(__dict__.values(), __dict__.keys()):
        if hasattr(v,'__len__'):
            if len(v)>0:
                if (type(v[0])==str):
                    if not utf:
                        v = str2np(v)
                    else:
                        v = np.array(v, h5py.string_dtype(encoding='utf-8'))
        f[k]=v
    f.close()

def print_cfg_params(obj, cfg, log):
    for key in cfg.keys():
        if key in obj.__dict__:
            log.info(f"self.{key}={obj.__dict__[key]}")

def list_mask(l, m):
    return list(compress(l, m))

def list_ind(l, ind):
    return [l[i] for i in ind]

def gram_matrix(xs, variance):
    return np.exp(-(xs[:, None] - xs[None, :])**2 / (2*variance))

def gaussian_process_sample(xs, variance=1):
    mean = np.zeros_like(xs)
    gram = gram_matrix(xs, variance)
    return np.random.multivariate_normal(mean, gram)

def rotate_locations(locations, angles):
    # locations = torch.rand((10, 1, 2))
    # angles = torch.rand((10,1,1))
    locations = locations[:, None, :]
    angles = angles[:, None, None]
    rotate_matrix = torch.cat((torch.cat((torch.cos(angles), torch.sin(angles)), dim=2),torch.cat((-torch.sin(angles),torch.cos(angles)), dim=2)), dim=1)
    return torch.bmm(locations, rotate_matrix)

def get_info(folder):
    infos = read_file(osp.join(folder, 'info.yaml'))
    info = {}
    for _ in infos:
        key = _[:_.index(':')]
        val = _[_.index(':')+1:].strip()
        info[key] = val
    return info

class RandomHoriRotate:
    def __init__(self, max_angle, max_per=1):
        self._max_angle = np.deg2rad(max_angle)
        self._max_per = max_per

    @property
    def max_angle(self):
        return self._max_angle * self._max_per

    def __call__(self, acc, gys, *targs):
        angle = np.array(np.random.random() * self.max_angle - self.max_angle/2).astype('float32')
        rm = np.array([[math.cos(angle), -math.sin(angle)],
                       [math.sin(angle), math.cos(angle)]])
        acc_aug = np.copy(acc)
        gys_aug = np.copy(gys)
        acc_aug[:, :2] = np.matmul(rm, acc[:, :2].T).T
        gys_aug[:, :2] = np.matmul(rm, gys[:, :2].T).T
        targs_aug = []
        for targ in targs:
            if targ is not None:
                targ_aug = np.copy(targ)
                targ_aug[:2] = np.matmul(rm, targ[:2].T).T
                targs_aug.append(targ_aug)
            else:
                targs_aug.append(None)
        return angle, acc_aug, gys_aug, *targs_aug

def interp(ts_n, ts, data):
    return np.column_stack([np.interp(ts_n, ts, data[:, _]) for _ in range(data.shape[1])]).astype("float32")
