# -*- coding: UTF-8 -*-
import logging
from IDataset import IDataset

import os
import os.path as osp
import ipdb as pdb
import numpy as np
np.set_printoptions(precision=4, suppress=True, formatter={'float_kind': '{:f}'.format})
from math import ceil
import pandas as pd
pd.set_option('display.float_format','{:.4f}'.format)

log = logging.getLogger(__name__.split('.')[-1])

import monkey as mk
from tools import RandomHoriRotate, get_info, read_file, list_mask, list_ind, print_cfg_params, save_h5

from scipy import signal

class IGRDataset(IDataset):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.data_dir = cfg.data_dir
        self.data_list = cfg.data_list
        self.segment_size = cfg.segment_size
        self.stride = cfg.stride
        self.IMU_preprocess = cfg.get('IMU_preprocess', None)
        self.transform = cfg.get('transform', False)
        self.data_usage = cfg.get('data_usage', 1.0)
        self.noise_adp = cfg.get('noise_adp', False)
        self.noise_adp_type = cfg.get('noise_adp_type', None)
        self.simulate_noise = cfg.get('simulate_noise', False)
        self.sim_noise_dict = cfg.get('sim_noise_dict', None)
        self.imu_filter = cfg.get("imu_filter", False)
        self.max_err_limit = cfg.get("max_err_limit", None)
        self.max_angle_rotate = cfg.get("max_angle_rotate", 360)
        self.fast_train = cfg.get('fast_train', False)
        self.has_label = True
        self.rtklite_select = cfg.get('rtklite_select', False)
        self.enable_dop_label = cfg.get('enable_dop_label', False)
        self.dop_label_type = cfg.get('dop_label_type', None)
        self.label_type = cfg.get("label_type", "ENU")
        self.devices = cfg.get('devices', ['Mate30_2', 'Oneplus9r'])

        self.freq = cfg.get('freq', 100)
        self.stat_cat = cfg.get('stat_cat', None)# 'trip_id'

        print_cfg_params(self, cfg, log)
        self.load_records()
        # self.save_label_errors()

        if self.transform:
            self.random_hori_rotate = RandomHoriRotate(self.max_angle_rotate)

    def __getitem__(self, index):
        trip_id, start_index = self.all_trip_id_and_start_index[index]
        
        # IMU 数据
        angle = 0
        acc = self.acc_np_list[trip_id][start_index:start_index+self.segment_size]
        gys = self.gys_np_list[trip_id][start_index:start_index+self.segment_size]

        if self.has_label:
            # PhoneLabel
            phone_label_s = self.phone_label_np_list[trip_id][start_index]
            phone_label_e = self.phone_label_np_list[trip_id][start_index+self.segment_size-1]
            phone_label = phone_label_e - phone_label_s

            # GroundTruth
            gt_label_s = self.gt_label_np_list[trip_id][start_index]
            gt_label_e = self.gt_label_np_list[trip_id][start_index+self.segment_size-1]
            gt_label = gt_label_e - gt_label_s


            # 模拟误差
            if self.simulate_noise:
                phone_label = gt_label + self.sim_noise[index]
            
            
            # 模拟误差
            if self.simulate_noise:
                phone_label = gt_label + self.sim_noise[index]
            
            # Doppler
            dop_label = np.zeros((3,))

            if self.transform and (mk.b_get("trainer_mode")=="train" or mk.b_get("trainer_mode")=="valid"):
                self.random_hori_rotate._max_per = mk.b_get('rotate_max_per', 1)
                angle, acc, gys, phone_label, gt_label, dop_label = self.random_hori_rotate(acc, gys, phone_label, gt_label, dop_label)
        else:
            phone_label, gt_label, dop_label = [np.zeros((3,))]*3
        timestamp = self.timestamp_np_list[trip_id][start_index]
        if self.stat_cat == 'trip_id':
            stat_cat = trip_id
        else:
            stat_cat = 0
        return acc, gys, phone_label, gt_label, dop_label, angle, index, trip_id, start_index, timestamp, stat_cat
        # return acc, gys, phone_label, gt_label, phone_label_s-gt_label_s, angle, index, trip_id, start_index, timestamp, stat_cat # for outdoor traj plot

    def __len__(self):
        return len(self.all_trip_id_and_start_index)


    ###############################################################################################################
    def load_records(self):
        paths = read_file(self.data_list)
        paths = list(filter(lambda x: not x.startswith('#'), paths))
        
        trips = []
        for device in self.devices:
            device_paths = os.listdir(osp.join(self.data_dir, device))
            for path in device_paths:
                if path in paths:
                    trips.append(osp.join(device, path))
        
        trips.sort()
        log.info(f'all trips: {trips}')
        self.trips = trips
        trip_id = 0
        for trip in trips:
            record_file = f"{self.data_dir}/{trip}/data.h5"
            if os.path.exists(record_file):                        
                start_index, trip_id_and_start_index, acc_np, gys_np, phone_label_np, gt_label_np, dop_np, loc_ids, loc_weights, gnss_indexs, gnss_noises, timestamp_np, mark_timestamp_np = self.load_record(record_file, trip_id)
                mk.magic_append([trip, trip_id_and_start_index, acc_np, gys_np, phone_label_np, gt_label_np, dop_np, loc_ids, loc_weights, gnss_indexs, gnss_noises, timestamp_np, mark_timestamp_np], "IGRDataset")
                log.info(f"Loaded trip: {trip} segments: {len(start_index)} error: {np.round(100 * np.mean(self.get_trip_phone_label_error(phone_label_np, gt_label_np, start_index)), 1)}")
                if self.fast_train:
                    break
                trip_id +=1
            else:
                log.error(f"{record_file} not exist")
        
        self.trip_list, self.trip_id_and_start_index_list, self.acc_np_list, self.gys_np_list, self.phone_label_np_list, self.gt_label_np_list, self.dop_np_list, self.all_loc_ids_list, self.all_loc_weights_list, self.gnss_indexs_list, self.gnss_noises_list, self.timestamp_np_list, self.mark_timestamp_np_list = mk.magic_get("IGRDataset")
        self.all_trip_id_and_start_index = np.vstack(self.trip_id_and_start_index_list)
        log.info(f"Loaded {trip_id} trips with segments: {len(self.all_trip_id_and_start_index)}")

    def load_record(self, file_path, trip_id):
        store = pd.HDFStore(file_path, mode='r')
        data_source_list = ['AccE', 'AccN', 'AccU', 'GysE', 'GysN', 'GysU']

        acc_df = store.get('acc')
        gys_df = store.get('gys')

        if self.imu_filter:
            # 带通滤波
            fs = 100 # 采样率 (赫兹)
            f1 = 1; f2 = 20 # 通带的两个截止频率 （赫兹）
            b, a = signal.butter(4, [2.0*f1/fs, 2.0*f2/fs], 'bandpass')
            filtered_x = signal.filtfilt(b, a, acc_df[data_source_list[0]].values)
            filtered_y = signal.filtfilt(b, a, acc_df[data_source_list[1]].values)
            filtered_z = signal.filtfilt(b, a, acc_df[data_source_list[2]].values)
            acc_df.loc[:, data_source_list[0]] = filtered_x
            acc_df.loc[:, data_source_list[1]] = filtered_y
            acc_df.loc[:, data_source_list[2]] = filtered_z


            fc = 20 # 截止频率 （赫兹）
            b, a = signal.butter(4, 2.0*fc/fs, 'lowpass')
            filtered_x = signal.filtfilt(b, a, gys_df[data_source_list[3]].values)
            filtered_y = signal.filtfilt(b, a, gys_df[data_source_list[4]].values)
            filtered_z = signal.filtfilt(b, a, gys_df[data_source_list[5]].values)
            gys_df.loc[:, data_source_list[3]] = filtered_x
            gys_df.loc[:, data_source_list[4]] = filtered_y
            gys_df.loc[:, data_source_list[5]] = filtered_z
                    
        fix_df = store.get('fix') if '/fix' in store.keys() else None
        gngga_df = store.get('gngga') if '/gngga' in store.keys() else None
        dop_df = store.get('dop') if self.enable_dop_label and '/dop' in store.keys() else None
        mark_df = store.get('mark') if '/mark' in store.keys() else None
        store.close()

        acc_np = acc_df[['AccE', 'AccN', 'AccU']].values.astype("float32")
        gys_np = gys_df[['GysE', 'GysN', 'GysU']].values.astype("float32")
        timestamp_np = acc_df['timestamp'].values.astype("int")
        if mark_df is not None:
            mark_timestamp_np = mark_df['utcTimeMillis'].values.astype("int")
        else:
            mark_timestamp_np = None

        loc_ids = None
        loc_weights = None
        gnss_noises = None
        gnss_indexs = None
        phone_label_np = None
        gt_label_np = None
        dop_np = None
        self.has_label = fix_df is not None
        
        if fix_df is not None:
            # 转 numpy 加速运算 pandas 太慢了
            src_np = fix_df['Source'].values == 'Sensor'
            
            # gnss_indexs 为所有 直接来自手机API的 GNSS数据标签 的索引查询表 该路线中第 i 个GNSS定位结果在原始数据中 索引为 gnss_indexs[i]
            gnss_indexs = np.where(src_np)[0]

            acc_np = acc_np[:gnss_indexs[-1]+1, :] # (N, 3)
            gys_np = gys_np[:gnss_indexs[-1]+1, :] # (N, 3)
            timestamp_np = timestamp_np[:gnss_indexs[-1]+1] # (N, 1)
            
            phone_label_np = fix_df[['PosE', 'PosN', 'PosU']].values.astype("float32")[:gnss_indexs[-1]+1, :] # (N, 3)
            gt_label_np = gngga_df[['PosE', 'PosN', 'PosU']].values.astype("float32")[:gnss_indexs[-1]+1, :] # (N, 3)
            dop_np = dop_df[['ve', 'vn', 'vu']].values.astype("float32")[:gnss_indexs[-1]+1, :] if self.enable_dop_label else None # (N, 3) 
            
            '''
                loc_ids.shape: (N, 2) 给定当前这次运动的第i时刻, 则该时刻的 绝对位置 是由 
                    gt_label_np[gnss_indexs[loc_ids[i][0]]] 和 gt_label_np[gnss_indexs[loc_ids[i][1]]] 
                    两个 GNSS 定位位置计算得到
                loc_weights.shape: (N, 2)  给定当前这次运动的第i时刻, 则该时刻的 绝对位置 是由 loc_ids[i] 给出的两个位置 按照 loc_weights[i] 给出的两个权重加权得到的
                gnss_noises.shape: (gnss_indexs.shape[0], 2)  表示第 i 个GNSS定位结果自身的误差
            '''
            if self.noise_adp:
                if 'chain' in self.noise_adp_type :
                    s_ids = np.arange(0, len(acc_np)+1)
                    s_ws = np.zeros((len(acc_np))+1)
                    e_ids = np.arange(0, len(acc_np)+1)
                    e_ws = np.zeros((len(acc_np))+1)
                    for _ in range(gnss_indexs.shape[0]-1):
                        i,j = gnss_indexs[_], gnss_indexs[_+1]
                        s_ids[i:j] = _
                        s_ws[i:j] = 1-np.arange(0, j-i)/(j-i)
                        e_ids[i+1:j+1] = _+1
                        e_ws[i+1:j+1] = np.arange(1, j-i+1)/(j-i)
                    loc_ids = np.stack((s_ids.astype("long"), e_ids.astype("long")), axis=-1)[:-1, :]
                    loc_weights = np.stack((s_ws, e_ws), axis=-1)[:-1, :]
                    gnss_noises = phone_label_np[gnss_indexs, :2] - gt_label_np[gnss_indexs, :2]
        
        if self.IMU_preprocess:
            if 'minus98' in self.IMU_preprocess:
                acc_np[:, 2] = acc_np[:, 2]-9.8
            if 'divide5' in self.IMU_preprocess:
                acc_np/=5.0

        if fix_df is not None:
            index_list = np.arange(self.segment_size+self.stride, len(acc_np)-self.segment_size, self.stride) # (≈N//stride,)
        else:
            index_list = np.arange(0, len(acc_np)-self.segment_size, self.stride) # (≈N//stride,)

        selected = None
        #### Phone 标签质量筛选
        if fix_df is not None:
            if self.max_err_limit is not None:
                phone_label_err =  self.get_trip_phone_label_error(phone_label_np, gt_label_np, index_list)
                selected = phone_label_err < self.max_err_limit
                log.info(f"{len(selected)-np.sum(selected)} Segments Deleted Due To PhoneLabel Quality")

        #### RTKLite 标签质量筛选
        if self.rtklite_select:
            _selected = gngga_df.loc[index_list, 'Quality']==4.0
            log.info(f"{len(_selected)-np.sum(_selected)} Segments Deleted Due To RTKLite Quality")
            selected = _selected if selected is None else selected & _selected
        
        if selected is not None:
            index_list = np.array(list_mask(index_list, selected))
            log.info(f"{len(selected)-np.sum(selected)} Segments Deleted")
        
        #### 控制数据使用比例
        if self.data_usage < 1:
            use_num = int(len(index_list)*self.data_usage)
            _p = np.random.permutation(len(index_list))
            index_list = np.sort(np.array(list_ind(index_list, _p[:use_num])))
        
        trip_id_and_start_index = np.column_stack([np.repeat(trip_id, len(index_list)), index_list])
        return index_list, trip_id_and_start_index, acc_np, gys_np, phone_label_np, gt_label_np, dop_np, loc_ids, loc_weights, gnss_indexs, gnss_noises, timestamp_np, mark_timestamp_np
    
    def get_trip_phone_label_error(self, phone_label_np, gt_label_np, index_list):
        if phone_label_np is not None:
            phone_label_s = phone_label_np[index_list]
            phone_label_e = phone_label_np[index_list+self.segment_size-1]
            phone_label = phone_label_e - phone_label_s
            gt_label_s = gt_label_np[index_list]
            gt_label_e = gt_label_np[index_list+self.segment_size-1]
            gt_label = gt_label_e - gt_label_s
            return np.linalg.norm(phone_label[:, :2] - gt_label[:, :2], axis=-1)
        else:
            return 0
    
    def get_mark_timestamp_np(self, trip_id):
        return self.mark_timestamp_np_list[trip_id]

    def set_nearby_indexs(self, error_nearby_len, error_nearby_step):
        data_num = len(self.all_trip_id_and_start_index)
        nears = np.arange(error_nearby_len*2+1, step=error_nearby_step) - error_nearby_len
        indexs = np.arange(data_num)
        self.nearby_indexs = indexs[None, :] + nears[:, None]
        self.nearby_mask = np.zeros_like(self.nearby_indexs, dtype=bool)
        self.nearby_indexs[self.nearby_indexs<0] = - self.nearby_indexs[self.nearby_indexs<0]
        self.nearby_indexs[self.nearby_indexs>=data_num] = self.nearby_indexs[self.nearby_indexs>=data_num] - (self.nearby_indexs[self.nearby_indexs>=data_num] - data_num + 1)*2
        trips = self.all_trip_id_and_start_index[:, 0]
        nearby_trips = trips[self.nearby_indexs]
        self.same_trip_mask = (nearby_trips - trips) == 0

    def save_label_errors(self):
        phone_label = np.stack([self[i][2] for i in range(len(self))])
        gt_label = np.stack([self[i][3] for i in range(len(self))])
        label_errors = np.linalg.norm(phone_label[:, :2] - gt_label[:, :2], axis=-1)

        save_h5("./dataset_label_errors.h5", {
                    'all_trip_id_and_start_index': self.all_trip_id_and_start_index,
                    'phone_label': phone_label,
                    'gt_label': gt_label,
                    'label_errors': label_errors,
                         })
        # pdb.set_trace()
