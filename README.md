# TJU_IMU_DS

This is a smartphone IMU dataset collected by the Advanced Network Laboratory of Tianjin University. 

## Introduction
It contains IMU data collected by multiple smartphones in the outdoor environment of Tianjin University, including accelerometer, gyroscope and magnetometer data. 
In addition, the dataset also includes the location information collected synchronously by the satellite positioning chip of the mobile phone and the professional satellite positioning terminal device RTKLite.
Among them, the positioning accuracy of the mobile phone satellite positioning chip is 10 meters, and the accuracy of RTKLite is centimeter level.
Therefore, the location information of the mobile phone satellite positioning chip is used as a noisy marker for IMU inertial tracking, and RTKLite provides a true value marker.

## Hardware

- Smartphones: 
- [RTKLite](https://www.qxwz.com/products/litertk2)

## Software

- [AndroidGnssLogger](https://play.google.com/store/apps/details?id=com.google.android.apps.location.gps.gnsslogger): Collect IMU and location data.

## Data Collection
During the experiment, users walked freely in the outdoor environment of the campus to simulate daily walking behavior. Each user held a smartphone and a professional GNSS receiver LiteRTK to synchronously collect IMU data and high-precision position information. This synchronous collection method provides accurate ground truth for evaluating pedestrian trajectory tracking algorithms. The time length of each IMU segment is 1 second and the sampling frequency is 100Hz, so each data segment (sample) contains 100 IMU readings. The GNSS position sequence is recorded at a sampling frequency of 1Hz through Android's location service API.

## Data Format

- IMU data: H5 file, including accelerometer, gyroscope and magnetometer data.
- Info data: yaml file, including extra information.

## Data Description
File Structure:

```
├── $PhoneName$
│   ├── $trace_collect_date$
│       ├── data.h5
│       └── info.yaml
│   └── ...
├── train.txt
└── test.txt

h5 file structure:
├── acc: accelerometer data
│   ├── AccE: accelerometer data in the east direction
│   ├── AccN: accelerometer data in the north direction
│   ├── AccU: accelerometer data in the vertical direction
│   ├── AccX: accelerometer data in the X (pitch) direction
│   ├── AccY: accelerometer data in the Y (roll) direction
│   ├── AccZ: accelerometer data in the Z (yaw) direction
│   └── Source: source of position data, 'Sensor' means the senor data is collected by the mobile phone sensor.
├── gys: gyroscope data
│   ├── GysE: gyroscope data in the east direction
│   ├── GysN: gyroscope data in the north direction
│   ├── GysU: gyroscope data in the vertical direction
│   ├── GysX: gyroscope data in the X (pitch) direction
│   ├── GysY: gyroscope data in the Y (roll) direction
│   ├── GysZ: gyroscope data in the Z (yaw) direction
│   └── Source: source of position data, 'Sensor' means the senor data is collected by the mobile phone sensor.
├── mag: magnetometer data
│   └── ...
├── ori: orientation data
│   └── ...
├── fix: gps data from mobile phone
│   ├── posE: relative ENU position data in the east direction
│   ├── posN: relative ENU position data in the north direction
│   ├── posU: relative ENU position data in the vertical direction
│   ├── LatitudeDegrees: latitude in degrees
│   ├── LongitudeDegrees: longitude in degrees
│   ├── AltitudeMeters: altitude in meters
│   └── Source: source of position data, 'Sensor' means the position data is collected by the mobile phone's satellite positioning chip.
├── gngga: gps data from RTKLite
│   ├── posE: relative ENU position data in the east direction
│   ├── posN: relative ENU position data in the north direction
│   ├── posU: relative ENU position data in the vertical direction
│   ├── LatitudeDegrees: latitude in degrees
│   ├── LongitudeDegrees: longitude in degrees
│   ├── AltitudeMeters: altitude in meters
│   └── Quuality: quality of position data, 4 and 5 means good quality.
├── dop: calculated doppler speed data
    └── ...

```
![Device Sensor axis](figures/axis_device.png)

## Download

You can download the data from the following link: 
- [Google Drive](https://drive.google.com/file/d/1sFQ2tn3P3tF2SfuA1Vkcy_ofJf8QZw3c/view?usp=sharing)
- [Quark 夸克网盘](https://pan.quark.cn/s/4fc962a91c84)


If this link is not available, please contact the author(jiankunwang@tju.edu.cn) for further assistance.

## Usage
TODO

## Citation
Yuefan Tong, Jiankun Wang, Zenghua Zhao, Jiayang Cui, Bin Wu, Noisy Labels Make Sense: Data-Driven Smartphone Inertial Tracking without Tedious Annotations, the 25th IEEE International Symposium on a World of Wireless, Mobile and Multimedia Networks (WoWMoM’2024), Perth, Western Australia, Jun. 04-07 2024.