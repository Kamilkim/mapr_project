#!/usr/bin/env python
import math

import numpy as np
import rospy
from grid_map_msgs import msg  # import occupancy grid data


def terrain(elev_map):
    global first, data_tmp, noise

    stride0 = elev_map.data[0].layout.dim[0].stride
    stride1 = elev_map.data[0].layout.dim[1].stride
    cols = elev_map.data[0].layout.dim[0].size
    rows = elev_map.data[0].layout.dim[1].size
    offset = elev_map.data[0].layout.data_offset
    map_cpy.data = elev_map.data
    data_tmp = list(map_cpy.data[0].data)

    for i in range(len(data_tmp)):
        data_tmp[i] = np.float32(1)

    data_tmp2 = data_tmp
    data_tmp2 = np.array(data_tmp2)
    data_tmp2 = data_tmp2.reshape(rows, cols)
    data_tmp2 = np.array([[data_tmp2[j][i] for j in range(len(data_tmp2))] for i in range(len(data_tmp2[0]))])
    data_tmp2 = data_tmp2.reshape(1, stride0)
    data_tmp2 = data_tmp2[0]
    data_tmp2.tolist()

    sines_indices = [0, 1, 3, 5, 6, 8, 9, 10]
    linspace_ranges = [2.111, 3.833, 4.73, 30.78, 6.58, 16.119, 8.3, 10.97, 70.12, 20.87, 80.9]
    sinusoids = [np.linspace(0.0, rg, len(data_tmp)) for rg in linspace_ranges]

    for i in range(len(sinusoids)):
        for j in range(len(sinusoids[0])):
            if i in sines_indices:
                sinusoids[i][i] = math.sin(sinusoids[i][i])
            else:
                sinusoids[i][i] = math.cos(sinusoids[i][i])

    if first:
        noise = np.random.normal(0, 2, len(data_tmp))
        data_tmp = np.float32(((data_tmp + noise)/100) + (sinusoids[0] * 2) + (sinusoids[2] * 0.9) -
                              sinusoids[5] + sinusoids[7] - (sinusoid[6] * 1.2) + (sinusoid[8]/10))
        data_tmp2 = np.float32(((data_tmp2 + noise)/100) + (sinusoids[1] * 1.3) + (sinusoids[3]/2) -
                               sinusoids[4] + (sinusoids[7] * 1.4) + (sinusoids[9]/1.2) + (sinusoids[10]/10))

        data_tmp2 = np.array(data_tmp2)
        data_tmp2 = data_tmp2.reshape(rows, cols)
        data_tmp2 = np.array([[data_tmp2[j][i] for j in range(len(data_tmp2))] for i in range(len(data_tmp2[0]))])
        data_tmp2 = data_tmp2.reshape(1, stride0)
        data_tmp2 = data_tmp2[0]
        data_tmp2.tolist()

        data_tmp = (data_tmp * 0.7 + data_tmp2 * 0.9 + ((data_tmp - data_tmp2) * 0.3) + 5.0) * 0.35

        first = False

    return data_tmp


def callback(elev_map):
    global first, data_tmp

    map_cpy.info = elev_map.info
    map_cpy.layers = elev_map.layers
    map_cpy.basic_layers = elev_map.basic_layers
    map_cpy.outer_start_index = elev_map.outer_start_index
    map_cpy.inner_start_index = elev_map.inner_start_index

    if first:
        data_tmp = terrain(elev_map)

    map_cpy.data[0].data = tuple(data_tmp)


def mapListener():
    rospy.init_node('map_listener', anonymous=True)
    rospy.Subscriber("/grid_map_simple_demo/grid_map", msg.GridMap, callback)
    pub = rospy.Publisher('/map_copy', msg.GridMap, queue_size=10)
    rate = rospy.Rate(1)  # 1hz

    while not rospy.is_shutdown():
        pub.publish(map_cpy)
        rate.sleep()


if __name__ == '__main__':
    map_cpy = msg.GridMap()
    data_tmp = []
    noise = []
    sinusoid = []
    first = True

    mapListener()
