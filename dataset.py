import cv2
import math
import json
import torch
import rtree
import scipy
import pickle
import graph_utils
import numpy as np
import os.path as osp
import time

from torch.utils.data import Dataset

# import os
# import addict

import sys
import ctypes

if sys.platform == 'win32':
    import ctypes

    # The key action is to set the C runtime handle max
    try:
        # Access the C runtime library
        msvcrt = ctypes.windll.msvcrt

        current_limit = msvcrt._getmaxstdio()
        #print(f"file handle limit: {current_limit}")

        # Increase the limit (maximum allowed is usually 2048)
        new_limit = 2048

        if current_limit < new_limit:
            msvcrt._setmaxstdio(new_limit)

            # Verify the new limit
            new_limit = msvcrt._getmaxstdio()
            #print(f"New file handle limit: {new_limit}")
    except Exception as e:
        print(f"Could not set max stdio: {e}")

def read_rgb_img(path):
    """
    读取 RGB 图像的函数

    Args:
        path (str): 图像文件路径

    Returns:
        np.ndarray: RGB 图像数组
    """
    bgr = cv2.imread(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb


def cityscale_data_partition():
    """
    将 Cityscale 数据集索引划分为 train、validation、test 的函数。

    总共 180 个索引按如下方式划分：
      - train: 每 10 个一组中的前 8 个 (x % 10 < 8)
      - validation: 每 20 个一组（0 ~ 19、20 ~ 39...）中的第 18 个索引 (x % 20 == 18)
      - test: 每 10 个一组中的第 9 个 (x % 10 == 9) 以及每 20 个一组中的第 8 个 (x % 20 == 8)

    This function splits the Cityscale dataset into train, validation, and test indices.

    The 180 indices are split as follows:
    - train: The first 8 of each 10-group (x % 10 < 8)
    - validation: The 18th index of each 20-group (0 to 19, 20 to 39, etc.) (x % 20 == 18)
    - test: The 9th index of each 10-group (x % 10 == 9) and the 8th index of each 20-group (x % 20 == 8)

    Returns:
        tuple: (train 索引列表, validation 索引列表, test 索引列表)

    Returns:
    tuple: (train index list, validation index list, test index list)

    """
    indrange_train = []
    indrange_test = []
    indrange_validation = []

    for x in range(180):
        # train: 每 10 个中的 0~7 号索引
        if x % 10 < 8:
            indrange_train.append(x)

        # test: 每 10 个中的 9 号 + 每 20 个中的 8 号索引
        if x % 10 == 9:
            indrange_test.append(x)
        if x % 20 == 8:
            indrange_test.append(x)

        # validation: 每 20 个中的 18 号索引
        if x % 20 == 18:
            indrange_validation.append(x)



    return indrange_train, indrange_validation, indrange_test


def globalscale_data_partition():
    """
    将全球尺度数据集索引划分为 train、validation、test、out-domain test 的函数。

    数据集索引分配：
      - train: 0 ~ 2374 (共 2375 个)
      - validation: 2375 ~ 2713 (共 339 个)
      - test (in-domain): 2714 ~ 3337 (共 624 个)
      - test (out-domain): 0 ~ 129 (共 130 个，单独指定)

    Returns:
        tuple: (train 索引列表, validation 索引列表, test 索引列表, out-domain test 索引列表)
    """
    indrange_train = []  # 训练用索引列表
    indrange_test = []  # 测试(in-domain)索引列表
    indrange_test_out_domain = []  # 测试(out-domain)索引列表
    indrange_validation = []  # 验证索引列表

    # 0 ~ 2374: train set
    for x in range(2375):
        indrange_train.append(x)

    # 2375 ~ 2713: validation set
    for x in range(2375, 2714):
        indrange_validation.append(x)

    # 2714 ~ 3337: test set (in-domain)
    for x in range(2714, 3338):
        indrange_test.append(x)

    # 0 ~ 129: test set (out-domain, 单独收集的索引)
    for x in range(130):
        indrange_test_out_domain.append(x)

    return indrange_train, indrange_validation, indrange_test, indrange_test_out_domain


def spacenet_data_partition():
    """
    将 SpaceNet 数据集索引划分为 train、validation、test 的函数。

    Returns:
        tuple: (train 索引列表, validation 索引列表, test 索引列表)
    """

    with open("spacenet/data_split.json", "r") as jf:
        data_list = json.load(jf)

    # 提取训练、验证、测试索引列表
    train_list = data_list["train"]
    val_list = data_list["validation"]
    test_list = data_list["test"]

    # 返回结果
    return train_list, val_list, test_list


def get_patch_info_one_img(
    image_index, image_size, sample_margin, patch_size, patches_per_edge
):
    """
    计算单张图像中各 patch 区域信息的函数。

    Args:
        image_index (int): 图像索引 (表示在批次内或全体图像中的第几张图像).
        image_size (int): 图像单边的像素大小 (假设为正方形图像).
        sample_margin (int): 从图像边缘提取 patch 时保留的边距(margin，像素单位).
        patch_size (int): 要提取的 patch 单边像素大小.
        patches_per_edge (int): 沿单边提取多少个 patch.

    Returns:
        list: (image_index, (左上角(x, y)), (右下角(x, y))) 形式的元组列表.
    """

    patch_info = []

    # 设置 patch 左上角坐标的最小、最大范围
    sample_min = sample_margin
    sample_max = image_size - (patch_size + sample_margin)

    # 按等间隔采样 patch 左上角坐标
    eval_samples = np.linspace(start=sample_min, stop=sample_max, num=patches_per_edge)
    eval_samples = [round(x) for x in eval_samples]

    # 为所有 x、y 组合生成 patch 坐标信息
    for x in eval_samples:
        for y in eval_samples:
            # 以 (图像索引, (左上角坐标), (右下角坐标)) 形式保存
            patch_info.append((image_index, (x, y), (x + patch_size, y + patch_size)))

    return patch_info

# from MaGRoad:
# NumPy-based spatial index (faster than rtree with better multi-threading)
class NumpySortedBoxIndex:
    """Axis-aligned bounding-box index using NumPy searchsorted over x.

    - Build: O(N log N). Stores stable sort order by x and the corresponding sorted x values.
    - Query: O(log N + k). Binary-search on x range, then filter y in bbox.

    This class provides an `intersection((xmin, ymin, xmax, ymax)) -> List[int]` API
    compatible with the subset we used from rtree.
    """

    def __init__(self, points: np.ndarray, order: np.ndarray = None, sorted_x: np.ndarray = None):
        points = np.asarray(points)
        assert points.ndim == 2 and points.shape[1] == 2, "points must be [N,2]"
        self.points = points.astype(np.float32, copy=False)
        if order is None:
            order = np.argsort(self.points[:, 0], kind='mergesort')
            sorted_x = self.points[order, 0]
        # Keep compact dtypes
        self.order = np.asarray(order, dtype=np.int32, order='C')
        self.sorted_x = np.asarray(sorted_x, dtype=np.float32, order='C')

    def intersection(self, bbox):
        xmin, ymin, xmax, ymax = bbox
        # Binary search on x
        left = np.searchsorted(self.sorted_x, xmin, side='left')
        right = np.searchsorted(self.sorted_x, xmax, side='right')
        if right <= left:
            return []
        candidate_idx = self.order[left:right]
        pts = self.points[candidate_idx]
        # Filter on y (and recheck x to be extra safe for float boundaries)
        mask = (
            (pts[:, 0] >= xmin) & (pts[:, 0] <= xmax) &
            (pts[:, 1] >= ymin) & (pts[:, 1] <= ymax)
        )
        return candidate_idx[mask].tolist()

class GraphLabelGenerator:
    def __init__(self, config, full_graph, coord_transform, index_id=None):
        self.config = config
        self.full_graph_origin = graph_utils.igraph_from_adj_dict(
            full_graph, coord_transform
        )

        # 查找 crossover point
        self.crossover_points = graph_utils.find_crossover_points(
            self.full_graph_origin
        )

        # subdivide version
        # TODO: check proper resolution
        # 图细分
        self.subdivide_resolution = 4
        self.full_graph_subdivide = graph_utils.subdivide_graph(
            self.full_graph_origin, self.subdivide_resolution
        )
        # np array, maybe faster
        self.subdivide_points = np.array(self.full_graph_subdivide.vs["point"])
        self.graph_rtee = NumpySortedBoxIndex(self.subdivide_points)

        # self.rtree_index_id = index_id
        # if index_id:
        #     self.index_path = os.path.join("rtree", self.rtree_index_id)
        # self._graph_rtee = None
        # self.graph_rtee = rtree.index.Index()
        # for i, v in enumerate(self.subdivide_points):
        #     x, y = v
        #     self.graph_rtee.insert(i, (x, y, x, y))  # 插入 point

        # --- Pre-populate the index on disk in the main process ---
        # This will create self.index_path.dat and self.index_path.idx files
        #self._setup_spatial_indices()
        # The index is now ready on disk for workers to access

        self.graph_kdtree = scipy.spatial.KDTree(self.subdivide_points)

        # 将 crossover 点排除在训练之外
        crossover_exclude_radius = 4
        exclude_indices = set()
        for p in self.crossover_points:
            nearby_indices = self.graph_kdtree.query_ball_point(
                p, crossover_exclude_radius
            )
            exclude_indices.update(nearby_indices)
        self.exclude_indices = exclude_indices

        # 交叉路口对训练始终重要，因此赋予权重
        itsc_indices = set()
        point_num = len(self.full_graph_subdivide.vs)
        for i in range(point_num):
            if self.full_graph_subdivide.degree(i) != 2:
                itsc_indices.add(i)
        self.nms_score_override = np.zeros((point_num,), dtype=np.float32)
        self.nms_score_override[np.array(list(itsc_indices))] = 2.0

        interesting_indices = set()
        interesting_radius = 32
        # near itsc
        for i in itsc_indices:
            p = self.subdivide_points[i]
            nearby_indices = self.graph_kdtree.query_ball_point(p, interesting_radius)
            interesting_indices.update(nearby_indices)
        for p in self.crossover_points:
            nearby_indices = self.graph_kdtree.query_ball_point(
                np.array(p), interesting_radius
            )
            interesting_indices.update(nearby_indices)
        self.sample_weights = np.full((point_num,), 0.1, dtype=np.float32)
        self.sample_weights[list(interesting_indices)] = 0.9

    # Use a property to ensure the setup runs inside the worker process when needed
    @property
    def graph_rtee_old(self):
        if self._graph_rtee is None or len(self._graph_rtee) == 0:
            self._setup_spatial_indices()
            # print(f"DEBUG: Opening file-based R-tree in Process ID: {os.getpid()}", self.rtree_index_id, self.index_path)
            # try:
            #     self._graph_rtee = rtree.index.Index(self.index_path)
            # except Exception as e:
            #     print(f"DEBUG: failure to open file-based R-tree in Process ID: {os.getpid()}", self.rtree_index_id, self.index_path)
            #     print(e)
        return self._graph_rtee

    def _setup_spatial_indices(self):
        """
        Builds R-tree on demand, repopulate again if index is empty
        """
        # print(f"DEBUG: Building spatial indices at {self.index_path} in Process ID: {os.getpid()}")

        # Pass the base path to the Index constructor.
        # rtree automatically creates the required .dat and .idx files.
        # Ensure that any previous index files at this location are cleaned up first if necessary

        # if os.path.exists(f"{self.index_path}.idx"):
        #      os.remove(f"{self.index_path}.idx")
        # if os.path.exists(f"{self.index_path}.dat"):
        #      os.remove(f"{self.index_path}.dat")

        # time.sleep(0.1)

        # self._graph_rtee = rtree.index.Index(self.index_path)
        if self._graph_rtee is None:
            self._graph_rtee = rtree.index.Index()
        if len(self._graph_rtee) == 0:
            for i, v in enumerate(self.subdivide_points):
                #print("adding point:", v)
                x, y = v
                self._graph_rtee.insert(i, (x, y, x, y))  # 插入 point

            # print("DEBUG added entries:", len(self._graph_rtee))

        # Close the index handle after initial population to ensure data is flushed to disk
        # self._graph_rtee.close()
        # self._graph_rtee = None # Reset the handle so the property re-opens it correctly

    def sample_patch(self, patch, rot_index=0):
        (x0, y0), (x1, y1) = patch
        query_box = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

        # idx = self.graph_rtee
        # if len(idx) == 0:
        #     print("Warning: R-tree index is empty, populating..")
        #     self._setup_spatial_indices()
        #     print("checking rtree length:", len(self.graph_rtee))
        # else:
        #     pass
            # minx, miny, maxx, maxy = idx.bounds
            # full_bounds_query = (minx, miny, maxx, maxy)

            # # Query the entire space with objects=True
            # all_entries = list(idx.intersection(full_bounds_query, objects=True))

            # print(f"Total entries in the index: {len(all_entries)}\n")

            # # Iterate and print the details of each entry
            # print("Entries in index:")
            # for item in all_entries[:10]:
            #     print(f"  * ID: {item.id}, Bounds: {item.bbox}")

        # 全局 index 中位于 patch 内的 index
        patch_indices_all = set(self.graph_rtee.intersection(query_box))
        patch_indices = patch_indices_all - self.exclude_indices

        # Use NMS to downsample, params shall resemble inference time
        patch_indices = np.array(list(patch_indices))
        if len(patch_indices) == 0:
            #print("==== Patch is empty ====", patch)
            # this shall be rare, but if no points in side the patch, return null stuff
            sample_num = self.config.TOPO_SAMPLE_NUM
            max_nbr_queries = self.config.MAX_NEIGHBOR_QUERIES
            fake_points = np.array([[0.0, 0.0]], dtype=np.float32)
            fake_sample = (
                [[0, 0]] * max_nbr_queries,
                [False] * max_nbr_queries,
                [False] * max_nbr_queries,
            )
            return fake_points, [fake_sample] * sample_num

        patch_points = self.subdivide_points[patch_indices, :]

        # 随机设置从 GT 获得的 vertex 分数 (Randomly set the score of the vertex obtained from GT)
        # random scores to emulate different random configurations that all share a
        # similar spacing between sampled points
        # raise scores for intersction points so they are always kept
        nms_scores = np.random.uniform(low=0.9, high=1.0, size=patch_indices.shape[0])

        # 交叉点分数在初始化 graphlabelgenerator 时已分配为 2.0
        # (The score for intersections is already set to 2.0 when initializing the graphlabelgenerator.)
        # 始终保留交叉点 (Intersections are always maintained.)
        nms_score_override = self.nms_score_override[patch_indices]
        nms_scores = np.maximum(nms_scores, nms_score_override)
        nms_radius = self.config.ROAD_NMS_RADIUS  # 16

        # 基于随机分数的 nms (random score based nms)
        # kept_indces are into the patch_points array
        nmsed_points, kept_indices = graph_utils.nms_points(
            patch_points, nms_scores, radius=nms_radius, return_indices=True
        )

        # now this is into the subdivide graph
        nmsed_indices = patch_indices[kept_indices]
        nmsed_point_num = nmsed_points.shape[0]

        sample_num = self.config.TOPO_SAMPLE_NUM  # 128 or 512
        sample_weights = self.sample_weights[nmsed_indices]  # 交叉点为 0.9，其余为 0.1 (The intersection is 0.9 and the remainder is 0.1)

        # indices into the nmsed points in the patch
        sample_indices_in_nmsed = np.random.choice(
            # nms 后保留的 vertex index 列表
            np.arange(start=0, stop=nmsed_points.shape[0], dtype=np.int32),
            size=sample_num,  # 每个 patch 抽取的 vertex 数量, 128 or 512 (Number of vertices to draw for each patch, 128 or 512)
            replace=True,  # 是否有放回抽取，True 表示允许重复 (Whether to extract restore, if True, duplicates are allowed)
            p=sample_weights / np.sum(sample_weights),  # 每个点被抽中的权重 (Weight of each point to be selected)
        )
        # indices into the subdivided graph
        sample_indices = nmsed_indices[sample_indices_in_nmsed]

        # 查找每个点的邻近 node (Finding neighboring nodes of each point)
        radius = self.config.NEIGHBOR_RADIUS  # 64
        max_nbr_queries = self.config.MAX_NEIGHBOR_QUERIES # has to be greater than 1 # 16
        nmsed_kdtree = scipy.spatial.KDTree(nmsed_points)
        sampled_points = self.subdivide_points[sample_indices, :]

        # [n_sample, n_nbr]
        # k+1 because the nearest one is always self
        knn_d, knn_idx = nmsed_kdtree.query(
            sampled_points, k=max_nbr_queries + 1, distance_upper_bound=radius
        )  # 虽位于 k 内，但若超过设定距离则为 inf (If it is within k but is further than the set distance, it is inf)

        samples = []
        for i in range(sample_num):
            source_node = sample_indices[i]

            # 用于处理 inf knn_idx[i, :] < nmsed_point_num (For inf processing, knn_idx[i, :] < nmsed_point_num)
            valid_nbr_indices = knn_idx[i, knn_idx[i, :] < nmsed_point_num]

            # 排除自身 (excluding yourself)
            valid_nbr_indices = valid_nbr_indices[1:] # the nearest one is self so remove

            # 由于索引基于 nmsed_kdtree，因此使用 nmsed_indices (Since the index is based on nmsed_kdtree, nmsed_indices)
            target_nodes = [nmsed_indices[ni] for ni in valid_nbr_indices]

            ### BFS to find immediate neighbors on graph
            reached_nodes = graph_utils.bfs_with_conditions(
                self.full_graph_subdivide,
                source_node,
                set(target_nodes),
                radius // self.subdivide_resolution,  # NOTE 64 // 4 == 16，为什么？  (64 // 4 == 16... why?)
            )
            shall_connect = [t in reached_nodes for t in target_nodes]
            ###
            pairs = []
            valid = []
            source_nmsed_idx = sample_indices_in_nmsed[i]
            for target_nmsed_idx in valid_nbr_indices:
                pairs.append((source_nmsed_idx, target_nmsed_idx))
                valid.append(True)
            # zero-pad
            for i in range(len(pairs), max_nbr_queries):
                pairs.append((source_nmsed_idx, source_nmsed_idx))
                shall_connect.append(False)
                valid.append(False)
            samples.append((pairs, shall_connect, valid))
        # Transform points
        # [N, 2]
        nmsed_points -= np.array([x0, y0])[np.newaxis, :]
        # homo for rot
        # [N, 3]
        nmsed_points = np.concatenate(
            [nmsed_points, np.ones((nmsed_point_num, 1), dtype=nmsed_points.dtype)],
            axis=1,
        )
        trans = np.array(
            [
                [1, 0, -0.5 * self.config.PATCH_SIZE],
                [0, 1, -0.5 * self.config.PATCH_SIZE],
                [0, 0, 1],
            ],
            dtype=np.float32,
        )
        # ccw 90 deg in img (x, y)
        rot = np.array(
            [
                [0, 1, 0],
                [-1, 0, 0],
                [0, 0, 1],
            ],
            dtype=np.float32,
        )
        nmsed_points = (
            nmsed_points
            @ trans.T
            @ np.linalg.matrix_power(rot.T, rot_index)
            @ np.linalg.inv(trans.T)
        )
        nmsed_points = nmsed_points[:, :2]
        # print("sample patch:", patch, "len:", len(samples))
        #print(samples[0])
        return nmsed_points, samples


def graph_collate_fn(batch):
    """
    将批次内图数据正确 padding 并 stack 为批张量的 collate 函数
    由于每个样本中的图点数不同，对 "graph_points" 项进行 padding 后组成批次。
    其余项按常规方式 stack。

    The collate function converts graph data within a batch into a batch tensor by properly padding and stacking it.
    Since the number of points in the graph varies across samples, the "graph_points" entry is padded to create a batch.
    The remaining entries are processed as a normal stack.
    """
    keys = batch[0].keys()
    collated = {}
    for key in keys:
        if key == "graph_points":
            # 从每个批次元素中收集 "graph_points" 张量 (Collect a "graph_points" tensor from each batch element)
            tensors = [item[key] for item in batch]
            # 计算最大点数 (用于 padding 到相同大小)
            # (Calculate the maximum number of points (for padding to the same size))
            max_point_num = max([x.shape[0] for x in tensors])
            padded = []
            for x in tensors:
                pad_num = max_point_num - x.shape[0]
                # 按缺少的数量 (0, 0)进行 padding (Padding to (0, 0) for the missing number)
                padded_x = torch.concat([x, torch.zeros(pad_num, 2)], dim=0)
                padded.append(padded_x)
            # 将 padding 后的张量沿批次维度 stack (Stack padded tensors into batch dimensions)
            collated[key] = torch.stack(padded, dim=0)
        else:
            # "graph_points" 以外的项直接 stack (Anything other than "graph_points" is simply a stack)
            collated[key] = torch.stack([item[key] for item in batch], dim=0)
    return collated

def graph_collate_fn_debug(batch):
    # Check total valid samples in this specific batch
    total_valid_in_batch = sum(item.get("num_valid_topo", 0).item() for item in batch)

    # This print statement will confirm if your batches are all coming in with zero valid samples
    #print(f"[COLLATE FN] Processing batch with {total_valid_in_batch} valid topo entries.")

    keys = batch[0].keys()
    collated = {}
    for key in keys:
        if key == 'graph_points':
            tensors = [item[key] for item in batch]
            max_point_num = max([x.shape[0] for x in tensors])
            padded = []
            for x in tensors:
                pad_num = max_point_num - x.shape[0]
                padded_x = torch.concat([x, torch.zeros(pad_num, 2)], dim=0)
                padded.append(padded_x)
            collated[key] = torch.stack(padded, dim=0)
        else:
            collated[key] = torch.stack([item[key] for item in batch], dim=0)
    return collated

class SatMapDataset(Dataset):
    def __init__(
        self,
        config,
        is_train,
        #data_root="/data2/Aerial/RoadGraph",
        data_root=".",
        dev_run=False,
    ):
        self.config = config
        assert self.config.DATASET in {"cityscale", "globalscale", "spacenet"}
        if self.config.DATASET == "cityscale":
            self.IMAGE_SIZE = 2048
            # TODO: SAMPLE_MARGIN here is for training, the one in config is for inference
            self.SAMPLE_MARGIN = 64
            rgb_pattern = osp.join(data_root, "cityscale/20cities/region_{}_sat.png")
            keypoint_mask_pattern = osp.join(
                data_root, "cityscale/processed/keypoint_mask_{}.png"
            )
            road_mask_pattern = osp.join(
                data_root, "cityscale/processed/road_mask_{}.png"
            )
            gt_graph_pattern = osp.join(
                data_root, "cityscale/20cities/region_{}_refine_gt_graph.p"
            )

            train, val, test = cityscale_data_partition()

            # coord-transform = (r, c) -> (x, y)
            # takes [N, 2] points
            coord_transform = lambda v: v[:, ::-1]

        # 需要修改路径
        elif self.config.DATASET == "globalscale":
            self.IMAGE_SIZE = 2048
            # TODO: SAMPLE_MARGIN here is for training, the one in config is for inference
            self.SAMPLE_MARGIN = 64
            rgb_pattern = osp.join(data_root, "globalscale/data/region_{}_sat.png")
            keypoint_mask_pattern = osp.join(
                data_root, "globalscale/processed/keypoint_mask_{}.png"
            )
            road_mask_pattern = osp.join(
                data_root, "globalscale/processed/road_mask_{}.png"
            )
            gt_graph_pattern = osp.join(
                data_root, "globalscale/data/region_{}_refine_gt_graph.p"
            )

            train, val, test, test_out = globalscale_data_partition()

            # coord-transform = (r, c) -> (x, y)
            # takes [N, 2] points
            coord_transform = lambda v: v[:, ::-1]

        elif self.config.DATASET == "spacenet":
            self.IMAGE_SIZE = 400
            self.SAMPLE_MARGIN = 0
            rgb_pattern = osp.join(data_root, "spacenet/RGB_1.0_meter/{}__rgb.png")
            keypoint_mask_pattern = osp.join(
                data_root, "spacenet/processed/keypoint_mask_{}.png"
            )
            road_mask_pattern = osp.join(
                data_root, "spacenet/processed/road_mask_{}.png"
            )
            gt_graph_pattern = osp.join(
                data_root, "spacenet/RGB_1.0_meter/{}__gt_graph.p"
            )

            train, val, test = spacenet_data_partition()

            # coord-transform, (r, c) -> (x, y) 并反转 y 轴
            # takes [N, 2] points
            coord_transform = lambda v: np.stack([v[:, 1], 400 - v[:, 0]], axis=1)

        self.is_train = is_train

        train_split = train + val
        test_split = test
        tile_indices = train_split if self.is_train else test_split

        self.tile_indices = tile_indices

        self.trainnum = train

        # rgb 图像列表、关键点 mask 列表、道路 mask 列表
        self.rgbs, self.keypoint_masks, self.road_masks = [], [], []
        # For graph label generation.
        self.graph_label_generators = []

        ##### FAST DEBUG
        if dev_run:
            tile_indices = tile_indices[:4]

        for tile_idx in tile_indices:
            print(f"loading tile {tile_idx}")
            rgb_path = rgb_pattern.format(tile_idx)
            road_mask_path = road_mask_pattern.format(tile_idx)
            keypoint_mask_path = keypoint_mask_pattern.format(tile_idx)

            # graph label gen
            # gt graph: dict for adj list, for cityscale set keys are (r, c) nodes, values are list of (r, c) nodes
            # I don't know what coord system spacenet uses but we convert them all to (x, y)
            gt_graph_adj = pickle.load(open(gt_graph_pattern.format(tile_idx), "rb"))
            if len(gt_graph_adj) == 0:
                print(f"===== skipped empty tile {tile_idx} =====")
                continue
            self.rgbs.append(read_rgb_img(rgb_path))
            self.road_masks.append(cv2.imread(road_mask_path, cv2.IMREAD_GRAYSCALE))
            self.keypoint_masks.append(
                cv2.imread(keypoint_mask_path, cv2.IMREAD_GRAYSCALE)
            )
            graph_label_generator = GraphLabelGenerator(
                config, gt_graph_adj, coord_transform, f"{self.config.DATASET}_{tile_idx}"
            )
            #print(tile_idx, "rtree entries:",len(graph_label_generator.graph_rtee))
            self.graph_label_generators.append(graph_label_generator)

        self.sample_min = self.SAMPLE_MARGIN
        self.sample_max = self.IMAGE_SIZE - (
            self.config.PATCH_SIZE + self.SAMPLE_MARGIN
        )  # 仅采样到距离图像边界 margin 的位置 (Sampling only up to the margin away from the image border)

        if not self.is_train:  # 评估时不随机采样，而是按顺序执行 (Evaluation is performed sequentially, not randomly.)
            eval_patches_per_edge = math.ceil(
                (self.IMAGE_SIZE - 2 * self.SAMPLE_MARGIN) / self.config.PATCH_SIZE
            )
            self.eval_patches = []
            for i in range(len(tile_indices)):
                self.eval_patches += get_patch_info_one_img(
                    i,
                    self.IMAGE_SIZE,
                    self.SAMPLE_MARGIN,
                    self.config.PATCH_SIZE,
                    eval_patches_per_edge,
                )

            # Use a temporary list to hold all potential patches first
            # all_potential_patches = []
            # for i in range(len(tile_indices)):
            #     all_potential_patches += get_patch_info_one_img(
            #         i,
            #         self.IMAGE_SIZE,
            #         self.SAMPLE_MARGIN,
            #         self.config.PATCH_SIZE,
            #         eval_patches_per_edge,
            #     )

            # valid_patch_count = 0
            # # Iterate over potential patches to filter for validity
            # for patch_info in all_potential_patches:
            #     img_idx, (begin_x, begin_y), (end_x, end_y) = patch_info
            #     patch_coords = ((begin_x, begin_y), (end_x, end_y))

            #     # Check validity using the data generator (assuming rot_index=0 for eval)
            #     _, topo_samples = self.graph_label_generators[img_idx].sample_patch(
            #         patch_coords, rot_index=0
            #     )

            #     # If this patch actually contains data, add it to the final list
            #     if len(topo_samples) > 0:
            #         #print("sample:", len(topo_samples))
            #         self.eval_patches.append(patch_info)
            #         valid_patch_count += 1

            # # Confirmation print statement
            # print(f"Evaluation patch filtering complete.")
            # print(f"Total potential patches: {len(all_potential_patches)}")
            # print(f"Total valid patches with topo data: {valid_patch_count}")

            # if valid_patch_count == 0:
            #     print("CRITICAL WARNING: No valid topo patches found in the entire test set!")

    def __len__(self):
        if self.is_train:
            if self.config.DATASET == "cityscale":
                num_patches_per_image = (
                    max(1, int(self.IMAGE_SIZE / self.config.PATCH_SIZE)) ** 2
                )
                return len(self.trainnum) * num_patches_per_image
            elif self.config.DATASET == "spacenet":
                num_patches_per_image = (
                    max(1, int(self.IMAGE_SIZE / self.config.PATCH_SIZE)) ** 2
                )
                return len(self.trainnum) * num_patches_per_image
                # return 84667

            # from MaGRoad
            # if self.config.DATASET == 'cityscale':
            #     return max(1, int(self.IMAGE_SIZE / self.config.PATCH_SIZE)) ** 2 * 2500
            # elif self.config.DATASET == 'spacenet':
            #     return 84667
        else:
            return len(self.eval_patches)

    def __getitem__(self, idx):
        if self.is_train:
            img_idx = np.random.randint(low=0, high=len(self.rgbs))
            begin_x = np.random.randint(low=self.sample_min, high=self.sample_max + 1)
            begin_y = np.random.randint(low=self.sample_min, high=self.sample_max + 1)
            end_x, end_y = (
                begin_x + self.config.PATCH_SIZE,
                begin_y + self.config.PATCH_SIZE,
            )
        else:
            # Returns eval patch
            img_idx, (begin_x, begin_y), (end_x, end_y) = self.eval_patches[idx]

        # Crop patch imgs and masks
        rgb_patch = self.rgbs[img_idx][begin_y:end_y, begin_x:end_x, :]
        keypoint_mask_patch = self.keypoint_masks[img_idx][begin_y:end_y, begin_x:end_x]
        road_mask_patch = self.road_masks[img_idx][begin_y:end_y, begin_x:end_x]

        # Augmentation
        rot_index = 0
        if self.is_train:
            rot_index = np.random.randint(0, 4)
            # CCW
            rgb_patch = np.rot90(rgb_patch, rot_index, [0, 1]).copy()
            keypoint_mask_patch = np.rot90(
                keypoint_mask_patch, rot_index, [0, 1]
            ).copy()
            road_mask_patch = np.rot90(road_mask_patch, rot_index, [0, 1]).copy()
        # Sample graph labels from patch
        patch = ((begin_x, begin_y), (end_x, end_y))
        # points are img (x, y) inside the patch.
        # print("getting sample patch for:", idx, "img_idx", img_idx, patch)
        graph_points, topo_samples = self.graph_label_generators[img_idx].sample_patch(
            patch, rot_index
        )
        # print("topo_samples:", topo_samples[1][:5])

        pairs, connected, valid = zip(*topo_samples)

        # Handle the case where topo_samples is empty gracefully
        # if not topo_samples:
        #     # Return dummy, empty tensors of expected dimensions if no samples exist in this patch
        #     pairs = np.zeros((0, 2), dtype=np.int32)
        #     connected = np.zeros((0,), dtype=np.bool)
        #     valid = np.zeros((0,), dtype=np.bool)
        #     num_valid_samples_in_patch = 0
        # else:
        #     pairs, connected, valid = zip(*topo_samples)
        #     num_valid_samples_in_patch = np.sum(valid) # Count how many valid entries were returned

        # rgb: [H, W, 3] 0-255
        # masks: [H, W] 0-1

        return {
            "rgb": torch.tensor(rgb_patch, dtype=torch.float32),  # H, W, 3
            "keypoint_mask": torch.tensor(keypoint_mask_patch, dtype=torch.float32)
            / 255.0,  # H, W
            "road_mask": torch.tensor(road_mask_patch, dtype=torch.float32)
            / 255.0,  # H, W
            "graph_points": torch.tensor(
                graph_points, dtype=torch.float32
            ),  # N_points, 2
            "pairs": torch.tensor(pairs, dtype=torch.int32),  # 128, 16, 2 or 512, 16, 2
            "connected": torch.tensor(
                connected, dtype=torch.bool
            ),  # 128, 16 or 512, 16
            "valid": torch.tensor(valid, dtype=torch.bool),  # 128, 16 or 512, 16
            #"num_valid_topo": torch.tensor(num_valid_samples_in_patch, dtype=torch.int32)
        }

import addict
import os

def test_graph_label_generator():
    if not os.path.exists('debug'):
        os.mkdir('debug')

    dataset = 'spacenet'
    #dataset = 'cityscale'
    #sample_id = '18'
    #sample_id = '100'
    #sample_id = 'AOI_4_Shanghai_1061'
    #AOI_2_Vegas_505 # test
    #AOI_4_Shanghai_909 # val
    sample_id = 'AOI_4_Shanghai_399'
    #sample_id = 'AOI_2_Vegas_210'
    if dataset == 'cityscale':
        #rgb_path = './cityscale/20cities/region_166_sat.png'
        rgb_path = f'./cityscale/20cities/region_{sample_id}_sat.png'
        # Load GT Graph
        gt_graph = pickle.load(open(f"./cityscale/20cities/region_{sample_id}_refine_gt_graph.p",'rb'))
        coord_transform = lambda v : v[:, ::-1]
    elif dataset == 'spacenet':
        #rgb_path = 'spacenet/RGB_1.0_meter/AOI_2_Vegas_210__rgb.png'
        rgb_path = f'spacenet/RGB_1.0_meter/{sample_id}__rgb.png'
        # Load GT Graph
        #gt_graph = pickle.load(open(f"spacenet/RGB_1.0_meter/AOI_2_Vegas_210__gt_graph.p",'rb'))
        #gt_graph = pickle.load(open(f"spacenet/RGB_1.0_meter/{sample_id}__gt_graph_dense_spacenet.p",'rb'))
        gt_graph = pickle.load(open(f"spacenet/RGB_1.0_meter/{sample_id}__gt_graph.p",'rb'))

        coord_transform = lambda v : np.stack([v[:, 1], 400 - v[:, 0]], axis=1)
        # coord_transform = lambda v : v[:, ::-1]
    rgb = read_rgb_img(rgb_path)
    config = addict.Dict()
    config.PATCH_SIZE = 512 # 256
    if dataset == 'spacenet':
        config.PATCH_SIZE = 256
    config.ROAD_NMS_RADIUS = 16
    config.TOPO_SAMPLE_NUM = 4
    config.NEIGHBOR_RADIUS = 64
    config.MAX_NEIGHBOR_QUERIES = 16
    gen = GraphLabelGenerator(config, gt_graph, coord_transform, dataset + "_" + sample_id)
    patch = ((x0, y0), (x1, y1)) = ((64, 64), (64+config.PATCH_SIZE, 64+config.PATCH_SIZE))
    #patch = ((x0, y0), (x1, y1)) = ((988, 1293), (1500, 1805))
    test_num = 64
    for i in range(test_num):
        rot_index = np.random.randint(0, 4)
        points, samples = gen.sample_patch(patch, rot_index=rot_index)
        rgb_patch = rgb[y0:y1, x0:x1, ::-1].copy()
        rgb_patch = np.rot90(rgb_patch, rot_index, (0, 1)).copy()
        for pairs, shall_connect, valid in samples:
            color = tuple(int(c) for c in np.random.randint(0, 256, size=3))

            for (src, tgt), connected, is_valid in zip(pairs, shall_connect, valid):
                if not is_valid:
                    continue
                p0, p1 = points[src], points[tgt]
                cv2.circle(rgb_patch, p0.astype(np.int32), 4, color, -1)
                cv2.circle(rgb_patch, p1.astype(np.int32), 2, color, -1)
                if connected:
                    cv2.line(
                        rgb_patch,
                        (int(p0[0]), int(p0[1])),
                        (int(p1[0]), int(p1[1])),
                        (255, 255, 255),
                        1,
                    )
        cv2.imwrite(f'debug/viz_{dataset}_{sample_id}_{i}_test.png', rgb_patch)

if __name__ == '__main__':
    test_graph_label_generator()
