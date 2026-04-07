"""
KITTI label I/O in official format (local copy, no MonoDETR dependency).
"""
import pathlib
import re
import numpy as np


def get_image_index_str(img_idx):
    return "{:06d}".format(img_idx)


def get_label_anno(label_path):
    annotations = {
        'name': [],
        'truncated': [],
        'occluded': [],
        'alpha': [],
        'bbox': [],
        'dimensions': [],
        'location': [],
        'rotation_y': [],
    }
    with open(label_path, 'r') as f:
        lines = f.readlines()
    content = [line.strip().split(' ') for line in lines]
    content = [x for x in content if len(x) >= 15]
    if len(content) == 0:
        annotations['name'] = np.array([])
        annotations['truncated'] = np.array([])
        annotations['occluded'] = np.array([])
        annotations['alpha'] = np.array([])
        annotations['bbox'] = np.zeros((0, 4), dtype=np.float64)
        annotations['dimensions'] = np.zeros((0, 3), dtype=np.float64)
        annotations['location'] = np.zeros((0, 3), dtype=np.float64)
        annotations['rotation_y'] = np.array([])
        annotations['score'] = np.array([])
        return annotations
    annotations['name'] = np.array([x[0] for x in content])
    annotations['truncated'] = np.array([float(x[1]) for x in content])
    annotations['occluded'] = np.array([int(x[2]) for x in content])
    annotations['alpha'] = np.array([float(x[3]) for x in content])
    annotations['bbox'] = np.array(
        [[float(info) for info in x[4:8]] for x in content]).reshape(-1, 4)
    annotations['dimensions'] = np.array(
        [[float(info) for info in x[8:11]] for x in content]).reshape(-1, 3)[:, [2, 0, 1]]
    annotations['location'] = np.array(
        [[float(info) for info in x[11:14]] for x in content]).reshape(-1, 3)
    annotations['rotation_y'] = np.array([float(x[14]) for x in content]).reshape(-1)
    if len(content[0]) == 16:
        annotations['score'] = np.array([float(x[15]) for x in content])
    else:
        annotations['score'] = np.zeros(len(annotations['bbox']))
    return annotations


def get_label_annos(label_folder, image_ids=None):
    if image_ids is None:
        label_folder = pathlib.Path(label_folder)
        filepaths = label_folder.glob('*.txt')
        prog = re.compile(r'^\d{6}.txt$')
        filepaths = [f for f in filepaths if prog.match(f.name)]
        image_ids = sorted([int(p.stem) for p in filepaths])
    if not isinstance(image_ids, list):
        image_ids = list(range(image_ids))
    annos = []
    label_folder = pathlib.Path(label_folder)
    for idx in image_ids:
        image_idx = get_image_index_str(idx)
        label_filename = label_folder / (image_idx + '.txt')
        if label_filename.exists():
            annos.append(get_label_anno(str(label_filename)))
        else:
            annos.append({
                'name': np.array([]), 'truncated': np.array([]), 'occluded': np.array([]),
                'alpha': np.array([]), 'bbox': np.zeros((0, 4), dtype=np.float64),
                'dimensions': np.zeros((0, 3), dtype=np.float64),
                'location': np.zeros((0, 3), dtype=np.float64),
                'rotation_y': np.array([]), 'score': np.array([]),
            })
    return annos
