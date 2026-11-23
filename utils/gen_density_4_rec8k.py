import os
import json
import argparse
import numpy as np
from PIL import Image
from tqdm import tqdm
from scipy.ndimage import gaussian_filter

import torch
from torchvision import transforms as T

def generate_rec8k_density_maps(data_path, crop_size=384):
    
    # 1. 路径准备
    output_dir = os.path.join(data_path, f'gt_density_map_{crop_size}')
    images_dir = os.path.join(data_path, 'rec-8k')
    anno_path = os.path.join(data_path, 'annotations.json')

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 2. 加载标注
    with open(anno_path, 'r') as f:
        annotations = json.load(f)

    print(f"start for {len(annotations)} images to generate density maps...")

    # 3. 遍历处理
    for im_name, prompts in tqdm(annotations.items()):
        # 获取原始图像尺寸以计算缩放比例
        im_path = os.path.join(images_dir, im_name)
        if not os.path.exists(im_path):
            continue
            
        img = Image.open(im_path)
        wd, ht = img.size
        
        # 参照 REC8K.py 的缩放逻辑：
        # 先 resize 到至少 crop_size，然后再进行缩放
        re_w = crop_size if wd < crop_size else wd
        re_h = crop_size if ht < crop_size else ht
        
        # 计算坐标缩放比例 (基于最终 crop_size 的统一缩放)
        # 注意：REC8K 在训练时通常会将图像 resize 到 (crop_size, crop_size)
        w_ratio = crop_size / wd
        h_ratio = crop_size / ht

        # 创建该图片的专用文件夹
        img_output_subdir = os.path.join(output_dir, os.path.splitext(im_name)[0])
        if not os.path.exists(img_output_subdir):
            os.makedirs(img_output_subdir)

        # 遍历该图片下的所有 prompt（如 "person", "car" 等）
        for prompt_text, info in prompts.items():
            pts = np.array(info['points'])
            
            # 创建空白密度图 (大小为 crop_size x crop_size)
            dmap = np.zeros((crop_size, crop_size), dtype=np.float32)
            
            if len(pts) > 0:
                # 缩放坐标并取整
                scaled_pts = pts * [w_ratio, h_ratio]
                for pt in scaled_pts:
                    x, y = int(pt[0]), int(pt[1])
                    # 边界检查
                    if 0 <= x < crop_size and 0 <= y < crop_size:
                        dmap[y, x] += 1
                
                # 高斯平滑
                # 参照 FSC147 逻辑：若无 bbox 则使用固定 sigma，或根据点密度自适应
                # 这里使用常见的固定 sigma=4 或基于 crop_size 的比例
                sigma = 3 
                dmap = gaussian_filter(dmap, sigma=sigma)

            # 保存文件名处理：小写、空格转下划线
            save_name = prompt_text.lower().strip().replace(" ", "_") + ".npy"
            np.save(os.path.join(img_output_subdir, save_name), dmap)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="REC-8K Density Map Generator")
    parser.add_argument('--data_path', type=str, default="/home/pengshun/datasets/REC-8K", help="REC-8K root dir")
    parser.add_argument('--crop_size', type=int, default=384, help="size for density maps")
    
    args = parser.parse_args()
    generate_rec8k_density_maps(args.data_path, args.crop_size)