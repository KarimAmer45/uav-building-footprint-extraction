#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sheet04 - 01_segmentation.py
Initial coarse building segmentation using NIR/Red/Green + NDVI + texture, within allowed imports.
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage.morphology import remove_small_objects, remove_small_holes
from skimage.measure import label

def load_data(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)  # BGR
    if img is None:
        raise FileNotFoundError(f"Could not read image at {img_path}")
    # Map to NIR, R, G per sheet note (OpenCV loads BGR): B=G, G=R, R=NIR
    G = img[:, :, 0].astype(np.float32)
    R = img[:, :, 1].astype(np.float32)
    NIR = img[:, :, 2].astype(np.float32)
    return img, NIR, R, G

def compute_features(NIR, R, G):
    eps = 1e-6
    ndvi = (NIR - R) / (NIR + R + eps)

    # Gradient magnitude as texture
    gx = cv2.Sobel(NIR, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(NIR, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)

    # Local variance proxy via blur difference
    blur = cv2.GaussianBlur(NIR, (5,5), 0)
    var_local = cv2.absdiff(NIR, blur)

    feats = np.stack([NIR, R, G, ndvi, grad, var_local], axis=-1)
    # Standardize
    f = feats.reshape(-1, feats.shape[-1])
    mu = f.mean(axis=0, keepdims=True)
    sigma = f.std(axis=0, keepdims=True) + 1e-6
    f_std = (f - mu) / sigma
    return f_std.reshape(feats.shape), mu, sigma

def kmeans_coarse_mask(features, k=5, sample_fraction=0.1, seed=0):
    h, w, c = features.shape
    rng = np.random.default_rng(seed)
    N = h*w
    idx = rng.choice(N, size=max(20000, int(N*sample_fraction)), replace=False)
    sample = features.reshape(-1, c)[idx].astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
    compactness, labels, centers = cv2.kmeans(sample, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    # Assign full image by nearest center
    all_f = features.reshape(-1, c).astype(np.float32)
    dists = np.linalg.norm(all_f[:, None, :] - centers[None, :, :], axis=2)
    assign = dists.argmin(axis=1).reshape(h, w)
    return assign, centers

def select_building_cluster(assign, features):
    # Heuristic: buildings have low NDVI and moderate texture (grad).
    ndvi = features[..., 3]
    grad = features[..., 4]
    k_ids = np.unique(assign)
    scores = []
    for k in k_ids:
        mask = (assign == k)
        if mask.sum() == 0:
            scores.append((k, 1e9))
            continue
        score = np.median(ndvi[mask]) + 0.1*np.median(grad[mask])  # lower is better
        scores.append((k, score))
    scores.sort(key=lambda x: x[1])
    best_k = scores[0][0]
    return (assign == best_k).astype(np.uint8)*255

def postprocess(mask):
    # Morph open/close and remove tiny regions/holes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=1)
    lab = label(m > 0, connectivity=1)
    m_bool = remove_small_objects(lab, min_size=200)
    m = (m_bool > 0).astype(np.uint8)*255
    m_bool = remove_small_holes(m.astype(bool), area_threshold=400)
    m = (m_bool).astype(np.uint8)*255
    return m

def run(input_img_path, output_mask_path):
    img, NIR, R, G = load_data(input_img_path)
    feats, mu, sigma = compute_features(NIR, R, G)
    assign, centers = kmeans_coarse_mask(feats, k=5, sample_fraction=0.08, seed=0)
    coarse = select_building_cluster(assign, feats)
    coarse = postprocess(coarse)
    cv2.imwrite(output_mask_path, coarse)
    return coarse

if __name__ == "__main__":
    import argparse, os
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    m = run(args.input, args.out)
    print("Saved coarse mask to", args.out, "FG pixels:", int((m>0).sum()))
