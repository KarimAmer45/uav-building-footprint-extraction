#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sheet04 - 03_vectorization.py
Vectorize refined mask into building polygons using contours and polygon approximation.
"""
import numpy as np
import cv2
import time
import matplotlib as mlp
import matplotlib.pyplot as plt

def vectorize(mask, min_area=300):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        epsilon = 0.01 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        polys.append(approx[:,0,:])  # (N,2)
    return polys

def overlay_polys(img_bgr, polys):
    vis = img_bgr.copy()
    for poly in polys:
        pts = poly.reshape(-1,1,2).astype(np.int32)
        cv2.polylines(vis, [pts], isClosed=True, color=(255,255,255), thickness=2)
    return vis

def run(input_img_path, refined_mask_path, out_overlay_path):
    img = cv2.imread(input_img_path, cv2.IMREAD_COLOR)
    mask = cv2.imread(refined_mask_path, cv2.IMREAD_GRAYSCALE)
    polys = vectorize(mask, min_area=500)
    vis = overlay_polys(img, polys)
    cv2.imwrite(out_overlay_path, vis)
    print(f"Saved overlay with {len(polys)} polygons to {out_overlay_path}")
    return polys, vis

if __name__ == "__main__":
    import argparse, os
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    polys, vis = run(args.input, args.mask, args.out)
