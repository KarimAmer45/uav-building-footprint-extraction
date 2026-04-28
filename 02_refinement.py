#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sheet04 - 02_refinement.py
Binary MRF refinement using contrast-sensitive Potts + Gaussian data terms. Allowed imports only.
"""
import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage.morphology import binary_erosion, binary_dilation, square
import math

def load_rgbn(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)  # BGR
    G = img[:, :, 0].astype(np.float32)
    R = img[:, :, 1].astype(np.float32)
    NIR = img[:, :, 2].astype(np.float32)
    I = np.stack([NIR, R, G], axis=-1)
    return img, I

def load_gt_mask(gt_path):
    gt = cv2.imread(gt_path, cv2.IMREAD_COLOR)  # BGR
    if gt is None:
        raise FileNotFoundError(gt_path)
    # Blue channel 255 indicates building class
    m = (gt[:, :, 0] == 255).astype(np.uint8)*255
    return m

def seeds_from_coarse(coarse_mask, erode=2, dilate=2):
    m = (coarse_mask > 0)
    fg_seeds = binary_erosion(m, square(erode)) if erode>0 else m
    bg_seeds = ~binary_dilation(m, square(dilate)) if dilate>0 else ~m
    return fg_seeds, bg_seeds

def fit_diag_gaussians(I, fg_mask, bg_mask):
    eps = 1e-6
    X = I.reshape(-1, 3)
    F = fg_mask.reshape(-1)
    B = bg_mask.reshape(-1)
    Xf = X[F]
    Xb = X[B]
    # If too few seeds, fallback to percentile thresholds
    if Xf.shape[0] < 1000:
        thr = np.percentile(X[:,0], 80)  # NIR high usually not building; but we proceed with data
        F = (I[...,0] < thr).reshape(-1)
        Xf = X[F]
    if Xb.shape[0] < 1000:
        thr = np.percentile(X[:,0], 80)
        B = (I[...,0] >= thr).reshape(-1)
        Xb = X[B]
    mu_f = Xf.mean(axis=0)
    mu_b = Xb.mean(axis=0)
    var_f = Xf.var(axis=0) + eps
    var_b = Xb.var(axis=0) + eps
    return mu_f, var_f, mu_b, var_b

def negloglik_diag(X, mu, var):
    # -log N(x|mu, diag(var)) up to const
    return 0.5*np.sum((X - mu)*(X - mu)/var + np.log(var), axis=-1)

def icm_refine(I, coarse_mask, lamb=0.8, beta=0.005, iters=5):
    h, w, _ = I.shape
    X = I.reshape(-1,3).astype(np.float32)
    L = (coarse_mask>0).astype(np.uint8).reshape(-1)  # 1=fg, 0=bg
    # Seeds
    fg_seeds, bg_seeds = seeds_from_coarse(coarse_mask, erode=3, dilate=3)
    S_fg = fg_seeds.reshape(-1)
    S_bg = bg_seeds.reshape(-1)

    # Precompute contrast weights for 4-neigh
    gray = cv2.cvtColor((I/np.maximum(I.max(),1)).astype(np.float32), cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag2 = gx*gx + gy*gy
    w_ij = np.exp(-beta*gmag2)  # per pixel

    def data_terms(mu_f, var_f, mu_b, var_b):
        Df = negloglik_diag(X, mu_f, var_f)
        Db = negloglik_diag(X, mu_b, var_b)
        return Df, Db

    mu_f, var_f, mu_b, var_b = fit_diag_gaussians(I, fg_seeds, bg_seeds)
    Df, Db = data_terms(mu_f, var_f, mu_b, var_b)

    def smooth_energy(Lvec):
        # 4-neighborhood
        Limg = Lvec.reshape(h, w)
        e = np.zeros((h, w), dtype=np.float32)
        # right neighbors
        dif = (Limg[:, :-1] != Limg[:, 1:]).astype(np.float32)
        e[:, :-1] += w_ij[:, :-1]*dif
        # down neighbors
        dif = (Limg[:-1, :] != Limg[1:, :]).astype(np.float32)
        e[:-1, :] += w_ij[:-1, :]*dif
        return lamb*e.reshape(-1)

    # ICM iterations
    for it in range(iters):
        # Refit class stats using current labels but keep seeds hard
        Limg = L.reshape(h, w)
        fg_cur = Limg.copy().astype(bool)
        bg_cur = ~fg_cur
        # enforce seeds
        fg_cur[S_fg.reshape(h,w)] = True
        bg_cur[S_bg.reshape(h,w)] = True
        mu_f, var_f, mu_b, var_b = fit_diag_gaussians(I, fg_cur, bg_cur)
        Df, Db = data_terms(mu_f, var_f, mu_b, var_b)

        # Pixel-wise update
        # Smoothness contribution per label flip approximated locally by checking neighbors
        Limg = L.reshape(h, w)
        for y in range(h):
            for x in range(w):
                # Skip hard seeds
                if S_fg[y*w+x]:
                    L[y*w+x] = 1
                    continue
                if S_bg[y*w+x]:
                    L[y*w+x] = 0
                    continue
                # unary
                Ef = Df[y*w+x]
                Eb = Db[y*w+x]
                # pairwise with 4-neigh
                Epair_f = 0.0
                Epair_b = 0.0
                if x+1 < w:
                    wv = w_ij[y, x]
                    nbr = Limg[y, x+1]
                    Epair_f += wv * (1 if nbr != 1 else 0)
                    Epair_b += wv * (1 if nbr != 0 else 0)
                if x-1 >= 0:
                    wv = w_ij[y, x-1]
                    nbr = Limg[y, x-1]
                    Epair_f += wv * (1 if nbr != 1 else 0)
                    Epair_b += wv * (1 if nbr != 0 else 0)
                if y+1 < h:
                    wv = w_ij[y, x]
                    nbr = Limg[y+1, x]
                    Epair_f += wv * (1 if nbr != 1 else 0)
                    Epair_b += wv * (1 if nbr != 0 else 0)
                if y-1 >= 0:
                    wv = w_ij[y-1, x]
                    nbr = Limg[y-1, x]
                    Epair_f += wv * (1 if nbr != 1 else 0)
                    Epair_b += wv * (1 if nbr != 0 else 0)
                Ef_total = Ef + 0.5*float(Epair_f)*lamb
                Eb_total = Eb + 0.5*float(Epair_b)*lamb
                L[y*w+x] = 1 if Ef_total < Eb_total else 0
    refined = (L.reshape(h, w)>0).astype(np.uint8)*255
    return refined

def save_pred_3ch(mask, out_path, shape_like_path):
    # Save in same 3-channel format as label: Blue=255 for fg, others 0
    h, w = mask.shape
    pred = np.zeros((h, w, 3), dtype=np.uint8)
    pred[...,0] = mask  # Blue channel
    cv2.imwrite(out_path, pred)

def compute_iou(pred_mask, gt_mask):
    p = (pred_mask > 0)
    g = (gt_mask > 0)
    inter = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    if union == 0:
        return 0.0
    return inter / union

def run(input_img_path, coarse_mask_path, gt_path, out_refined_mask_path, out_pred_tif_path):
    img_bgr, I = load_rgbn(input_img_path)
    coarse = cv2.imread(coarse_mask_path, cv2.IMREAD_GRAYSCALE)
    refined = icm_refine(I, coarse, lamb=0.9, beta=0.01, iters=3)
    cv2.imwrite(out_refined_mask_path, refined)
    save_pred_3ch(refined, out_pred_tif_path, gt_path)
    gt = load_gt_mask(gt_path)
    iou = compute_iou(refined, gt)
    print(f"IoU vs GT: {iou*100:.2f}%")
    return refined, iou

if __name__ == "__main__":
    import argparse, os
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--coarse", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out_mask", required=True)
    ap.add_argument("--out_pred", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out_mask), exist_ok=True)
    refined, iou = run(args.input, args.coarse, args.gt, args.out_mask, args.out_pred)
    print("Saved refined mask to", args.out_mask)
    print("Saved 3-channel pred to", args.out_pred)

# --- Improved function appended for this run ---
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Improved refinement (same file path) with NDVI feature and stronger seeds.
"""
import numpy as np
import cv2
from skimage.morphology import binary_erosion, binary_dilation, square

def load_rgbn(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)  # BGR
    G = img[:, :, 0].astype(np.float32)
    R = img[:, :, 1].astype(np.float32)
    NIR = img[:, :, 2].astype(np.float32)
    return img, NIR, R, G

def compute_ndvi(NIR, R):
    return (NIR - R) / (NIR + R + 1e-6)

def seeds_from_coarse_and_ndvi(coarse_mask, ndvi, fg_erode=4, bg_dilate=6, ndvi_bg_thr=0.2):
    m = (coarse_mask > 0)
    fg = binary_erosion(m, square(fg_erode)) if fg_erode>0 else m
    # background seeds: dilated background plus strong vegetation (high NDVI)
    bg1 = ~binary_dilation(m, square(bg_dilate)) if bg_dilate>0 else ~m
    bg2 = (ndvi > ndvi_bg_thr)
    bg = np.logical_or(bg1, bg2)
    return fg, bg

def fit_diag_gaussians(X, fg_mask, bg_mask):
    eps = 1e-6
    Xf = X[fg_mask.reshape(-1)]
    Xb = X[bg_mask.reshape(-1)]
    # Fallbacks if too few
    if Xf.shape[0] < 2000:
        # pick low NDVI as fg proxy
        ndvi = X[:,3]
        fg_mask2 = (ndvi < np.percentile(ndvi, 35))
        Xf = X[fg_mask2]
    if Xb.shape[0] < 2000:
        ndvi = X[:,3]
        bg_mask2 = (ndvi > np.percentile(ndvi, 65))
        Xb = X[bg_mask2]
    mu_f = Xf.mean(axis=0)
    mu_b = Xb.mean(axis=0)
    var_f = Xf.var(axis=0) + eps
    var_b = Xb.var(axis=0) + eps
    return mu_f, var_f, mu_b, var_b

def negloglik_diag(X, mu, var):
    return 0.5*np.sum((X - mu)*(X - mu)/var + np.log(var), axis=-1)

def refine(input_img_path, coarse_mask, lamb=1.2, beta=0.02, iters=5):
    img, NIR, R, G = load_rgbn(input_img_path)
    h, w = NIR.shape
    ndvi = compute_ndvi(NIR, R)
    # features: NIR, R, G, NDVI
    X = np.stack([NIR, R, G, ndvi], axis=-1).reshape(-1,4).astype(np.float32)

    # Seeds
    fg_seeds, bg_seeds = seeds_from_coarse_and_ndvi(coarse_mask, ndvi, fg_erode=5, bg_dilate=7, ndvi_bg_thr=0.15)
    S_fg = fg_seeds.reshape(-1)
    S_bg = bg_seeds.reshape(-1)

    # Data terms init
    mu_f, var_f, mu_b, var_b = fit_diag_gaussians(X, S_fg, S_bg)
    Df = negloglik_diag(X, mu_f, var_f)
    Db = negloglik_diag(X, mu_b, var_b)

    # Contrast weights from grayscale intensity
    gray = cv2.cvtColor((img/255.0).astype(np.float32), cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag2 = gx*gx + gy*gy
    w_ij = np.exp(-beta*gmag2)

    # Initialize labels
    L = (coarse_mask>0).astype(np.uint8).reshape(-1)

    # ICM
    for it in range(iters):
        # Refit with current labels + seeds
        Limg = L.reshape(h, w)
        fg_cur = Limg.copy().astype(bool)
        bg_cur = ~fg_cur
        fg_cur[S_fg.reshape(h,w)] = True
        bg_cur[S_bg.reshape(h,w)] = True
        mu_f, var_f, mu_b, var_b = fit_diag_gaussians(X, fg_cur.reshape(-1), bg_cur.reshape(-1))
        Df = negloglik_diag(X, mu_f, var_f)
        Db = negloglik_diag(X, mu_b, var_b)

        # Update each pixel
        Limg = L.reshape(h, w)
        for y in range(h):
            for x in range(w):
                idx = y*w + x
                if S_fg[idx]:
                    L[idx] = 1
                    continue
                if S_bg[idx]:
                    L[idx] = 0
                    continue
                Ef = Df[idx]
                Eb = Db[idx]
                # pairwise
                Epf = 0.0; Epb = 0.0
                if x+1 < w:
                    wv = w_ij[y, x]
                    nbr = Limg[y, x+1]
                    Epf += wv * (1 if nbr != 1 else 0)
                    Epb += wv * (1 if nbr != 0 else 0)
                if x-1 >= 0:
                    wv = w_ij[y, x-1]
                    nbr = Limg[y, x-1]
                    Epf += wv * (1 if nbr != 1 else 0)
                    Epb += wv * (1 if nbr != 0 else 0)
                if y+1 < h:
                    wv = w_ij[y, x]
                    nbr = Limg[y+1, x]
                    Epf += wv * (1 if nbr != 1 else 0)
                    Epb += wv * (1 if nbr != 0 else 0)
                if y-1 >= 0:
                    wv = w_ij[y-1, x]
                    nbr = Limg[y-1, x]
                    Epf += wv * (1 if nbr != 1 else 0)
                    Epb += wv * (1 if nbr != 0 else 0)
                Ef_total = Ef + lamb*0.5*Epf
                Eb_total = Eb + lamb*0.5*Epb
                L[idx] = 1 if Ef_total < Eb_total else 0
    refined = (L.reshape(h, w)>0).astype(np.uint8)*255
    return refined
