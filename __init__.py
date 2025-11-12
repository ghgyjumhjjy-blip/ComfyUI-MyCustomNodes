# ComfyUI custom node: Auto Chroma BG Picker V2
# Path suggestion: ComfyUI/custom_nodes/auto_chroma_bg_v2/__init__.py
#
# 升级要点（针对白底图）：
# - 默认假设输入为“白底 + 主体”，若未提供 subject_mask，会自动从白底中分离主体：
#   使用 HSV 条件 (V 高且 S 低) 判为白底，其他作为主体；并做一次 3x3 邻域平滑去噪。
# - 新增参数 minor_color_threshold：把“占比很小但存在的颜色段”也纳入禁区，避免出现细节色冲突（如紫色点缀）。
# - 其他逻辑：与 V1 相同，先尝试绿/蓝，否则在全色相里找与禁区最远的色相；输出 RGB + 纯色预览 + 说明。
#
# 依赖：numpy、torch、PIL（Comfy 自带）。

import math
import numpy as np
from PIL import Image
import torch

# ============ 工具函数 ============
def tensor_to_numpy_img(t):
    # Comfy IMAGE: torch.FloatTensor [B,H,W,C] 0..1，C=3
    if isinstance(t, torch.Tensor):
        t = t[0].clip(0,1).cpu().numpy()  # [H,W,C]
        t = (t * 255.0 + 0.5).astype(np.uint8)
        return t
    raise ValueError("IMAGE tensor expected")

def numpy_to_tensor_img(arr):
    # arr: uint8 [H,W,C]
    t = torch.from_numpy(arr.astype(np.float32) / 255.0)[None, ...]
    return t

def rgb_to_hsv_np(rgb):  # rgb: uint8 [H,W,3]
    # 返回 hsv: float [H,W,3]，H 0-360, S 0-1, V 0-1
    rgb_norm = rgb.astype(np.float32) / 255.0
    r, g, b = rgb_norm[...,0], rgb_norm[...,1], rgb_norm[...,2]
    cmax = np.max(rgb_norm, axis=-1)
    cmin = np.min(rgb_norm, axis=-1)
    delta = cmax - cmin + 1e-6

    # Hue
    h = np.zeros_like(cmax)
    mask = delta > 1e-5
    r_eq = (cmax == r) & mask
    g_eq = (cmax == g) & mask
    b_eq = (cmax == b) & mask
    h[r_eq] = (60 * ((g[r_eq] - b[r_eq]) / delta[r_eq]) + 360) % 360
    h[g_eq] = (60 * ((b[g_eq] - r[g_eq]) / delta[g_eq]) + 120) % 360
    h[b_eq] = (60 * ((r[b_eq] - g[b_eq]) / delta[b_eq]) + 240) % 360

    # Saturation
    s = np.zeros_like(cmax)
    s[mask] = delta[mask] / (cmax[mask] + 1e-6)

    v = cmax
    hsv = np.stack([h, s, v], axis=-1)
    return hsv

def hsv_to_rgb_uint8(h, s, v):
    # h: 0-360 float; s,v: 0-1
    h = h % 360.0
    c = v * s
    x = c * (1 - abs(((h / 60.0) % 2) - 1))
    m = v - c

    z = np.zeros_like(h) if isinstance(h, np.ndarray) else 0.0

    def pack(a,b,c_):
        return np.stack([a, b, c_], axis=-1)

    if isinstance(h, np.ndarray):
        rgbp = np.zeros(h.shape + (3,), dtype=np.float32)
        idx = [
            (h < 60),
            (h >= 60) & (h < 120),
            (h >= 120) & (h < 180),
            (h >= 180) & (h < 240),
            (h >= 240) & (h < 300),
            (h >= 300)
        ]
        rgbp[idx[0]] = pack(c, x, z)[idx[0]]
        rgbp[idx[1]] = pack(x, c, z)[idx[1]]
        rgbp[idx[2]] = pack(z, c, x)[idx[2]]
        rgbp[idx[3]] = pack(z, x, c)[idx[3]]
        rgbp[idx[4]] = pack(x, z, c)[idx[4]]
        rgbp[idx[5]] = pack(c, z, x)[idx[5]]
        rgb = (rgbp + m[...,None]) * 255.0
        return np.clip(rgb + 0.5, 0, 255).astype(np.uint8)
    else:
        # scalar path
        if h < 60:
            rp,gp,bp = c,x,0
        elif h < 120:
            rp,gp,bp = x,c,0
        elif h < 180:
            rp,gp,bp = 0,c,x
        elif h < 240:
            rp,gp,bp = 0,x,c
        elif h < 300:
            rp,gp,bp = x,0,c
        else:
            rp,gp,bp = c,0,x
        r = (rp + m)*255.0
        g = (gp + m)*255.0
        b = (bp + m)*255.0
        return int(round(r)), int(round(g)), int(round(b))

def circular_dist_deg(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)

def build_subject_mask_from_white_bg(rgb, s_thresh=0.25, v_thresh=0.92):
    """基于白底假设自动生成主体mask。
       背景条件：V 高于阈值且 S 低于阈值 -> 背景；其余 -> 主体。
       返回 bool mask（True=主体）。"""
    hsv = rgb_to_hsv_np(rgb)
    H = hsv[...,0]
    S = hsv[...,1]
    V = hsv[...,2]
    bg = (V >= v_thresh) & (S <= s_thresh)
    fg = ~bg

    # 3x3 邻域平滑（简单多数法），去掉孤立点/小孔
    # 计算每个像素周围 (含自身) 3x3 中 True 的数量
    pad = np.pad(fg.astype(np.uint8), ((1,1),(1,1)), mode='edge')
    neigh_sum = (
        pad[0:-2,0:-2] + pad[0:-2,1:-1] + pad[0:-2,2:] +
        pad[1:-1,0:-2] + pad[1:-1,1:-1] + pad[1:-1,2:] +
        pad[2:,0:-2] + pad[2:,1:-1] + pad[2:,2:]
    )
    fg_smooth = neigh_sum >= 5  # 多数门限
    return fg_smooth

# ============ 主体色相分析与背景选择 ============
def pick_bg_hue_with_thresholds(huemap, mask, safety_margin_deg, prefer_hues, bins, minor_thr, extra_forbidden_ranges):
    """在加入小比例阈值的情况下，构造禁区并挑选色相。"""
    fg_h = huemap[mask]
    if fg_h.size < 64:
        fg_h = huemap.reshape(-1)

    hist, edges = np.histogram(fg_h, bins=bins, range=(0,360))
    centers = (edges[:-1] + edges[1:]) * 0.5
    total = max(int(fg_h.size), 1)
    proportions = hist.astype(np.float32) / float(total)

    # 1) 选主峰（最多3个）
    top_idx = hist.argsort()[::-1][:3]
    peaks = centers[top_idx]

    # 2) 按占比阈值纳入禁区（即使不是峰）
    minor_idx = np.where(proportions >= minor_thr)[0]
    minor_centers = centers[minor_idx]

    # 合并禁区中心
    centers_all = list(map(float, peaks.tolist())) + list(map(float, minor_centers.tolist()))
    # 去重（近似）：若相差 < bin_width/2 认为同一中心
    bin_w = 360.0 / float(bins)
    centers_all_sorted = sorted(centers_all)
    merged = []
    for c in centers_all_sorted:
        if not merged or abs(c - merged[-1]) > (bin_w * 0.5):
            merged.append(c)

    forbidden = [(float(p), safety_margin_deg) for p in merged]
    forbidden.extend(extra_forbidden_ranges)

    def hue_allowed(h):
        for (hh, mm) in forbidden:
            if circular_dist_deg(h, hh) <= mm:
                return False
        return True

    # 先尝试优先色（绿、蓝）
    allowed_pref = [h for h in prefer_hues if hue_allowed(h)]
    if len(allowed_pref) > 0:
        return allowed_pref[0]

    # 在全色相上搜索与禁区最远的色相
    candidates = np.arange(0, 360, 1, dtype=np.float32)
    scores = np.zeros_like(candidates)
    for i, h in enumerate(candidates):
        dists = [circular_dist_deg(h, hh) - mm for (hh, mm) in forbidden]
        scores[i] = min(dists)  # 越大越安全
    best_idx = np.argmax(scores)
    return float(candidates[best_idx])

def pick_bg_color(image_np,
                  mask_np,
                  safety_margin_deg=24,
                  sat=0.85,
                  val=0.75,
                  target_luma=0.6,
                  prefer_hues=(120.0, 220.0),
                  minor_color_threshold=0.02,
                  bins=36,
                  assume_white_bg=True,
                  white_s_thresh=0.25,
                  white_v_thresh=0.92):
    """核心选择逻辑，返回 (R,G,B), chosen_h。"""
    h, w, _ = image_np.shape
    hsv = rgb_to_hsv_np(image_np)
    huemap = hsv[...,0]

    # 主体采样 mask
    if mask_np is None:
        if assume_white_bg:
            mask_np = build_subject_mask_from_white_bg(image_np, s_thresh=white_s_thresh, v_thresh=white_v_thresh)
        else:
            # 保底：中心椭圆
            yy, xx = np.mgrid[0:h, 0:w]
            cy, cx = (h-1)/2.0, (w-1)/2.0
            ry, rx = (h*0.6)/2.0, (w*0.6)/2.0
            mask_np = (((yy - cy)/ry)**2 + ((xx - cx)/rx)**2) <= 1.0
    else:
        mask_np = (mask_np > 0.5)

    # 额外禁区（肤色）
    skin_center = 30.0
    skin_margin = 20.0
    extra_forbidden = [(skin_center, skin_margin)]

    chosen_h = pick_bg_hue_with_thresholds(
        huemap, mask_np,
        safety_margin_deg=safety_margin_deg,
        prefer_hues=list(prefer_hues),
        bins=bins,
        minor_thr=minor_color_threshold,
        extra_forbidden_ranges=extra_forbidden
    )

    # 先用指定 s,v 生成RGB
    r,g,b = hsv_to_rgb_uint8(chosen_h, sat, val)

    # 调整亮度到目标luma附近（不改变色相）：轻微微调V
    def tune_v_for_luma(h, s, v_init, target_luma):
        v = v_init
        for _ in range(6):
            rr,gg,bb = hsv_to_rgb_uint8(h, s, v)
            y = 0.2126*(rr/255.0) + 0.7152*(gg/255.0) + 0.0722*(bb/255.0)
            dv = target_luma - y
            v = np.clip(v + dv*0.5, 0.35, 0.95)
        return v

    tuned_v = tune_v_for_luma(chosen_h, sat, val, target_luma)
    r,g,b = hsv_to_rgb_uint8(chosen_h, sat, tuned_v)
    return (int(r), int(g), int(b), float(chosen_h))

# ============ ComfyUI 节点类 ============
class AutoChromaBGPickerV2:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "safety_margin_deg": ("INT", {"default": 28, "min": 8, "max": 90, "step": 1}),
                "sat": ("FLOAT", {"default": 0.85, "min": 0.3, "max": 1.0, "step": 0.01}),
                "val": ("FLOAT", {"default": 0.75, "min": 0.3, "max": 1.0, "step": 0.01}),
                "target_luma": ("FLOAT", {"default": 0.60, "min": 0.30, "max": 0.85, "step": 0.01}),
                "prefer_green_blue": ("BOOLEAN", {"default": True}),
                "minor_color_threshold": ("FLOAT", {"default": 0.02, "min": 0.0, "max": 0.2, "step": 0.005}),
                "assume_white_bg": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "white_s_thresh": ("FLOAT", {"default": 0.25, "min": 0.05, "max": 0.6, "step": 0.01}),
                "white_v_thresh": ("FLOAT", {"default": 0.92, "min": 0.7, "max": 1.0, "step": 0.01}),
                "subject_mask": ("MASK",),
            }
        }

    RETURN_TYPES = ("INT", "INT", "INT", "IMAGE", "STRING")
    RETURN_NAMES = ("R", "G", "B", "preview", "explain")
    FUNCTION = "run"
    CATEGORY = "Color/Keying"

    def run(self, image, safety_margin_deg, sat, val, target_luma, prefer_green_blue,
            minor_color_threshold, assume_white_bg, white_s_thresh=0.25, white_v_thresh=0.92,
            subject_mask=None):
        np_img = tensor_to_numpy_img(image)  # [H,W,3] uint8
        mask_np = None
        if subject_mask is not None and isinstance(subject_mask, torch.Tensor):
            # Comfy MASK: [B,1,H,W] float 0..1
            m = subject_mask[0,0].cpu().numpy()
            mask_np = (m > 0.5).astype(np.bool_)

        prefer = (120.0, 220.0) if prefer_green_blue else tuple()

        r,g,b,h = pick_bg_color(
            np_img,
            mask_np,
            safety_margin_deg=int(safety_margin_deg),
            sat=float(sat),
            val=float(val),
            target_luma=float(target_luma),
            prefer_hues=prefer,
            minor_color_threshold=float(minor_color_threshold),
            bins=36,
            assume_white_bg=bool(assume_white_bg),
            white_s_thresh=float(white_s_thresh),
            white_v_thresh=float(white_v_thresh)
        )

        # 生成纯色预览（与输入同分辨率）
        H, W, _ = np_img.shape
        preview = np.zeros((H, W, 3), dtype=np.uint8)
        preview[:,:,:] = np.array([r,g,b], dtype=np.uint8)
        preview_t = numpy_to_tensor_img(preview)

        explain = (
            f"picked_hue={h:.1f}°, RGB=({r},{g},{b}), "
            f"safety±{int(safety_margin_deg)}°, sat={sat:.2f}, val={val:.2f}, "
            f"target_luma≈{target_luma:.2f}, minor_thr={minor_color_threshold:.3f}, "
            f"assume_white_bg={assume_white_bg} (S≤{white_s_thresh:.2f} & V≥{white_v_thresh:.2f})"
        )
        return (int(r), int(g), int(b), preview_t, explain)

NODE_CLASS_MAPPINGS = {
    "AutoChromaBGPickerV2": AutoChromaBGPickerV2
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AutoChromaBGPickerV2": "Auto Chroma BG Picker V2 (white-bg aware)"
}
