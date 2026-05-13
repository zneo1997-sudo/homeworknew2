# -*- coding: utf-8 -*-
"""
Vibe Coding 图像滤波交互式网页
功能覆盖：
1. 空间域滤波：Box / Gaussian / Median / Sobel / Laplacian / Bilateral
2. 局部区域梯度方向演示
3. 频率域滤波：傅里叶变换、频谱图、低通/高通/带通/高斯频域滤波
4. 旋转 / 平移 / 缩放下的频谱变化对比
5. 内置示例 + 用户上传图片

重要说明：
为避免 Streamlit Cloud / Linux 环境中 matplotlib 和 PIL 生成图片时中文字体缺失，
本代码将“生成图片内部”的文字全部改成英文。
网页界面文字仍然保留中文。
"""

import io
import math
import platform
import warnings

warnings.filterwarnings("ignore")

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager


# =========================
# 页面基础设置
# =========================
st.set_page_config(
    page_title="Vibe Coding 图像滤波实验室",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================
# matplotlib 字体设置
# =========================
def setup_matplotlib_font():
    """
    网页部署环境不一定有中文字体。
    因此 matplotlib 图内标题统一使用英文。
    这里仅设置一个稳定字体，避免负号显示异常。
    """
    matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    return "DejaVu Sans"


APP_FONT = setup_matplotlib_font()


def get_pil_font(size=24):
    """
    PIL 图片内标注也统一使用英文，所以使用 DejaVuSans 即可。
    """
    possible_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]

    for path in possible_paths:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue

    return ImageFont.load_default()


# =========================
# 页面 CSS 美化
# =========================
st.markdown(
    """
<style>
html, body, [class*="css"] {
    font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "Source Han Sans SC", Arial, sans-serif;
}

.main {
    background: linear-gradient(180deg, #f8fafc 0%, #eef2ff 100%);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero-card {
    padding: 1.5rem 1.7rem;
    border-radius: 24px;
    background: linear-gradient(135deg, #111827 0%, #1e3a8a 45%, #7c3aed 100%);
    color: white;
    box-shadow: 0 18px 45px rgba(15, 23, 42, 0.22);
    margin-bottom: 1.2rem;
}

.hero-title {
    font-size: 2.1rem;
    font-weight: 800;
    margin-bottom: 0.35rem;
}

.hero-subtitle {
    font-size: 1rem;
    opacity: 0.92;
    line-height: 1.7;
}

.info-card {
    padding: 1rem 1.1rem;
    background: rgba(255, 255, 255, 0.88);
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 18px;
    box-shadow: 0 10px 26px rgba(15, 23, 42, 0.08);
    margin-bottom: 1rem;
}

.small-note {
    color: #475569;
    font-size: 0.92rem;
    line-height: 1.65;
}

.section-title {
    font-size: 1.35rem;
    font-weight: 760;
    color: #0f172a;
    margin: 1rem 0 0.45rem 0;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 0.6rem;
}

.stTabs [data-baseweb="tab"] {
    background-color: white;
    border-radius: 999px;
    padding: 0.6rem 1.1rem;
    border: 1px solid rgba(148, 163, 184, 0.35);
}

.stTabs [aria-selected="true"] {
    background: #1d4ed8 !important;
    color: white !important;
}

div[data-testid="stMetricValue"] {
    font-size: 1.35rem;
}
</style>
""",
    unsafe_allow_html=True,
)


# =========================
# 通用工具函数
# =========================
def pil_to_rgb_np(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB")
    return np.array(img)


def rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def resize_for_display(rgb: np.ndarray, max_side=960) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = min(max_side / max(h, w), 1.0)

    if scale < 1:
        rgb = cv2.resize(
            rgb,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA,
        )

    return rgb


def normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    min_v, max_v = np.min(arr), np.max(arr)

    if max_v - min_v < 1e-8:
        return np.zeros_like(arr, dtype=np.uint8)

    out = (arr - min_v) / (max_v - min_v) * 255
    return np.clip(out, 0, 255).astype(np.uint8)


def image_to_bytes(img_np: np.ndarray) -> bytes:
    if len(img_np.shape) == 2:
        img = Image.fromarray(img_np.astype(np.uint8))
    else:
        img = Image.fromarray(img_np.astype(np.uint8))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_grid_figure(images, titles, cols=3, figsize=(12, 8), cmap=None):
    """
    图片内部标题必须使用英文，避免云端部署时中文字体缺失出现口口口。
    """
    rows = math.ceil(len(images) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=figsize)

    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = np.array([axes])
    elif cols == 1:
        axes = np.array([[ax] for ax in axes])

    axes = axes.flatten()

    for ax, img, title in zip(axes, images, titles):
        if len(img.shape) == 2:
            ax.imshow(img, cmap=cmap or "gray")
        else:
            ax.imshow(img)

        ax.set_title(title, fontsize=12)
        ax.axis("off")

    for i in range(len(images), len(axes)):
        axes[i].axis("off")

    plt.tight_layout()
    return fig


def sharpness_laplacian(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def gradient_strength(gray: np.ndarray) -> float:
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return float(np.mean(mag))


def noise_estimate(gray: np.ndarray) -> float:
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    residual = gray.astype(np.float32) - blurred.astype(np.float32)
    return float(np.std(residual))


# =========================
# 内置示例图像
# =========================
@st.cache_data
def generate_sample_image(kind: str, size: int = 512) -> Image.Image:
    """
    生成内置示例图，不依赖外部图片，便于 GitHub + Streamlit 部署。
    图片中只使用英文，避免中文乱码。
    """
    h, w = size, size
    img = np.zeros((h, w, 3), dtype=np.uint8)

    if kind == "几何边缘示例":
        img[:] = (245, 247, 250)
        cv2.rectangle(img, (70, 80), (240, 250), (40, 90, 220), -1)
        cv2.circle(img, (350, 170), 80, (230, 90, 80), -1)
        cv2.line(img, (60, 420), (460, 320), (20, 150, 80), 12)
        cv2.putText(
            img,
            "Filter",
            (135, 410),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.6,
            (20, 20, 20),
            4,
        )

    elif kind == "纹理频谱示例":
        y, x = np.mgrid[0:h, 0:w]
        pattern = (
            127
            + 60 * np.sin(2 * np.pi * x / 28)
            + 45 * np.sin(2 * np.pi * (x + y) / 42)
            + 30 * np.sin(2 * np.pi * y / 70)
        )
        pattern = np.clip(pattern, 0, 255).astype(np.uint8)
        img = cv2.merge(
            [
                pattern,
                np.roll(pattern, 25, axis=1),
                np.roll(pattern, 45, axis=0),
            ]
        )
        cv2.circle(img, (260, 260), 95, (250, 250, 250), 4)

    elif kind == "含噪图像示例":
        base = np.zeros((h, w, 3), dtype=np.uint8)
        base[:] = (235, 240, 245)
        cv2.rectangle(base, (90, 100), (430, 390), (65, 120, 210), -1)
        cv2.circle(base, (260, 245), 110, (245, 180, 80), -1)
        cv2.putText(
            base,
            "Noise",
            (150, 280),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.7,
            (30, 30, 30),
            5,
        )
        rng = np.random.default_rng(42)
        noise = rng.normal(0, 28, base.shape).astype(np.float32)
        img = np.clip(base.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    else:
        img[:] = (240, 240, 240)

    return Image.fromarray(img)


def load_image_from_sidebar() -> np.ndarray:
    st.sidebar.markdown("## 图像输入")

    source = st.sidebar.radio(
        "选择图像来源",
        ["内置示例", "上传图片"],
        horizontal=True,
    )

    if source == "内置示例":
        sample_name = st.sidebar.selectbox(
            "选择示例图像",
            ["几何边缘示例", "纹理频谱示例", "含噪图像示例"],
        )
        pil_img = generate_sample_image(sample_name)
    else:
        uploaded = st.sidebar.file_uploader(
            "上传 JPG / JPEG / PNG / BMP / WEBP 图片",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
        )

        if uploaded is None:
            st.sidebar.info("未上传图片时，默认使用内置示例。")
            pil_img = generate_sample_image("几何边缘示例")
        else:
            pil_img = Image.open(uploaded)

    rgb = pil_to_rgb_np(pil_img)
    rgb = resize_for_display(rgb, max_side=960)
    return rgb


# =========================
# 空间滤波
# =========================
def apply_spatial_filters(
    rgb: np.ndarray,
    kernel_size: int,
    gaussian_sigma: float,
    median_size: int,
):
    gray = rgb_to_gray(rgb)

    if kernel_size % 2 == 0:
        kernel_size += 1

    if median_size % 2 == 0:
        median_size += 1

    box = cv2.blur(rgb, (kernel_size, kernel_size))
    gaussian = cv2.GaussianBlur(rgb, (kernel_size, kernel_size), gaussian_sigma)
    median = cv2.medianBlur(rgb, median_size)
    bilateral = cv2.bilateralFilter(rgb, d=9, sigmaColor=75, sigmaSpace=75)

    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = normalize_to_uint8(np.sqrt(sobel_x ** 2 + sobel_y ** 2))

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian = normalize_to_uint8(np.abs(laplacian))

    results = {
        "原图": rgb,
        "Box 均值滤波": box,
        "Gaussian 高斯滤波": gaussian,
        "Median 中值滤波": median,
        "Bilateral 双边滤波": bilateral,
        "Sobel 边缘强度": sobel_mag,
        "Laplacian 二阶边缘": laplacian,
    }

    return results


def build_filter_metrics(results):
    rows = []

    for name, img in results.items():
        if len(img.shape) == 3:
            gray = rgb_to_gray(img)
        else:
            gray = img

        rows.append(
            {
                "方法": name,
                "清晰度/边缘变化": round(sharpness_laplacian(gray), 2),
                "平均梯度强度": round(gradient_strength(gray), 2),
                "噪声估计": round(noise_estimate(gray), 2),
            }
        )

    return rows


# =========================
# 局部梯度分析
# =========================
def draw_roi_and_arrow(rgb, x, y, w, h, angle_deg, magnitude):
    """
    在图像内部标注使用英文，避免中文乱码。
    """
    img = Image.fromarray(rgb.copy())
    draw = ImageDraw.Draw(img)
    font = get_pil_font(22)

    x2, y2 = x + w, y + h
    draw.rectangle([x, y, x2, y2], outline=(255, 40, 40), width=4)

    cx, cy = x + w // 2, y + h // 2
    length = int(min(w, h) * 0.38)
    theta = math.radians(angle_deg)

    ex = int(cx + length * math.cos(theta))
    ey = int(cy + length * math.sin(theta))

    draw.line([cx, cy, ex, ey], fill=(255, 230, 0), width=6)

    arrow_size = 14
    left = theta + math.radians(150)
    right = theta - math.radians(150)

    p1 = (
        int(ex + arrow_size * math.cos(left)),
        int(ey + arrow_size * math.sin(left)),
    )
    p2 = (
        int(ex + arrow_size * math.cos(right)),
        int(ey + arrow_size * math.sin(right)),
    )

    draw.polygon([(ex, ey), p1, p2], fill=(255, 230, 0))

    label = f"Main Direction: {angle_deg:.1f} deg   Strength: {magnitude:.2f}"
    draw.rectangle([10, 10, 10 + 590, 55], fill=(15, 23, 42))
    draw.text((20, 18), label, fill=(255, 255, 255), font=font)

    return np.array(img)


def local_gradient_analysis(rgb, x, y, w, h):
    gray = rgb_to_gray(rgb)
    H, W = gray.shape

    x = int(np.clip(x, 0, W - 2))
    y = int(np.clip(y, 0, H - 2))
    w = int(np.clip(w, 8, W - x))
    h = int(np.clip(h, 8, H - y))

    roi = gray[y : y + h, x : x + w]

    gx = cv2.Sobel(roi, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi, cv2.CV_64F, 0, 1, ksize=3)

    mag = np.sqrt(gx ** 2 + gy ** 2)
    angle = np.degrees(np.arctan2(gy, gx))

    weighted_gx = float(np.sum(gx * mag) / (np.sum(mag) + 1e-8))
    weighted_gy = float(np.sum(gy * mag) / (np.sum(mag) + 1e-8))

    main_angle = math.degrees(math.atan2(weighted_gy, weighted_gx))
    main_mag = float(np.mean(mag))

    vis = draw_roi_and_arrow(rgb, x, y, w, h, main_angle, main_mag)

    mag_vis = normalize_to_uint8(mag)
    angle_vis = normalize_to_uint8(angle + 180)

    return {
        "roi": roi,
        "gx": gx,
        "gy": gy,
        "mag": mag,
        "angle": angle,
        "mag_vis": mag_vis,
        "angle_vis": angle_vis,
        "main_angle": main_angle,
        "main_mag": main_mag,
        "annotated": vis,
    }


def plot_gradient_orientation(angle, mag):
    """
    图表内部文字使用英文，避免云端中文字体缺失。
    """
    fig, ax = plt.subplots(figsize=(7, 4))

    bins = np.linspace(-180, 180, 37)
    weights = mag.flatten()

    ax.hist(angle.flatten(), bins=bins, weights=weights)
    ax.set_title("Gradient Orientation Histogram")
    ax.set_xlabel("Gradient Direction / Degree")
    ax.set_ylabel("Weighted Magnitude")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    return fig


# =========================
# 频率域处理
# =========================
def fft_spectrum(gray):
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)

    magnitude = np.log1p(np.abs(fshift))
    spectrum = normalize_to_uint8(magnitude)

    return f, fshift, spectrum


def create_frequency_mask(shape, filter_type, cutoff, cutoff2=None, gaussian_sigma=25):
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2

    y, x = np.ogrid[:rows, :cols]
    dist = np.sqrt((x - ccol) ** 2 + (y - crow) ** 2)

    if filter_type == "理想低通":
        mask = dist <= cutoff

    elif filter_type == "理想高通":
        mask = dist >= cutoff

    elif filter_type == "理想带通":
        if cutoff2 is None:
            cutoff2 = cutoff * 2

        low, high = sorted([cutoff, cutoff2])
        mask = (dist >= low) & (dist <= high)

    elif filter_type == "高斯低通":
        mask = np.exp(-(dist ** 2) / (2 * gaussian_sigma ** 2))
        return mask.astype(np.float32)

    elif filter_type == "高斯高通":
        mask = 1 - np.exp(-(dist ** 2) / (2 * gaussian_sigma ** 2))
        return mask.astype(np.float32)

    else:
        mask = np.ones(shape, dtype=np.float32)

    return mask.astype(np.float32)


def apply_frequency_filter(gray, filter_type, cutoff, cutoff2, gaussian_sigma):
    _, fshift, spectrum = fft_spectrum(gray)

    mask = create_frequency_mask(
        gray.shape,
        filter_type=filter_type,
        cutoff=cutoff,
        cutoff2=cutoff2,
        gaussian_sigma=gaussian_sigma,
    )

    filtered_shift = fshift * mask

    filtered_spectrum = normalize_to_uint8(np.log1p(np.abs(filtered_shift)))

    ishift = np.fft.ifftshift(filtered_shift)
    img_back = np.fft.ifft2(ishift)
    img_back = np.abs(img_back)
    img_back = normalize_to_uint8(img_back)

    mask_vis = normalize_to_uint8(mask)

    return spectrum, mask_vis, filtered_spectrum, img_back


# =========================
# 图像变换与频谱比较
# =========================
def transform_image(gray, mode, rotate_angle=30, tx=40, ty=25, scale=0.75):
    h, w = gray.shape

    if mode == "原图":
        return gray.copy()

    if mode == "旋转":
        M = cv2.getRotationMatrix2D((w // 2, h // 2), rotate_angle, 1.0)
        return cv2.warpAffine(
            gray,
            M,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )

    if mode == "平移":
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        return cv2.warpAffine(
            gray,
            M,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )

    if mode == "缩放":
        scaled = cv2.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_LINEAR,
        )

        canvas = np.zeros_like(gray)
        sh, sw = scaled.shape

        if sh >= h or sw >= w:
            start_y = max((sh - h) // 2, 0)
            start_x = max((sw - w) // 2, 0)
            return scaled[start_y : start_y + h, start_x : start_x + w]

        y0 = (h - sh) // 2
        x0 = (w - sw) // 2
        canvas[y0 : y0 + sh, x0 : x0 + sw] = scaled
        return canvas

    return gray.copy()


def plot_spectrum_comparison(gray, rotate_angle, tx, ty, scale):
    """
    频谱比较图内部标题使用英文，避免中文乱码。
    """
    modes_en = ["Original", "Rotation", "Translation", "Scaling"]

    transformed = [
        transform_image(gray, "原图"),
        transform_image(gray, "旋转", rotate_angle=rotate_angle),
        transform_image(gray, "平移", tx=tx, ty=ty),
        transform_image(gray, "缩放", scale=scale),
    ]

    spectra = [fft_spectrum(img)[2] for img in transformed]

    images = []
    titles = []

    for mode, img, spec in zip(modes_en, transformed, spectra):
        images.append(img)
        titles.append(f"{mode} Image")

        images.append(spec)
        titles.append(f"{mode} Spectrum")

    fig = make_grid_figure(
        images,
        titles,
        cols=4,
        figsize=(14, 7),
        cmap="gray",
    )

    return fig


# =========================
# 页面主体
# =========================
st.markdown(
    """
<div class="hero-card">
    <div class="hero-title">Vibe Coding 图像滤波实验室</div>
    <div class="hero-subtitle">
        一个用于课堂展示的交互式图像处理网页：空间滤波、局部梯度方向、傅里叶频域滤波、频谱变化对比全部集成在一个页面中。
    </div>
</div>
""",
    unsafe_allow_html=True,
)

rgb = load_image_from_sidebar()
gray = rgb_to_gray(rgb)

st.sidebar.markdown("---")
st.sidebar.markdown("## 当前图像信息")
st.sidebar.write(f"尺寸：{rgb.shape[1]} × {rgb.shape[0]}")
st.sidebar.write("通道：RGB / 灰度分析")
st.sidebar.write(f"图像内绘图字体：{APP_FONT}")

with st.expander("查看当前输入图像", expanded=True):
    c1, c2 = st.columns([1.1, 1])

    with c1:
        st.image(rgb, caption="当前输入图像", use_container_width=True)

    with c2:
        st.markdown(
            """
<div class="info-card">
    <b>实验说明</b>
    <div class="small-note">
    本网页将同一张输入图像用于不同实验模块。空间滤波主要观察平滑、去噪、边缘增强效果；
    梯度模块用于分析局部区域的边缘方向；频率域模块用于展示傅里叶频谱、频域滤波以及图像变换对频谱的影响。
    </div>
</div>
""",
            unsafe_allow_html=True,
        )

        st.metric("图像宽度", rgb.shape[1])
        st.metric("图像高度", rgb.shape[0])


tab1, tab2, tab3, tab4 = st.tabs(
    [
        "空间滤波器比较",
        "局部梯度方向演示",
        "频率域滤波",
        "旋转/平移/缩放频谱对比",
    ]
)


# =========================
# Tab 1：空间滤波器比较
# =========================
with tab1:
    st.markdown(
        '<div class="section-title">常见空间图像滤波器比较</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        kernel_size = st.slider(
            "Box / Gaussian 核大小",
            3,
            31,
            7,
            step=2,
        )

    with c2:
        gaussian_sigma = st.slider(
            "Gaussian sigma",
            0.1,
            8.0,
            1.5,
            step=0.1,
        )

    with c3:
        median_size = st.slider(
            "Median 核大小",
            3,
            21,
            5,
            step=2,
        )

    results = apply_spatial_filters(
        rgb,
        kernel_size,
        gaussian_sigma,
        median_size,
    )

    title_map = {
        "原图": "Original",
        "Box 均值滤波": "Box Filter",
        "Gaussian 高斯滤波": "Gaussian Filter",
        "Median 中值滤波": "Median Filter",
        "Bilateral 双边滤波": "Bilateral Filter",
        "Sobel 边缘强度": "Sobel Edge",
        "Laplacian 二阶边缘": "Laplacian Edge",
    }

    imgs = list(results.values())
    titles = [title_map.get(k, k) for k in results.keys()]

    fig = make_grid_figure(
        imgs,
        titles,
        cols=3,
        figsize=(12, 9),
        cmap="gray",
    )

    st.pyplot(fig, use_container_width=True)

    st.markdown("#### 滤波结果指标比较")

    metrics = build_filter_metrics(results)
    st.dataframe(metrics, use_container_width=True, hide_index=True)

    st.markdown(
        """
<div class="info-card">
    <b>观察要点：</b>
    <div class="small-note">
    Box 和 Gaussian 会让图像更平滑，但边缘也会被削弱；
    Median 对椒盐噪声更有效；Bilateral 在平滑噪声的同时更容易保留边缘；
    Sobel 和 Laplacian 更适合突出边缘和纹理变化。
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

    selected_download = st.selectbox(
        "选择一个结果下载",
        list(results.keys()),
    )

    safe_name = selected_download.replace("/", "_").replace("\\", "_")

    st.download_button(
        label="下载当前滤波结果 PNG",
        data=image_to_bytes(results[selected_download]),
        file_name=f"{safe_name}.png",
        mime="image/png",
    )


# =========================
# Tab 2：局部梯度方向演示
# =========================
with tab2:
    st.markdown(
        '<div class="section-title">图像局部区域梯度方向计算</div>',
        unsafe_allow_html=True,
    )

    h_img, w_img = gray.shape

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        x = st.slider(
            "区域左上角 X",
            0,
            max(w_img - 10, 1),
            int(w_img * 0.25),
        )

    with c2:
        y = st.slider(
            "区域左上角 Y",
            0,
            max(h_img - 10, 1),
            int(h_img * 0.25),
        )

    with c3:
        roi_w = st.slider(
            "区域宽度",
            20,
            max(w_img - x, 20),
            min(160, max(w_img - x, 20)),
        )

    with c4:
        roi_h = st.slider(
            "区域高度",
            20,
            max(h_img - y, 20),
            min(160, max(h_img - y, 20)),
        )

    analysis = local_gradient_analysis(rgb, x, y, roi_w, roi_h)

    c1, c2 = st.columns([1.1, 1])

    with c1:
        st.image(
            analysis["annotated"],
            caption="局部区域与主梯度方向",
            use_container_width=True,
        )

    with c2:
        st.metric("局部主梯度方向", f"{analysis['main_angle']:.2f}°")
        st.metric("平均梯度强度", f"{analysis['main_mag']:.2f}")

        st.markdown(
            """
<div class="info-card">
    <b>计算方式：</b>
    <div class="small-note">
    对选中区域分别计算 Sobel X 与 Sobel Y 梯度，然后由 atan2(Gy, Gx) 得到每个像素的方向。
    页面中箭头表示该区域经过梯度强度加权后的主方向。
    </div>
</div>
""",
            unsafe_allow_html=True,
        )

    gfig = make_grid_figure(
        [
            analysis["roi"],
            normalize_to_uint8(np.abs(analysis["gx"])),
            normalize_to_uint8(np.abs(analysis["gy"])),
            analysis["mag_vis"],
            analysis["angle_vis"],
        ],
        [
            "ROI Gray",
            "Sobel X",
            "Sobel Y",
            "Gradient Magnitude",
            "Gradient Direction",
        ],
        cols=5,
        figsize=(14, 3.2),
        cmap="gray",
    )

    st.pyplot(gfig, use_container_width=True)

    hist_fig = plot_gradient_orientation(
        analysis["angle"],
        analysis["mag"],
    )

    st.pyplot(hist_fig, use_container_width=True)


# =========================
# Tab 3：频率域滤波
# =========================
with tab3:
    st.markdown(
        '<div class="section-title">基于傅里叶变换与反变换的频率域滤波</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        filter_type = st.selectbox(
            "频域滤波类型",
            ["理想低通", "理想高通", "理想带通", "高斯低通", "高斯高通"],
        )

    with c2:
        cutoff = st.slider(
            "截止频率 1",
            5,
            min(gray.shape) // 2,
            min(50, min(gray.shape) // 2),
        )

    with c3:
        cutoff2 = st.slider(
            "截止频率 2",
            5,
            min(gray.shape) // 2,
            min(120, min(gray.shape) // 2),
        )

    with c4:
        gaussian_sigma = st.slider(
            "高斯频域 sigma",
            5,
            160,
            35,
        )

    original_spectrum, mask_vis, filtered_spectrum, img_back = apply_frequency_filter(
        gray,
        filter_type=filter_type,
        cutoff=cutoff,
        cutoff2=cutoff2,
        gaussian_sigma=gaussian_sigma,
    )

    fig = make_grid_figure(
        [
            gray,
            original_spectrum,
            mask_vis,
            filtered_spectrum,
            img_back,
        ],
        [
            "Original Gray",
            "Original Spectrum",
            "Frequency Mask",
            "Filtered Spectrum",
            "Reconstructed Image",
        ],
        cols=5,
        figsize=(15, 3.4),
        cmap="gray",
    )

    st.pyplot(fig, use_container_width=True)

    st.markdown(
        """
<div class="info-card">
    <b>观察要点：</b>
    <div class="small-note">
    频谱中心区域通常对应低频信息，主要影响图像整体亮度与大轮廓；
    远离中心的区域通常对应高频信息，主要影响边缘、纹理和细节。
    低通滤波会让图像变平滑，高通滤波会突出边缘和细节。
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.download_button(
        label="下载频域滤波重建图像 PNG",
        data=image_to_bytes(img_back),
        file_name=f"{filter_type}_frequency_result.png",
        mime="image/png",
    )


# =========================
# Tab 4：旋转 / 平移 / 缩放频谱对比
# =========================
with tab4:
    st.markdown(
        '<div class="section-title">旋转 / 平移 / 缩放下的频谱变化比较</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        rotate_angle = st.slider(
            "旋转角度",
            -180,
            180,
            35,
        )

    with c2:
        tx = st.slider(
            "水平平移",
            -160,
            160,
            45,
        )

    with c3:
        ty = st.slider(
            "垂直平移",
            -160,
            160,
            30,
        )

    with c4:
        scale = st.slider(
            "缩放比例",
            0.30,
            1.80,
            0.75,
            step=0.05,
        )

    spectrum_fig = plot_spectrum_comparison(
        gray,
        rotate_angle=rotate_angle,
        tx=tx,
        ty=ty,
        scale=scale,
    )

    st.pyplot(spectrum_fig, use_container_width=True)

    st.markdown(
        """
<div class="info-card">
    <b>频谱变化规律：</b>
    <div class="small-note">
    图像旋转后，频谱也会出现对应旋转；
    图像平移主要改变相位，频谱幅值图的整体形态通常变化不明显；
    图像缩放会改变频率分布范围，空间域变大或变小会影响频域能量的集中程度。
    这些现象可以帮助理解图像结构与频率特征之间的关系。
    </div>
</div>
""",
        unsafe_allow_html=True,
    )


# =========================
# 页面底部
# =========================
st.markdown("---")
st.markdown(
    """
<div class="small-note">
    当前网页已覆盖作业要求：空间滤波器比较、局部梯度方向计算、频率域滤波、频谱绘制、
    旋转/平移/缩放频谱变化比较，以及网页交互与图片上传功能。
</div>
""",
    unsafe_allow_html=True,
)
