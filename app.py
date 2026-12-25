# -*- coding: utf-8 -*-
"""
像素工坊 Pixel Lab（Python 版）
數位影像處理期末作業：以 OpenCV + Streamlit 實作的影像處理小程式。

執行方式：
    本機：streamlit run app.py
    線上：部署到 Streamlit Community Cloud，點開網址即可操作。

九種功能（二值化 / Canny 邊緣偵測 / 高斯模糊 / 形態學 / 亮度對比 /
對比強化 / HSV 顏色偵測 / 自訂卷積核 / 輪廓偵測）皆為課程內容。
影像一律以 OpenCV 慣例的 BGR 格式處理，顯示時再轉 RGB。
"""

import cv2
import numpy as np


# ----------------------------------------------------------------------
# 核心處理函數：輸入 BGR 影像與參數，回傳處理後影像（BGR 或灰階）
# ----------------------------------------------------------------------

def func_binary(img, threshold):
    """二值化：先轉灰階，再用門檻值把像素切成純黑或純白。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, dst = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    return dst


def func_canny(img, low, high):
    """Canny 邊緣偵測：先高斯平滑去噪，再以雙門檻篩選邊緣。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.Canny(gray, low, high)


def func_blur(img, kernel_size):
    """高斯模糊：核心越大模糊越強，常用作去噪前處理。"""
    return cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)


def func_morph(img, mode, kernel_size):
    """形態學：侵蝕讓亮色區域縮小，膨脹讓亮色區域擴張。"""
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    if mode == "erode":
        return cv2.erode(img, kernel)
    return cv2.dilate(img, kernel)


def func_bright(img, alpha, beta):
    """亮度／對比：線性轉換 g = α·f + β。"""
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


def func_enhance(img, mode, gamma):
    """對比強化：直方圖等化攤平灰階分布；Gamma 用冪次曲線調中間調。"""
    if mode == "equalize":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.equalizeHist(gray)
    # 建立 Gamma 查表（LUT），逐像素查表轉換
    table = np.array(
        [min(255, round(255 * (i / 255) ** gamma)) for i in range(256)],
        dtype=np.uint8)
    return cv2.LUT(img, table)


def func_hsv(img, h_min, h_max):
    """HSV 顏色偵測：轉到 HSV 空間後以色相範圍圈出目標顏色。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower = np.array([min(h_min, h_max), 60, 60])
    upper = np.array([max(h_min, h_max), 255, 255])
    mask = cv2.inRange(hsv, lower, upper)
    return cv2.bitwise_and(img, img, mask=mask)


# 六種 3×3 卷積核：核的數值決定模糊、銳化或邊緣效果
KERNELS = {
    "sharpen":   np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32),
    "emboss":    np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], np.float32),
    "sobelX":    np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32),
    "sobelY":    np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], np.float32),
    "laplacian": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32),
    "edge":      np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]], np.float32),
}


def func_kernel(img, preset, strength):
    """自訂卷積核：filter2D 套用卷積，再依強度與原圖混合。"""
    filtered = cv2.filter2D(img, -1, KERNELS[preset])
    if strength >= 1.0:
        return filtered
    return cv2.addWeighted(img, 1 - strength, filtered, strength, 0)


def func_contour(img, threshold, min_area):
    """輪廓偵測：先用 Canny 抓邊緣，再以 findContours 沿邊緣描出
    各物體外框。threshold 為 Canny 低門檻（高門檻自動取兩倍）。
    回傳 (畫好輪廓的影像, 輪廓總數, 實際顯示數)。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, threshold, threshold * 2)
    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dst = img.copy()
    shown = 0
    for contour in contours:
        if cv2.contourArea(contour) >= min_area:
            cv2.drawContours(dst, [contour], -1, (45, 45, 255), 2)
            shown += 1
    return dst, len(contours), shown


def make_sample_image():
    """內建範例圖：用 OpenCV 繪圖指令畫一幅風景（天空、山、房子、樹）。"""
    img = np.zeros((420, 640, 3), np.uint8)
    # 天空漸層（BGR）
    for y in range(300):
        ratio = y / 300
        img[y, :] = (213 - int(60 * ratio), 123 + int(80 * ratio), 58 + int(120 * ratio))
    cv2.circle(img, (540, 80), 42, (61, 217, 255), -1)               # 太陽
    for x, y, r in [(120, 70, 46), (170, 60, 34), (330, 100, 38)]:   # 雲
        cv2.circle(img, (x, y), r, (255, 255, 255), -1)
    cv2.fillPoly(img, [np.array([[0, 300], [180, 150], [360, 300]])],
                 (153, 122, 91))                                     # 山
    cv2.fillPoly(img, [np.array([[240, 300], [430, 170], [640, 300]])],
                 (125, 97, 71))
    img[300:, :] = (92, 166, 88)                                     # 草地
    cv2.rectangle(img, (90, 320), (200, 400), (193, 227, 244), -1)   # 房子
    cv2.fillPoly(img, [np.array([[78, 322], [145, 272], [212, 322]])],
                 (43, 57, 192))                                      # 屋頂
    cv2.rectangle(img, (132, 356), (160, 400), (33, 74, 122), -1)    # 門
    cv2.rectangle(img, (102, 334), (124, 356), (138, 226, 255), -1)  # 窗
    cv2.rectangle(img, (168, 334), (190, 356), (138, 226, 255), -1)
    cv2.line(img, (480, 400), (480, 330), (33, 74, 122), 10)         # 樹幹
    cv2.circle(img, (480, 300), 52, (50, 125, 46), -1)               # 樹冠
    for x, y in [(452, 282), (505, 292), (478, 322), (520, 318)]:    # 蘋果
        cv2.circle(img, (x, y), 7, (60, 76, 231), -1)
    return img


# ----------------------------------------------------------------------
# Streamlit 介面
# ----------------------------------------------------------------------

# 功能清單：(顯示名稱, 原理說明)
FUNCTIONS = {
    "binary":  ("二值化（Threshold）",
                "先把彩色圖轉成灰階，再用門檻值把每個像素切成純黑或純白，"
                "是文件掃描、物件分割最基礎的一步。"),
    "canny":   ("Canny 邊緣偵測（Edge Detection）",
                "先平滑去噪，再計算梯度找出亮度變化劇烈的位置，"
                "最後用雙門檻篩掉弱邊緣。"),
    "blur":    ("高斯模糊（Gaussian Blur）",
                "用高斯權重把像素和周圍加權平均，核心越大模糊越強、"
                "雜訊越少，但細節也消失越多。"),
    "morph":   ("形態學運算（Morphology）",
                "侵蝕讓亮色區域縮小、細線消失；膨脹讓亮色區域擴張、"
                "斷裂線條接起來，常用於去雜點與修補形狀。"),
    "bright":  ("亮度／對比調整（Brightness & Contrast）",
                "每個像素套用 g = α·f + β：α 放大或縮小像素值差距，"
                "β 把整體往亮或往暗平移。"),
    "enhance": ("對比強化（Histogram Equalization / Gamma）",
                "直方圖等化把灰階分布攤平讓細節浮出來；Gamma 校正用"
                "冪次曲線調整中間調，γ<1 變亮、γ>1 變暗。"),
    "hsv":     ("HSV 顏色偵測（Color Detection）",
                "轉到 HSV 色彩空間後用色相範圍圈出目標顏色，"
                "顏色與亮度分開處理，比在 RGB 裡抓顏色穩定。"),
    "kernel":  ("自訂卷積核（Convolution Kernel）",
                "3×3 小矩陣在影像上滑動、對應相乘再相加得到新像素，"
                "核的數值決定銳化、浮雕或邊緣效果。"),
    "contour": ("輪廓偵測（Contour Detection）",
                "先用 Canny 抓出邊緣，再沿邊緣描出各物體的外框，"
                "最小面積可濾掉小雜點，只留下主要物體。"),
}


def to_rgb(img):
    """顯示用：BGR/灰階轉 RGB（Streamlit 顯示的是 RGB 順序）。"""
    if len(img.shape) == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main():
    import streamlit as st

    st.set_page_config(page_title="像素工坊 Pixel Lab", page_icon="🍎",
                       layout="wide")
    st.title("像素工坊 Pixel Lab")
    st.write("上傳一張圖，馬上玩九種影像處理功能，拉動滑桿即時看效果。")

    # ---- 影像來源 ----
    source = st.radio("影像來源", ["使用範例圖", "上傳圖片", "攝影機拍照"],
                      horizontal=True)
    img = None
    if source == "使用範例圖":
        img = make_sample_image()
    elif source == "上傳圖片":
        uploaded = st.file_uploader("選擇圖片檔（JPG / PNG）",
                                    type=["jpg", "jpeg", "png", "bmp"])
        if uploaded is not None:
            data = np.frombuffer(uploaded.read(), np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is None:
                st.error("圖片讀取失敗，檔案可能已損壞，請換一張試試。")
    else:
        shot = st.camera_input("拍一張照片")
        if shot is not None:
            data = np.frombuffer(shot.read(), np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if img is None:
        st.info("先選擇影像來源：上傳圖片、拍照，或使用範例圖。")
        return

    # 圖片太大先縮小，加快處理速度
    height, width = img.shape[:2]
    if max(height, width) > 900:
        scale = 900 / max(height, width)
        img = cv2.resize(img, (round(width * scale), round(height * scale)))

    # ---- 功能與參數 ----
    st.sidebar.header("影像處理功能")
    func_key = st.sidebar.radio(
        "選擇功能", list(FUNCTIONS.keys()),
        format_func=lambda k: FUNCTIONS[k][0])
    title, desc = FUNCTIONS[func_key]
    st.subheader(title)
    st.write(desc)

    note = ""
    if func_key == "binary":
        t = st.sidebar.slider("門檻值 Threshold", 0, 255, 127)
        result = func_binary(img, t)
    elif func_key == "canny":
        low = st.sidebar.slider("低門檻 Low Threshold", 0, 255, 50)
        high = st.sidebar.slider("高門檻 High Threshold", 0, 255, 150)
        result = func_canny(img, low, high)
    elif func_key == "blur":
        k = st.sidebar.slider("核心大小 Kernel Size", 1, 51, 15, step=2)
        result = func_blur(img, k)
    elif func_key == "morph":
        mode_label = st.sidebar.selectbox(
            "運算模式", ["侵蝕 Erosion", "膨脹 Dilation"])
        k = st.sidebar.slider("核心大小 Kernel Size", 1, 25, 5, step=2)
        result = func_morph(
            img, "erode" if mode_label.startswith("侵蝕") else "dilate", k)
    elif func_key == "bright":
        alpha = st.sidebar.slider("對比 α", 0.1, 3.0, 1.0, step=0.05)
        beta = st.sidebar.slider("亮度 β", -100, 100, 0)
        result = func_bright(img, alpha, beta)
    elif func_key == "enhance":
        mode_label = st.sidebar.selectbox(
            "強化方式", ["直方圖等化 EqualizeHist", "Gamma 校正"])
        gamma = st.sidebar.slider("Gamma γ（Gamma 模式用）",
                                  0.1, 3.0, 0.6, step=0.05)
        result = func_enhance(
            img, "equalize" if mode_label.startswith("直方圖") else "gamma",
            gamma)
    elif func_key == "hsv":
        h_min = st.sidebar.slider("色相下限 H Min（0–179）", 0, 179, 35)
        h_max = st.sidebar.slider("色相上限 H Max（0–179）", 0, 179, 85)
        result = func_hsv(img, h_min, h_max)
    elif func_key == "kernel":
        presets = {"銳化 Sharpen": "sharpen", "浮雕 Emboss": "emboss",
                   "Sobel X（垂直邊緣）": "sobelX",
                   "Sobel Y（水平邊緣）": "sobelY",
                   "Laplacian（全方向邊緣）": "laplacian",
                   "邊緣強化 Edge Enhance": "edge"}
        preset_label = st.sidebar.selectbox("卷積核種類", list(presets.keys()))
        preset = presets[preset_label]
        strength = st.sidebar.slider("套用強度（%）", 0, 100, 100, step=5)
        result = func_kernel(img, preset, strength / 100)
    else:  # contour
        t = st.sidebar.slider("邊緣門檻值 Canny Threshold", 0, 255, 50)
        min_area = st.sidebar.slider("最小輪廓面積（像素）", 0, 5000, 200,
                                     step=50)
        result, total, shown = func_contour(img, t, min_area)
        note = f"偵測到 {total} 個輪廓，顯示面積 ≥ {min_area} 的 {shown} 個。"

    if note:
        st.success(note)

    # ---- 處理前／後對照與下載 ----
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**處理前**")
        st.image(to_rgb(img), use_container_width=True)
    with col2:
        st.markdown("**處理後**")
        st.image(to_rgb(result), use_container_width=True)

    ok, png = cv2.imencode(".png", result)
    if ok:
        st.download_button("⬇️ 下載處理結果（PNG）", png.tobytes(),
                           file_name=f"pixel-lab-{func_key}.png",
                           mime="image/png")

    st.caption("數位影像處理期末作業｜OpenCV + Streamlit，"
               "操作方式：選影像來源 → 選功能 → 拉滑桿 → 下載結果。")


if __name__ == "__main__":
    main()
