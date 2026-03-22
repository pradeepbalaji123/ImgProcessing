import cv2
import numpy as np
import pywt
from skimage.feature import hog, graycomatrix, graycoprops
from sklearn.decomposition import PCA
from src.visualization import show_comparison
# =====================================================
# 1. SAMPLING & QUANTIZATION
# =====================================================
def downsample(image):
    result = cv2.pyrDown(image)
    show_comparison(image, result, "Downsampled")
    return result
def upsample_pyramid(image):
    down = cv2.pyrDown(image)
    up = cv2.pyrUp(down)
    # ensure size match
    up = cv2.resize(up, (image.shape[1], image.shape[0]))
    show_comparison(image, up, "Upsampled (Pyramid)")
    return up
def upsample_interpolation(image):
    h, w = image.shape[:2]
    up = cv2.resize(
        image,
        (w*2, h*2),
        interpolation=cv2.INTER_CUBIC
    )
    show_comparison(image, up, "Upsampled (Bicubic)")
    return up
def quantize(gray, levels=16):
    step = 256 // levels
    result = (gray // step) * step
    show_comparison(gray, result, f"Quantized ({levels} levels)")
    return result
# =====================================================
# 2. SPATIAL FILTERING
# =====================================================
def gaussian_filter(image):
    result = cv2.GaussianBlur(image, (5,5), 0)
    show_comparison(image, result, "Gaussian Filter")
    return result
def median_filter(image):
    result = cv2.medianBlur(image, 5)
    show_comparison(image, result, "Median Filter")
    return result
def laplacian_sharpen(image):
    lap = cv2.Laplacian(image, cv2.CV_64F)
    lap = cv2.convertScaleAbs(lap)
    result = cv2.addWeighted(image, 1.0, lap, 0.7, 0)
    show_comparison(image, result, "Laplacian Sharpen")
    return result
# =====================================================
# 3. FREQUENCY FILTERING
# =====================================================
def _fft(gray):
    f = np.fft.fft2(gray)
    return np.fft.fftshift(f)
def low_pass_filter(gray):
    fshift = _fft(gray)
    rows, cols = gray.shape
    mask = np.zeros((rows, cols))
    mask[rows//2-30:rows//2+30, cols//2-30:cols//2+30] = 1
    filtered = fshift * mask
    img_back = np.fft.ifft2(np.fft.ifftshift(filtered))
    result = np.abs(img_back)
    show_comparison(gray, result, "Low Pass FFT")
    return result
def high_pass_filter(gray):
    fshift = _fft(gray)
    rows, cols = gray.shape
    mask = np.ones((rows, cols))
    mask[rows//2-30:rows//2+30, cols//2-30:cols//2+30] = 0
    filtered = fshift * mask
    img_back = np.fft.ifft2(np.fft.ifftshift(filtered))
    result = np.abs(img_back)
    show_comparison(gray, result, "High Pass FFT")
    return result
def band_pass_filter(gray):
    fshift = _fft(gray)
    rows, cols = gray.shape
    mask = np.zeros((rows, cols))
    mask[rows//2-60:rows//2+60, cols//2-60:cols//2+60] = 1
    mask[rows//2-20:rows//2+20, cols//2-20:cols//2+20] = 0
    filtered = fshift * mask
    img_back = np.fft.ifft2(np.fft.ifftshift(filtered))
    result = np.abs(img_back)
    show_comparison(gray, result, "Band Pass FFT")
    return result
# =====================================================
# 4. MULTI RESOLUTION ANALYSIS
# =====================================================
def gaussian_pyramid(image):
    l1 = cv2.pyrDown(image)
    l2 = cv2.pyrDown(l1)
    show_comparison(image, l1, "Gaussian Pyramid L1")
    show_comparison(l1, l2, "Gaussian Pyramid L2")
    return [image, l1, l2]
def laplacian_pyramid(image):
    g1 = cv2.pyrDown(image)
    up = cv2.pyrUp(g1)
    up = cv2.resize(up, (image.shape[1], image.shape[0]))
    lap = cv2.subtract(image, up)
    show_comparison(image, lap, "Laplacian Pyramid")
    return lap
def wavelet_analysis(gray):
    coeffs = pywt.dwt2(gray, 'haar')
    cA, (cH, cV, cD) = coeffs
    show_comparison(gray, cA, "Wavelet Approximation")
    show_comparison(gray, cH, "Wavelet Horizontal")
    show_comparison(gray, cV, "Wavelet Vertical")
    show_comparison(gray, cD, "Wavelet Diagonal")
    return coeffs
# =====================================================
# 5. COMPRESSION
# =====================================================
def jpeg_compress(image, quality=30):
    param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, enc = cv2.imencode(".jpg", image, param)
    result = cv2.imdecode(enc, 1)
    show_comparison(image, result, f"JPEG Compression Q={quality}")
    return result
# =====================================================
# 6. SEGMENTATION
# =====================================================
def canny_edges(gray):
    result = cv2.Canny(gray, 100, 200)
    show_comparison(gray, result, "Canny Edge Segmentation")
    return result
def threshold_segmentation(gray):
    _, result = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    show_comparison(gray, result, "Threshold Segmentation")
    return result
# =====================================================
# 7. FEATURE EXTRACTION
# =====================================================
def extract_features(gray, color):
    # HOG
    hog_feat, _ = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8,8),
        cells_per_block=(2,2),
        visualize=True
    )
    # Color Histogram (3 channel)
    hist_b = cv2.calcHist([color],[0],None,[64],[0,256])
    hist_g = cv2.calcHist([color],[1],None,[64],[0,256])
    hist_r = cv2.calcHist([color],[2],None,[64],[0,256])
    color_feat = np.concatenate([hist_b, hist_g, hist_r]).flatten()
    # Texture
    glcm = graycomatrix(gray, [1], [0], 256, symmetric=True, normed=True)
    contrast = graycoprops(glcm,'contrast')[0,0]
    energy = graycoprops(glcm,'energy')[0,0]
    texture_feat = np.array([contrast, energy])
    return np.concatenate([hog_feat, color_feat, texture_feat])
# =====================================================
# 8. FEATURE REDUCTION (PCA)
# =====================================================
def apply_pca(features, n_components=50):
    pca = PCA(n_components=n_components)
    reduced = pca.fit_transform(features)
    print("Explained Variance:", np.sum(pca.explained_variance_ratio_))
    return reduced, pca