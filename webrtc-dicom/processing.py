import numpy as np
import cv2 as cv
from skimage import exposure, filters, morphology, segmentation as skseg, measure, feature
from skimage.filters import unsharp_mask


def apply_filter(img_gray: np.ndarray, name: str, params: dict) -> np.ndarray:
    if name == 'gaussian':
        k = int(params.get('ksize', 5)) | 1
        sigma = float(params.get('sigma', 1.0))
        return cv.GaussianBlur(img_gray, (k, k), sigma)
    if name == 'median':
        k = int(params.get('ksize', 5)) | 1
        return cv.medianBlur(img_gray, k)
    if name == 'bilateral':
        d = int(params.get('d', 7))
        sigmaColor = float(params.get('sigmaColor', 75))
        sigmaSpace = float(params.get('sigmaSpace', 75))
        return cv.bilateralFilter(img_gray, d, sigmaColor, sigmaSpace)
    if name == 'clahe':
        clip = float(params.get('clipLimit', 2.0))
        tile = int(params.get('tileGrid', 8))
        clahe = cv.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
        return clahe.apply(img_gray)
    if name == 'unsharp':
        amount = float(params.get('amount', 1.0))
        radius = float(params.get('radius', 1.0))
        res = (unsharp_mask(img_gray/255.0, radius=radius, amount=amount) * 255).astype(np.uint8)
        return res
    if name == 'sobel':
        sx = filters.sobel(img_gray.astype(float)/255.0)
        return (sx * 255).astype(np.uint8)
    return img_gray


def region_growing(img_gray: np.ndarray, seed_xy: tuple[int,int], tolerance: int = 10) -> np.ndarray:
    h, w = img_gray.shape
    mask = np.zeros((h+2, w+2), np.uint8)
    seed = (int(seed_xy[1]), int(seed_xy[0])) 
    lo = int(tolerance)
    hi = int(tolerance)
    _, _, _, rect = cv.floodFill(img_gray.copy(), mask, seed, 255, loDiff=lo, upDiff=hi, flags=cv.FLOODFILL_MASK_ONLY)
    region = mask[1:-1,1:-1]
    return (region > 0).astype(np.uint8) * 255


def watershed_segmentation(img_gray: np.ndarray, markers: int = 2) -> np.ndarray:
    grad = filters.sobel(img_gray.astype(float))
    thresh = filters.threshold_otsu(img_gray)
    foreground = img_gray > thresh
    distance = morphology.distance_transform_edt(foreground)
    coords = feature.peak_local_max(distance, num_peaks=markers, labels=foreground, exclude_border=False)
    mk = np.zeros_like(img_gray, dtype=int)
    for i,(y,x) in enumerate(coords, start=1):
        mk[y,x] = i
    labels = skseg.watershed(grad, markers=mk, mask=foreground)
    if labels.max() == 0:
        return np.zeros_like(img_gray)
    largest = 1 + np.argmax([(labels==i).sum() for i in range(1, labels.max()+1)])
    return ((labels == largest).astype(np.uint8) * 255)


def active_contours(img_gray: np.ndarray, init='circle', iters: int = 200) -> np.ndarray:
    from skimage.segmentation import active_contour
    from skimage import util
    img = util.img_as_float(img_gray)
    s = np.linspace(0, 2*np.pi, 200)
    h, w = img.shape
    cy, cx = h/2, w/2
    r = min(h, w) * 0.3
    x = cx + r*np.cos(s)
    y = cy + r*np.sin(s)
    init_snake = np.array([x, y]).T
    snake = active_contour(filters.gaussian(img, 1), init_snake, alpha=0.015, beta=10, gamma=0.001, max_iterations=iters)
    mask = np.zeros_like(img_gray, dtype=np.uint8)   
    cv.fillPoly(mask, [snake.astype(np.int32)], 1)
    return (mask*255).astype(np.uint8)


def overlay_mask(img_gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    color = cv.cvtColor(img_gray, cv.COLOR_GRAY2BGR)
    rgba = color.copy()
    rgba[mask>0] = (0, 255, 0)
    out = cv.addWeighted(color, 0.7, rgba, 0.3, 0)
    return out
