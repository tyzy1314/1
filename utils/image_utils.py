"""图像处理工具模块"""
import cv2
import numpy as np
from typing import Tuple, Optional


def cv2_imread(file_path: str) -> Optional[np.ndarray]:
    """
    支持中文路径的图像读取
    
    Args:
        file_path: 图像文件路径
    
    Returns:
        图像数组，读取失败返回None
    """
    try:
        img_array = np.fromfile(file_path, dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        print(f"读取图像失败 {file_path}: {e}")
        return None


def cv2_imwrite(file_path: str, img: np.ndarray) -> bool:
    """
    支持中文路径的图像保存
    
    Args:
        file_path: 保存路径
        img: 图像数组
    
    Returns:
        是否保存成功
    """
    try:
        ext = file_path.split('.')[-1]
        success, encoded_img = cv2.imencode(f'.{ext}', img)
        if success:
            encoded_img.tofile(file_path)
            return True
        return False
    except Exception as e:
        print(f"保存图像失败 {file_path}: {e}")
        return False


def crop_roi(
    img: np.ndarray,
    mask: np.ndarray,
    padding: int = 10
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    根据掩膜裁剪ROI区域
    
    Args:
        img: 原始图像
        mask: 二值掩膜
        padding: 边界填充像素
    
    Returns:
        裁剪后的图像和边界框坐标 (x1, y1, x2, y2)
    """
    h, w = img.shape[:2]
    
    # 找到掩膜的边界
    ys, xs = np.where(mask > 0)
    
    if len(ys) == 0 or len(xs) == 0:
        return img, (0, 0, w, h)
    
    y1, y2 = min(ys), max(ys)
    x1, x2 = min(xs), max(xs)
    
    # 添加padding
    y1 = max(0, y1 - padding)
    y2 = min(h, y2 + padding)
    x1 = max(0, x1 - padding)
    x2 = min(w, x2 + padding)
    
    cropped = img[y1:y2, x1:x2]
    
    return cropped, (x1, y1, x2, y2)


def apply_mask(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    应用掩膜到图像（背景涂黑）
    
    Args:
        img: 原始图像
        mask: 二值掩膜
    
    Returns:
        应用掩膜后的图像
    """
    return cv2.bitwise_and(img, img, mask=mask)


def resize_with_aspect_ratio(
    img: np.ndarray,
    target_size: int = 224,
    interpolation: int = cv2.INTER_LINEAR
) -> np.ndarray:
    """
    保持宽高比的图像缩放
    
    Args:
        img: 输入图像
        target_size: 目标尺寸
        interpolation: 插值方法
    
    Returns:
        缩放后的图像
    """
    h, w = img.shape[:2]
    
    if h > w:
        new_h = target_size
        new_w = int(w * target_size / h)
    else:
        new_w = target_size
        new_h = int(h * target_size / w)
    
    resized = cv2.resize(img, (new_w, new_h), interpolation=interpolation)
    
    # 填充到正方形
    delta_w = target_size - new_w
    delta_h = target_size - new_h
    top, bottom = delta_h // 2, delta_h - (delta_h // 2)
    left, right = delta_w // 2, delta_w - (delta_w // 2)
    
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=[0, 0, 0]
    )
    
    return padded


def normalize_image(img: np.ndarray) -> np.ndarray:
    """
    图像归一化到[0, 1]
    
    Args:
        img: 输入图像
    
    Returns:
        归一化后的图像
    """
    return img.astype(np.float32) / 255.0
