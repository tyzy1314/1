"""医学特征专家模块 - 重构版"""
import cv2
import numpy as np
from typing import Tuple, Dict, Any
from utils.config import get_config


class MedicalFeatureExpert:
    """医学特征分析专家"""
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        初始化特征专家
        
        Args:
            config_path: 配置文件路径
        """
        self.config = get_config(config_path)
        self.feat_config = self.config.get('feature_expert', {})
        
        # CLAHE增强器
        clahe_config = self.feat_config.get('texture', {})
        clip_limit = clahe_config.get('clahe_clip_limit', 2.0)
        tile_size = tuple(clahe_config.get('clahe_tile_size', [8, 8]))
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    
    def get_roi_mask(self, img: np.ndarray) -> np.ndarray:
        """
        获取非黑区域的掩膜
        
        Args:
            img: 输入图像
        
        Returns:
            二值掩膜
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 5, 255, cv2.THRESH_BINARY)
        return mask
    
    def analyze_redness(self, img_roi: np.ndarray) -> float:
        """
        分析异常红色区域占比（炎症/充血）
        
        Args:
            img_roi: ROI图像
        
        Returns:
            红度分数 [0, 1]
        """
        if img_roi is None or img_roi.size == 0:
            return 0.0
        
        hsv = cv2.cvtColor(img_roi, cv2.COLOR_BGR2HSV)
        mask_roi = self.get_roi_mask(img_roi)
        
        # 从配置读取HSV阈值
        red_config = self.feat_config.get('redness', {})
        h_range_1 = red_config.get('h_range_1', [0, 10])
        h_range_2 = red_config.get('h_range_2', [170, 180])
        s_min = red_config.get('s_min', 90)
        v_min = red_config.get('v_min', 50)
        
        # 红色区间1
        lower1 = np.array([h_range_1[0], s_min, v_min])
        upper1 = np.array([h_range_1[1], 255, 255])
        mask1 = cv2.inRange(hsv, lower1, upper1)
        
        # 红色区间2
        lower2 = np.array([h_range_2[0], s_min, v_min])
        upper2 = np.array([h_range_2[1], 255, 255])
        mask2 = cv2.inRange(hsv, lower2, upper2)
        
        # 合并掩膜
        mask_red = cv2.bitwise_or(mask1, mask2)
        mask_final = cv2.bitwise_and(mask_red, mask_roi)
        
        total_pixels = cv2.countNonZero(mask_roi)
        red_pixels = cv2.countNonZero(mask_final)
        
        if total_pixels == 0:
            return 0.0
        
        return red_pixels / total_pixels
    
    def analyze_texture_roughness(self, img_roi: np.ndarray) -> float:
        """
        分析纹理粗糙度（增生）
        
        Args:
            img_roi: ROI图像
        
        Returns:
            粗糙度分数
        """
        if img_roi is None or img_roi.size == 0:
            return 0.0
        
        texture_config = self.feat_config.get('texture', {})
        glare_thresh = texture_config.get('glare_threshold', 240)
        gaussian_kernel = tuple(texture_config.get('gaussian_kernel', [3, 3]))
        roughness_scale = texture_config.get('roughness_scale', 100.0)
        
        # 提取亮度通道并增强
        lab = cv2.cvtColor(img_roi, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        cl = self.clahe.apply(l)
        
        # 去除高光干扰
        _, mask_glare = cv2.threshold(l, glare_thresh, 255, cv2.THRESH_BINARY_INV)
        mask_roi = self.get_roi_mask(img_roi)
        mask_valid = cv2.bitwise_and(mask_roi, mask_glare)
        
        # 高斯模糊降噪
        cl_blurred = cv2.GaussianBlur(cl, gaussian_kernel, 0)
        
        # 拉普拉斯方差
        laplacian = cv2.Laplacian(cl_blurred, cv2.CV_64F)
        mean, std_dev = cv2.meanStdDev(laplacian, mask=mask_valid)
        
        # 归一化
        score = (std_dev[0][0] ** 2) / roughness_scale
        return score
    
    def analyze_whiteness(self, img_roi: np.ndarray) -> float:
        """
        检测异常白色斑块（白斑）
        
        Args:
            img_roi: ROI图像
        
        Returns:
            白度分数 [0, 1]
        """
        if img_roi is None or img_roi.size == 0:
            return 0.0
        
        hsv = cv2.cvtColor(img_roi, cv2.COLOR_BGR2HSV)
        mask_roi = self.get_roi_mask(img_roi)
        
        # 从配置读取阈值
        white_config = self.feat_config.get('whiteness', {})
        s_max = white_config.get('s_max', 40)
        v_min = white_config.get('v_min', 150)
        
        # 白色特征：低饱和度，高亮度
        lower_white = np.array([0, 0, v_min])
        upper_white = np.array([180, s_max, 255])
        
        mask_white = cv2.inRange(hsv, lower_white, upper_white)
        mask_final = cv2.bitwise_and(mask_white, mask_roi)
        
        total = cv2.countNonZero(mask_roi)
        white = cv2.countNonZero(mask_final)
        
        return white / total if total > 0 else 0.0
    
    def analyze_purple_hemangioma(self, img_roi: np.ndarray) -> float:
        """
        检测紫色区域（血管瘤）
        
        Args:
            img_roi: ROI图像
        
        Returns:
            紫色占比 [0, 1]
        """
        if img_roi is None or img_roi.size == 0:
            return 0.0
        
        hsv = cv2.cvtColor(img_roi, cv2.COLOR_BGR2HSV)
        mask_roi = self.get_roi_mask(img_roi)
        
        # 从配置读取阈值
        purple_config = self.feat_config.get('purple', {})
        h_range = purple_config.get('h_range', [125, 155])
        s_min = purple_config.get('s_min', 50)
        v_min = purple_config.get('v_min', 50)
        
        lower_purple = np.array([h_range[0], s_min, v_min])
        upper_purple = np.array([h_range[1], 255, 255])
        
        mask_purple = cv2.inRange(hsv, lower_purple, upper_purple)
        mask_final = cv2.bitwise_and(mask_purple, mask_roi)
        
        total = cv2.countNonZero(mask_roi)
        purple = cv2.countNonZero(mask_final)
        
        return purple / total if total > 0 else 0.0
    
    def analyze_position(
        self,
        bbox: np.ndarray,
        img_height: int
    ) -> Tuple[bool, float]:
        """
        分析病灶位置（肉芽肿倾向于后部）
        
        Args:
            bbox: 边界框 [x1, y1, x2, y2]
            img_height: 图像高度
        
        Returns:
            (是否靠后, 归一化Y坐标)
        """
        if bbox is None:
            return False, 0.0
        
        x1, y1, x2, y2 = bbox
        center_y = (y1 + y2) / 2
        normalized_y = center_y / img_height
        
        # 从配置读取阈值
        posterior_thresh = self.config.get('thresholds.position_posterior', 0.6)
        is_posterior = normalized_y > posterior_thresh
        
        return is_posterior, normalized_y
    
    def extract_all_features(
        self,
        img_roi: np.ndarray,
        bbox: np.ndarray = None,
        img_height: int = None
    ) -> Dict[str, Any]:
        """
        提取所有特征
        
        Args:
            img_roi: ROI图像
            bbox: 边界框（可选）
            img_height: 图像高度（可选）
        
        Returns:
            特征字典
        """
        features = {
            'redness': self.analyze_redness(img_roi),
            'roughness': self.analyze_texture_roughness(img_roi),
            'whiteness': self.analyze_whiteness(img_roi),
            'purple': self.analyze_purple_hemangioma(img_roi)
        }
        
        if bbox is not None and img_height is not None:
            is_posterior, pos_y = self.analyze_position(bbox, img_height)
            features['is_posterior'] = is_posterior
            features['position_y'] = pos_y
        
        return features
