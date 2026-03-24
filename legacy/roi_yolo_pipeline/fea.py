import cv2
import numpy as np


class MedicalFeatureExpert:
    def __init__(self):
        # CLAHE 增强器 (用于增强纹理细节)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def get_roi_mask(self, img):
        """获取非黑区域的掩膜"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 5, 255, cv2.THRESH_BINARY)
        return mask

    # ================= 1. 改进版：炎症/红度分析 (针对 喉炎/血管瘤) =================
    def analyze_redness(self, img_roi):
        """
        计算'异常红色'区域占比。
        改进点：提高饱和度(S)阈值，过滤掉正常的粉色粘膜。
        """
        if img_roi is None or img_roi.size == 0: return 0.0

        hsv = cv2.cvtColor(img_roi, cv2.COLOR_BGR2HSV)
        mask_roi = self.get_roi_mask(img_roi)

        # H: 红色区间 (0-10, 170-180)
        # S: 饱和度 (关键！正常粘膜S通常<80，充血S通常>90)
        # V: 亮度 (太暗的地方不算)

        lower1 = np.array([0, 90, 50])  # S从40提到90，过滤粉色
        upper1 = np.array([10, 255, 255])
        lower2 = np.array([170, 90, 50])
        upper2 = np.array([180, 255, 255])

        mask1 = cv2.inRange(hsv, lower1, upper1)
        mask2 = cv2.inRange(hsv, lower2, upper2)
        mask_red = cv2.bitwise_or(mask1, mask2)

        # 只计算 ROI 内
        mask_final = cv2.bitwise_and(mask_red, mask_roi)

        total_pixels = cv2.countNonZero(mask_roi)
        red_pixels = cv2.countNonZero(mask_final)

        if total_pixels == 0: return 0.0
        return red_pixels / total_pixels

    # ================= 2. 改进版：纹理粗糙度 (针对 增生) =================
    def analyze_texture_roughness(self, img_roi):
        """
        计算纹理粗糙度。
        改进点：去除高光(反光)干扰，使用高斯模糊降噪。
        """
        if img_roi is None or img_roi.size == 0: return 0.0

        # 1. 提取亮度并做 CLAHE
        lab = cv2.cvtColor(img_roi, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        cl = self.clahe.apply(l)

        # 2. 去除高光干扰 (亮度>240的通常是反光点)
        _, mask_glare = cv2.threshold(l, 240, 255, cv2.THRESH_BINARY_INV)
        mask_roi = self.get_roi_mask(img_roi)
        # 有效区域 = ROI区域 - 高光区域
        mask_valid = cv2.bitwise_and(mask_roi, mask_glare)

        # 3. 高斯模糊 (去除传感器噪点，保留真正的组织纹理)
        cl_blurred = cv2.GaussianBlur(cl, (3, 3), 0)

        # 4. 拉普拉斯方差
        laplacian = cv2.Laplacian(cl_blurred, cv2.CV_64F)

        # 只计算有效区域的方差
        mean, std_dev = cv2.meanStdDev(laplacian, mask=mask_valid)

        # 归一化：之前的数值太大(1000+)，我们把它除以100，让它在 0-20 左右比较好调
        score = (std_dev[0][0] ** 2) / 100.0
        return score

    # ================= 3. 新增：白斑检测 (针对 Leuko) =================
    def analyze_whiteness(self, img_roi):
        """检测异常白色斑块"""
        if img_roi is None: return 0.0
        hsv = cv2.cvtColor(img_roi, cv2.COLOR_BGR2HSV)
        mask_roi = self.get_roi_mask(img_roi)

        # 白色特征：低饱和度(S<40)，高亮度(V>150)
        lower_white = np.array([0, 0, 150])
        upper_white = np.array([180, 40, 255])

        mask_white = cv2.inRange(hsv, lower_white, upper_white)
        mask_final = cv2.bitwise_and(mask_white, mask_roi)

        total = cv2.countNonZero(mask_roi)
        white = cv2.countNonZero(mask_final)
        return white / total if total > 0 else 0

    # ================= 4. 原版保留：HSV 紫色 (针对 血管瘤) =================
    def analyze_purple_hemangioma(self, img_roi):
        if img_roi is None or img_roi.size == 0: return 0.0
        hsv = cv2.cvtColor(img_roi, cv2.COLOR_BGR2HSV)
        mask_roi = self.get_roi_mask(img_roi)
        mask_purple = cv2.inRange(hsv, np.array([125, 50, 50]), np.array([155, 255, 255]))
        mask_final = cv2.bitwise_and(mask_purple, mask_roi)
        total = cv2.countNonZero(mask_roi)
        purple = cv2.countNonZero(mask_final)
        return purple / total if total > 0 else 0

    # ================= 5. 原版保留：位置加权 (针对 肉芽肿) =================
    def analyze_position(self, bbox, img_height):
        if bbox is None: return False, 0.0
        x1, y1, x2, y2 = bbox
        center_y = (y1 + y2) / 2
        normalized_y = center_y / img_height
        is_posterior = normalized_y > 0.6
        return is_posterior, normalized_y