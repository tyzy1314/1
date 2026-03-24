"""推理系统模块 - 重构版"""
import os
import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO
from typing import Dict, Any, Tuple, Optional, List
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import textwrap

from core.models import MedCLIPAdapter
from legacy.roi_yolo_pipeline.core.rag_system import RAGSystem
from core.feature_expert import MedicalFeatureExpert
from utils.config import get_config
from utils.logger import get_logger
from utils.image_utils import cv2_imread, cv2_imwrite


class HyperVocalSystem:
    """Hyper-Vocal 声带病变诊断系统"""
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        初始化诊断系统
        
        Args:
            config_path: 配置文件路径
        """
        self.config = get_config(config_path)
        self.logger = get_logger()
        
        self.logger.section("初始化 Hyper-Vocal 诊断系统")
        
        # 设备配置
        device_name = self.config.get('model.device', 'cuda')
        self.device = torch.device(
            device_name if torch.cuda.is_available() and device_name == 'cuda' else 'cpu'
        )
        self.logger.info(f"使用设备: {self.device}")
        
        # 加载模型
        self._load_models()
        
        # 初始化特征专家
        self.logger.info("初始化特征专家系统...")
        self.expert = MedicalFeatureExpert(config_path)
        
        # 图像预处理
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.481, 0.457, 0.408), (0.268, 0.261, 0.275))
        ])
        
        # 可视化配置
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False
        
        self.logger.info("✅ Hyper-Vocal 系统就绪！\n")
    
    def _load_models(self):
        """加载所有模型"""
        paths = self.config.paths
        
        # Model A: 解剖定位
        self.logger.info("加载 Model A (解剖定位)...")
        model_a_path = paths.get('model_a')
        if not os.path.exists(model_a_path):
            raise FileNotFoundError(f"Model A 不存在: {model_a_path}")
        self.model_a = YOLO(model_a_path)
        
        # Model B: 病灶检测
        self.logger.info("加载 Model B (病灶检测)...")
        model_b_path = paths.get('model_b')
        if not os.path.exists(model_b_path):
            raise FileNotFoundError(f"Model B 不存在: {model_b_path}")
        self.model_b = YOLO(model_b_path)
        
        # RAG系统
        self.logger.info("加载 RAG 知识库...")
        rag_db_path = paths.get('rag_database')
        top_k = self.config.get('thresholds.rag_top_k', 5)
        self.rag_system = RAGSystem(rag_db_path, top_k=top_k)
        
        # Model C: 认知适配器
        self.logger.info("加载 Model C (认知适配器)...")
        model_c_path = paths.get('model_c')
        if not os.path.exists(model_c_path):
            raise FileNotFoundError(f"Model C 不存在: {model_c_path}")
        
        num_classes = len(self.rag_system.classes)
        model_name = self.config.get('model.clip_model_name')
        self.model_c = MedCLIPAdapter(
            num_classes,
            model_name=model_name,
            clip_local_path=self.config.get('model.clip_local_path'),
            clip_prefer_local=self.config.get('model.clip_prefer_local', False),
            clip_local_files_only=self.config.get('model.clip_local_files_only', False),
            clip_use_safetensors=self.config.get('model.clip_use_safetensors', True),
            clip_cache_dir=self.config.get('model.clip_cache_dir')
        ).to(self.device)
        
        state_dict = torch.load(model_c_path, map_location=self.device)
        self.model_c.load_state_dict(state_dict, strict=False)
        self.model_c.eval()
    
    def _stage1_anatomy_extraction(
        self,
        img_arr: np.ndarray
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        阶段1: 解剖定位与ROI提取
        
        Args:
            img_arr: 原始图像
        
        Returns:
            (ROI图像, 掩膜)
        """
        self.logger.info("阶段1: 解剖定位...")
        
        seg_conf = self.config.get('thresholds.segmentation_conf', 0.25)
        res_a = self.model_a.predict(
            img_arr,
            conf=seg_conf,
            verbose=False,
            retina_masks=True
        )[0]
        
        if res_a.masks is None:
            self.logger.warning("未检测到声带，使用原图")
            return img_arr, None
        
        h, w = img_arr.shape[:2]
        combined_mask = np.zeros((h, w), dtype=np.float32)
        
        for m in res_a.masks.data.cpu().numpy():
            m_resized = cv2.resize(m, (w, h))
            combined_mask = np.maximum(combined_mask, m_resized)
        
        binary_mask = (combined_mask > 0.5).astype(np.uint8)
        roi_img = cv2.bitwise_and(img_arr, img_arr, mask=binary_mask)
        
        # 裁剪黑边
        ys, xs = np.where(binary_mask > 0)
        if len(ys) > 0:
            padding = 10
            y1, y2 = max(0, min(ys) - padding), min(h, max(ys) + padding)
            x1, x2 = max(0, min(xs) - padding), min(w, max(xs) + padding)
            roi_img = roi_img[y1:y2, x1:x2]
        
        self.logger.info(f"✓ ROI提取完成，尺寸: {roi_img.shape[:2]}")
        return roi_img, binary_mask

    def _compute_mask_bbox(
        self,
        mask: Optional[np.ndarray],
        padding: int = 10
    ) -> Optional[Tuple[int, int, int, int]]:
        """根据分割掩膜计算ROI边界框。"""
        if mask is None:
            return None

        ys, xs = np.where(mask > 0)
        if len(ys) == 0 or len(xs) == 0:
            return None

        h, w = mask.shape[:2]
        y1 = max(0, int(np.min(ys)) - padding)
        y2 = min(h, int(np.max(ys)) + padding)
        x1 = max(0, int(np.min(xs)) - padding)
        x2 = min(w, int(np.max(xs)) + padding)
        return (x1, y1, x2, y2)

    def _serialize_detection_box(
        self,
        box: Any,
        class_names: Dict[int, str]
    ) -> Dict[str, Any]:
        """将YOLO检测框序列化为可记录/可视化的字典。"""
        confidence = float(box.conf.item() if hasattr(box.conf, 'item') else box.conf)
        class_id = int(box.cls.item() if hasattr(box.cls, 'item') else box.cls)
        coords = box.xyxy[0].cpu().numpy().astype(np.float32).tolist()
        return {
            'class': class_names[class_id],
            'confidence': confidence,
            'box': [float(v) for v in coords]
        }
    
    def _stage2_lesion_detection(
        self,
        img_arr: np.ndarray,
        input_source: str = 'full_image'
    ) -> Tuple[str, float, Optional[np.ndarray], Dict[str, Any]]:
        """
        阶段2: 病灶检测
        
        Args:
            img_arr: 原始图像
        
        Returns:
            (检测类别, 置信度, 边界框)
        """
        self.logger.info("阶段2: 病灶检测...")
        
        det_conf_threshold = float(self.config.get('thresholds.detection_conf', 0.15))
        res_b = self.model_b.predict(img_arr, conf=0.001, verbose=False)[0]

        raw_boxes = [self._serialize_detection_box(box, res_b.names) for box in res_b.boxes]
        raw_box_count = len(raw_boxes)
        raw_top_confidence = max(
            (box['confidence'] for box in raw_boxes),
            default=0.0
        )
        filtered_boxes = [
            box for box in raw_boxes
            if box['confidence'] >= det_conf_threshold
        ]
        filtered_boxes.sort(key=lambda item: item['confidence'], reverse=True)

        detection_debug = {
            'input_source': input_source,
            'raw_box_count': raw_box_count,
            'raw_top_confidence': float(raw_top_confidence),
            'filtered_box_count': len(filtered_boxes),
            'conf_threshold': det_conf_threshold,
            'filtered_boxes': filtered_boxes
        }

        if not filtered_boxes:
            if raw_box_count == 0:
                self.logger.info("未检测到病灶")
            else:
                self.logger.info(
                    "未检测到高于阈值的病灶候选 "
                    f"(原始候选: {raw_box_count}, Top置信度: {raw_top_confidence:.3f}, "
                    f"阈值: {det_conf_threshold:.3f})"
                )
            return "None", 0.0, None, detection_debug

        best_box = filtered_boxes[0]
        det_cls = best_box['class']
        det_conf = float(best_box['confidence'])
        det_box = np.array(best_box['box'], dtype=np.float32)
        
        self.logger.info(f"✓ 检测结果: {det_cls} (置信度: {det_conf:.3f})")
        return det_cls, det_conf, det_box, detection_debug

    def _draw_detection_boxes(
        self,
        img_arr: np.ndarray,
        boxes: List[Dict[str, Any]]
    ) -> np.ndarray:
        """绘制检测框及置信度。"""
        canvas = img_arr.copy()
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = [int(round(v)) for v in box['box']]
            color = (0, 255, 0) if i == 0 else (0, 200, 255)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = f"{box['class']} {box['confidence']:.2f}"
            cv2.putText(
                canvas, label, (x1, max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA
            )
        return canvas

    def _make_segmentation_overlay(
        self,
        orig_img: np.ndarray,
        mask: Optional[np.ndarray],
        roi_bbox: Optional[Tuple[int, int, int, int]]
    ) -> np.ndarray:
        """生成分割可视化图。"""
        overlay = orig_img.copy()
        if mask is None:
            cv2.putText(
                overlay, "ROI fallback (no mask)", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA
            )
            return overlay

        green = np.zeros_like(orig_img)
        green[:, :] = (0, 180, 0)
        mask_bool = mask.astype(bool)
        overlay[mask_bool] = cv2.addWeighted(
            orig_img[mask_bool], 0.45, green[mask_bool], 0.55, 0
        )

        if roi_bbox is not None:
            x1, y1, x2, y2 = roi_bbox
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 0), 2)
        return overlay

    def _generate_heuristic_detection_crops(
        self,
        img_arr: np.ndarray
    ) -> List[Tuple[str, np.ndarray]]:
        """生成基于原图的启发式检测裁剪。"""
        h, w = img_arr.shape[:2]
        crop_specs = [
            (
                'heuristic_center_crop',
                (
                    int(0.15 * w), int(0.18 * h),
                    int(0.85 * w), int(0.92 * h)
                )
            ),
            (
                'heuristic_upper_middle_crop',
                (
                    int(0.10 * w), int(0.05 * h),
                    int(0.90 * w), int(0.72 * h)
                )
            )
        ]

        crops = []
        for name, (x1, y1, x2, y2) in crop_specs:
            crop = img_arr[y1:y2, x1:x2]
            if crop.size > 0:
                crops.append((name, crop))
        return crops

    def _save_evaluation_debug_view(
        self,
        orig_img: np.ndarray,
        roi_img: np.ndarray,
        mask: Optional[np.ndarray],
        roi_bbox: Optional[Tuple[int, int, int, int]],
        result: Dict[str, Any],
        img_path: str,
        output_dir: str,
        true_label: Optional[str] = None,
        detection_source_images: Optional[Dict[str, np.ndarray]] = None
    ):
        """保存评估用调试图。"""
        os.makedirs(output_dir, exist_ok=True)

        runtime = result.get('runtime', {})
        debug = result.get('debug', {})
        selected_det = debug.get('selected_lesion_detection_debug', {})
        attempts = debug.get('lesion_detection_attempts', [])
        detection_source_images = detection_source_images or {}

        detector_source = selected_det.get('input_source', 'full_image')
        detector_img = detection_source_images.get(detector_source, orig_img)
        detector_boxes = selected_det.get('filtered_boxes', [])
        detector_vis = self._draw_detection_boxes(detector_img, detector_boxes)
        seg_vis = self._make_segmentation_overlay(orig_img, mask, roi_bbox)

        fig = plt.figure(figsize=(16, 10))
        axes = fig.subplots(2, 2)

        title_parts = [os.path.basename(img_path)]
        if true_label is not None:
            title_parts.append(f"true={true_label}")
        title_parts.append(f"pred={result['diagnosis']}")
        title_parts.append(f"route={runtime.get('decision_route', 'unknown')}")
        fig.suptitle(" | ".join(title_parts), fontsize=13, weight='bold')

        axes[0, 0].imshow(cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title("Original Image")
        axes[0, 0].axis('off')

        axes[0, 1].imshow(cv2.cvtColor(seg_vis, cv2.COLOR_BGR2RGB))
        axes[0, 1].set_title(
            "Segmentation / ROI"
            + (" (fallback)" if runtime.get('roi_fallback_used') else "")
        )
        axes[0, 1].axis('off')

        axes[1, 0].imshow(cv2.cvtColor(roi_img, cv2.COLOR_BGR2RGB))
        roi_title = "ROI Crop Used"
        if runtime.get('roi_fallback_used'):
            roi_title += " (original image)"
        axes[1, 0].set_title(roi_title)
        axes[1, 0].axis('off')

        axes[1, 1].imshow(cv2.cvtColor(detector_vis, cv2.COLOR_BGR2RGB))
        axes[1, 1].set_title(f"Lesion Detection: {detector_source}")
        axes[1, 1].axis('off')

        attempts_summary = []
        for attempt in attempts:
            attempts_summary.append(
                f"{attempt.get('input_source')}: raw={attempt.get('raw_box_count', 0)}, "
                f"top={attempt.get('raw_top_confidence', 0.0):.3f}, "
                f"filtered={attempt.get('filtered_box_count', 0)}"
            )

        debug_text = (
            f"Final: {result['diagnosis']}\n"
            f"Reason: {result['reason']}\n"
            f"Detector threshold: {selected_det.get('conf_threshold', 0.0):.3f}\n"
            f"Detected: {runtime.get('detection_found', False)} "
            f"via {runtime.get('lesion_detection_pass', 'none')}\n"
            f"Attempts:\n" + "\n".join(attempts_summary)
        )
        axes[1, 1].text(
            0.01, -0.18, debug_text,
            transform=axes[1, 1].transAxes,
            fontsize=9, va='top'
        )

        plt.tight_layout()
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        save_path = os.path.join(output_dir, f"{base_name}_eval_debug.jpg")
        plt.savefig(save_path, dpi=self.config.get('visualization.dpi', 150), bbox_inches='tight')
        plt.close(fig)
        self.logger.info(f"🧪 评估调试图已保存: {save_path}")
    
    def _stage3_cognitive_reasoning(
        self,
        roi_img: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str, float]:
        """
        阶段3: 认知推理
        
        Args:
            roi_img: ROI图像
        
        Returns:
            (模型概率, RAG概率, 特征向量, RAG Top1类别, RAG最高相似度)
        """
        self.logger.info("阶段3: 认知推理...")

        probs_model, feat_norm = self._run_classifier_forward(roi_img)

        # RAG检索
        probs_rag, rag_top1, rag_max_sim = self.rag_system.compute_rag_probs(feat_norm)
        
        self.logger.info(f"✓ RAG Top1: {rag_top1} (相似度: {rag_max_sim:.3f})")
        
        return probs_model, probs_rag, feat_norm, rag_top1, rag_max_sim

    def _run_classifier_forward(
        self,
        img_arr: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """运行分类器前向推理并返回概率与归一化特征。"""
        img_pil = Image.fromarray(cv2.cvtColor(img_arr, cv2.COLOR_BGR2RGB))
        input_tensor = self.transform(img_pil).unsqueeze(0).to(self.device)

        with torch.no_grad():
            feat, logits = self.model_c(input_tensor)
            feat_norm = feat / feat.norm(p=2, dim=1, keepdim=True)
            probs_model = torch.softmax(logits, dim=1).cpu().numpy()[0]

        return probs_model, feat_norm.cpu().numpy()

    def _build_classifier_topk(
        self,
        probs_model: np.ndarray,
        top_k: int = 3
    ) -> List[Dict[str, Any]]:
        """生成分类器Top-K预测列表。"""
        class_names = self.rag_system.classes
        top_indices = np.argsort(probs_model)[::-1][:top_k]
        return [
            {
                'class': class_names[int(idx)],
                'confidence': float(probs_model[int(idx)])
            }
            for idx in top_indices
        ]

    def _run_lesion_detection_pipeline(
        self,
        img_arr: np.ndarray,
        roi_img: np.ndarray,
        mask: Optional[np.ndarray]
    ) -> Tuple[
        str,
        float,
        Optional[np.ndarray],
        int,
        str,
        bool,
        List[Dict[str, Any]],
        Dict[str, Any],
        Dict[str, np.ndarray]
    ]:
        """运行病灶检测主流程与所有回退路径。"""
        det_cls, det_conf, det_box, det_debug = self._stage2_lesion_detection(
            img_arr, input_source='full_image'
        )
        lesion_detection_pass = 'full_image' if det_box is not None else 'none'
        lesion_detected_second_pass = False
        det_img_height = img_arr.shape[0]
        lesion_detection_attempts = [det_debug]
        selected_detection_debug = det_debug
        detection_source_images = {
            'full_image': img_arr,
            'roi_second_pass': roi_img
        }

        if det_box is None and mask is not None and roi_img is not None and roi_img.size > 0:
            self.logger.info("全图未检测到病灶，尝试ROI二次检测...")
            roi_det_cls, roi_det_conf, roi_det_box, roi_det_debug = self._stage2_lesion_detection(
                roi_img, input_source='roi_second_pass'
            )
            lesion_detection_attempts.append(roi_det_debug)
            selected_detection_debug = roi_det_debug
            if roi_det_box is not None:
                det_cls, det_conf, det_box = roi_det_cls, roi_det_conf, roi_det_box
                lesion_detection_pass = 'roi_second_pass'
                lesion_detected_second_pass = True
                det_img_height = roi_img.shape[0]
                self.logger.info(
                    f"✓ ROI二次检测命中: {det_cls} (置信度: {det_conf:.3f})"
                )
            else:
                self.logger.info("ROI二次检测仍未检测到病灶")

        if det_box is None:
            for crop_name, crop_img in self._generate_heuristic_detection_crops(img_arr):
                detection_source_images[crop_name] = crop_img
                self.logger.info(f"尝试启发式检测裁剪: {crop_name}...")
                crop_det_cls, crop_det_conf, crop_det_box, crop_det_debug = self._stage2_lesion_detection(
                    crop_img, input_source=crop_name
                )
                lesion_detection_attempts.append(crop_det_debug)
                selected_detection_debug = crop_det_debug
                if crop_det_box is not None:
                    det_cls, det_conf, det_box = crop_det_cls, crop_det_conf, crop_det_box
                    lesion_detection_pass = crop_name
                    lesion_detected_second_pass = True
                    det_img_height = crop_img.shape[0]
                    self.logger.info(
                        f"✓ 启发式裁剪检测命中: {det_cls} (来源: {crop_name}, 置信度: {det_conf:.3f})"
                    )
                    break

        return (
            det_cls,
            det_conf,
            det_box,
            det_img_height,
            lesion_detection_pass,
            lesion_detected_second_pass,
            lesion_detection_attempts,
            selected_detection_debug,
            detection_source_images
        )
    
    def _stage4_feature_analysis(
        self,
        roi_img: np.ndarray,
        det_box: Optional[np.ndarray],
        img_height: int
    ) -> Dict[str, Any]:
        """
        阶段4: 特征专家分析
        
        Args:
            roi_img: ROI图像
            det_box: 检测框
            img_height: 原图高度
        
        Returns:
            特征字典
        """
        self.logger.info("阶段4: 特征专家分析...")
        
        features = self.expert.extract_all_features(roi_img, det_box, img_height)
        
        self.logger.info(
            f"✓ 特征: 红度={features['redness']:.2f}, "
            f"粗糙度={features['roughness']:.1f}, "
            f"白度={features['whiteness']:.2f}, "
            f"紫色={features['purple']:.2f}"
        )
        
        return features
    
    def _stage5_decision_arbitration(
        self,
        det_cls: str,
        det_conf: float,
        probs_model: np.ndarray,
        probs_rag: np.ndarray,
        rag_top1: str,
        rag_max_sim: float,
        features: Dict[str, Any]
    ) -> Tuple[str, str, Dict[str, Any], Dict[str, Any]]:
        """
        阶段5: 决策仲裁
        
        Returns:
            (最终诊断, 决策依据, 路由元数据, 调试元数据)
        """
        self.logger.info("阶段5: 决策仲裁...")
        
        thresholds = self.config.thresholds
        model_weight = self.config.get('fusion.model_weight', 0.2)
        rag_weight = self.config.get('fusion.rag_weight', 0.8)
        class_names = self.rag_system.classes
        classifier_idx = int(np.argmax(probs_model))
        classifier_top1 = class_names[classifier_idx]
        classifier_confidence = float(probs_model[classifier_idx])
        classifier_top3 = self._build_classifier_topk(probs_model)
        rag_min_sim = thresholds.get('rag_min_similarity', 0.25)
        fusion_route = (
            'fusion_low_similarity'
            if rag_max_sim < rag_min_sim
            else 'fusion_multimodal'
        )

        base_fused_probs = (probs_model * model_weight) + (probs_rag * rag_weight)
        adjusted_fused_probs = base_fused_probs.copy()
        lesion_detected = det_cls != "None" and det_conf > 0.0
        normal_penalty = 0.0
        normal_class = 'normal'
        normal_idx = class_names.index(normal_class) if normal_class in class_names else None
        lesion_indices = [i for i, cls in enumerate(class_names) if cls != normal_class]

        if lesion_detected and normal_idx is not None:
            normal_penalty = min(
                adjusted_fused_probs[normal_idx] * 0.5,
                max(0.02, float(det_conf) * 0.4)
            )
            if normal_penalty > 0:
                adjusted_fused_probs[normal_idx] = max(
                    0.0,
                    adjusted_fused_probs[normal_idx] - normal_penalty
                )
                lesion_mass = float(np.sum(adjusted_fused_probs[lesion_indices]))
                if lesion_mass > 0:
                    adjusted_fused_probs[lesion_indices] += (
                        adjusted_fused_probs[lesion_indices] / lesion_mass
                    ) * normal_penalty

        base_fused_top1 = class_names[int(np.argmax(base_fused_probs))]
        adjusted_fused_top1 = class_names[int(np.argmax(adjusted_fused_probs))]
        normal_score_before = (
            float(base_fused_probs[normal_idx])
            if normal_idx is not None
            else None
        )
        normal_score_after = (
            float(adjusted_fused_probs[normal_idx])
            if normal_idx is not None
            else None
        )

        detection_effect = {
            'lesion_detected': lesion_detected,
            'detected_class': det_cls if lesion_detected else None,
            'detected_confidence': float(det_conf),
            'detected_class_used_in_scoring': False,
            'binary_lesion_presence_used': lesion_detected,
            'normal_penalty_applied': float(normal_penalty),
            'normal_score_before': normal_score_before,
            'normal_score_after': normal_score_after,
            'fusion_route_without_detection': fusion_route,
            'fusion_route_with_detection': fusion_route,
            'fusion_prediction_without_detection': base_fused_top1,
            'fusion_prediction_with_detection': adjusted_fused_top1,
            'detection_changed_fusion_top1': base_fused_top1 != adjusted_fused_top1,
            'final_decision_route': None,
            'final_prediction': None,
            'detection_changed_final_prediction': False,
            'effect_summary': (
                'suppressed_normal_via_lesion_presence_changed_fusion_top1'
                if lesion_detected and normal_penalty > 0 and base_fused_top1 != adjusted_fused_top1
                else (
                    'suppressed_normal_via_lesion_presence'
                    if lesion_detected and normal_penalty > 0
                    else 'none'
                )
            )
        }
        arbitration_debug = {
            'classifier_top1': classifier_top1,
            'classifier_confidence': classifier_confidence,
            'classifier_top3': classifier_top3,
            'fusion_score_breakdown': {
                'weights': {
                    'model_weight': float(model_weight),
                    'rag_weight': float(rag_weight)
                },
                'model_scores': {
                    cls: float(score) for cls, score in zip(class_names, probs_model)
                },
                'rag_scores': {
                    cls: float(score) for cls, score in zip(class_names, probs_rag)
                },
                'base_fused_scores': {
                    cls: float(score) for cls, score in zip(class_names, base_fused_probs)
                },
                'post_detection_fused_scores': {
                    cls: float(score) for cls, score in zip(class_names, adjusted_fused_probs)
                },
                'score_delta_from_detection': {
                    cls: float(adjusted - base)
                    for cls, adjusted, base in zip(
                        class_names, adjusted_fused_probs, base_fused_probs
                    )
                },
                'base_fused_top1': base_fused_top1,
                'post_detection_fused_top1': adjusted_fused_top1
            },
            'lesion_detection_effect': detection_effect
        }

        def finalize_decision(
            final_result: str,
            reason: str,
            decision_meta: Dict[str, Any]
        ) -> Tuple[str, str, Dict[str, Any], Dict[str, Any]]:
            used_feature_rule = bool(decision_meta.get('used_feature_rule', False))
            detection_effect['final_decision_route'] = decision_meta['decision_route']
            detection_effect['final_prediction'] = final_result
            detection_effect['detection_changed_final_prediction'] = (
                lesion_detected
                and not used_feature_rule
                and final_result != base_fused_top1
            )
            detection_effect['final_effect_summary'] = (
                'feature_rule_took_priority_over_fusion'
                if used_feature_rule
                else (
                    'binary_lesion_presence_changed_fusion_prediction'
                    if detection_effect['detection_changed_final_prediction']
                    else 'binary_lesion_presence_did_not_change_fusion_prediction'
                )
            )
            arbitration_debug['final_decision_debug'] = {
                'decision_route': decision_meta['decision_route'],
                'used_feature_rule': used_feature_rule,
                'prediction_without_detection': (
                    final_result if used_feature_rule else base_fused_top1
                ),
                'prediction_with_detection': final_result
            }
            return final_result, reason, decision_meta, arbitration_debug
        
        # 逻辑B: 规则特判
        purple_thresh = thresholds.get('purple', 0.05)
        if features['purple'] > purple_thresh and rag_top1 != 'normal':
            return finalize_decision('hemangioma', "HSV紫色特征显著", {
                'decision_route': 'purple_rule',
                'used_low_similarity_fallback': False,
                'used_feature_rule': True,
                'lesion_detection_effect_applied': lesion_detected
            })
        
        redness_extreme = thresholds.get('redness_extreme', 0.90)
        redness_high = thresholds.get('redness_high', 0.75)
        redness_med = thresholds.get('redness_medium', 0.55)
        if features['redness'] > redness_extreme:
            return finalize_decision('laryngitis', f"全局红度极高 ({features['redness']:.2f})", {
                'decision_route': 'redness_extreme_rule',
                'used_low_similarity_fallback': False,
                'used_feature_rule': True,
                'lesion_detection_effect_applied': lesion_detected
            })
        elif features['redness'] > redness_high and rag_top1 == 'laryngitis':
            return finalize_decision('laryngitis', "红度高 + RAG确认", {
                'decision_route': 'redness_high_rag_rule',
                'used_low_similarity_fallback': False,
                'used_feature_rule': True,
                'lesion_detection_effect_applied': lesion_detected
            })
        elif features['redness'] > redness_med and rag_top1 == 'laryngitis':
            return finalize_decision('laryngitis', f"红度较高 + RAG确认", {
                'decision_route': 'redness_rag_rule',
                'used_low_similarity_fallback': False,
                'used_feature_rule': True,
                'lesion_detection_effect_applied': lesion_detected
            })
        
        roughness_high = thresholds.get('roughness_high', 50.0)
        roughness_med = thresholds.get('roughness_medium', 25.0)
        if features['roughness'] > roughness_high:
            return finalize_decision('hyperplasia', "纹理极度粗糙", {
                'decision_route': 'roughness_high_rule',
                'used_low_similarity_fallback': False,
                'used_feature_rule': True,
                'lesion_detection_effect_applied': lesion_detected
            })
        elif features['roughness'] > roughness_med and rag_top1 == 'hyperplasia':
            return finalize_decision('hyperplasia', "纹理粗糙 + RAG确认", {
                'decision_route': 'roughness_rag_rule',
                'used_low_similarity_fallback': False,
                'used_feature_rule': True,
                'lesion_detection_effect_applied': lesion_detected
            })
        
        whiteness_thresh = thresholds.get('whiteness', 0.15)
        if features['whiteness'] > whiteness_thresh and rag_top1 == 'leuko':
            return finalize_decision('leuko', "白色斑块特征 + RAG", {
                'decision_route': 'whiteness_rag_rule',
                'used_low_similarity_fallback': False,
                'used_feature_rule': True,
                'lesion_detection_effect_applied': lesion_detected
            })
        
        # 逻辑C: 兜底
        if rag_max_sim < rag_min_sim:
            final_probs = adjusted_fused_probs
            pred_id = np.argmax(final_probs)
            final_result = self.rag_system.classes[pred_id]
            reason = f"低相似度融合推理 (RAG: {rag_max_sim:.2f}, 倾向: {rag_top1})"
            decision_meta = {
                'decision_route': 'fusion_low_similarity',
                'used_low_similarity_fallback': True,
                'used_feature_rule': False,
                'lesion_detection_effect_applied': lesion_detected
            }
        else:
            final_probs = adjusted_fused_probs
            pred_id = np.argmax(final_probs)
            final_result = self.rag_system.classes[pred_id]
            reason = f"多模态融合推理 (RAG: {rag_top1}, 相似度: {rag_max_sim:.2f})"
            decision_meta = {
                'decision_route': 'fusion_multimodal',
                'used_low_similarity_fallback': False,
                'used_feature_rule': False,
                'lesion_detection_effect_applied': lesion_detected
            }
        
        return finalize_decision(final_result, reason, decision_meta)
    
    def diagnose(
        self,
        img_path: str,
        save_result: bool = True,
        output_dir: str = None,
        debug_output_dir: str = None,
        debug_true_label: str = None,
        mode: str = 'full'
    ) -> Dict[str, Any]:
        """
        执行诊断
        
        Args:
            img_path: 图像路径
            save_result: 是否保存结果
            output_dir: 输出目录
        
        Returns:
            诊断结果字典
        """
        self.logger.section(f"诊断: {os.path.basename(img_path)}")
        
        # 读取图像
        img_arr = cv2_imread(img_path)
        if img_arr is None:
            raise ValueError(f"无法读取图片: {img_path}")

        valid_modes = {
            'full',
            'classifier_only',
            'roi_classifier_only',
            'simple_classifier'
        }
        if mode not in valid_modes:
            raise ValueError(f"不支持的诊断模式: {mode}")

        mask = None
        roi_bbox = None
        roi_img = img_arr
        det_cls = "None"
        det_conf = 0.0
        det_box = None
        rag_top1 = None
        rag_max_sim = None
        feat_dict = {}
        evidence_chain = []
        lesion_detection_pass = 'none'
        lesion_detected_second_pass = False
        lesion_detection_attempts = []
        selected_detection_debug = {
            'input_source': 'none',
            'raw_box_count': 0,
            'raw_top_confidence': 0.0,
            'filtered_box_count': 0,
            'conf_threshold': float(self.config.get('thresholds.detection_conf', 0.15)),
            'filtered_boxes': []
        }
        detection_source_images = {'full_image': img_arr}

        if mode != 'classifier_only':
            roi_img, mask = self._stage1_anatomy_extraction(img_arr)
            roi_bbox = self._compute_mask_bbox(mask)
            detection_source_images['roi_second_pass'] = roi_img

        if mode in {'full', 'simple_classifier'}:
            (
                det_cls,
                det_conf,
                det_box,
                det_img_height,
                lesion_detection_pass,
                lesion_detected_second_pass,
                lesion_detection_attempts,
                selected_detection_debug,
                detection_source_images
            ) = self._run_lesion_detection_pipeline(img_arr, roi_img, mask)
        else:
            det_img_height = img_arr.shape[0] if mode == 'classifier_only' else roi_img.shape[0]

        if mode == 'classifier_only':
            self.logger.info("阶段3: 分类器基线推理 (原图)...")
            probs_model, feature_vec = self._run_classifier_forward(img_arr)
            classifier_top3 = self._build_classifier_topk(probs_model)
            classifier_top1 = classifier_top3[0]['class']
            classifier_confidence = classifier_top3[0]['confidence']
            final_result = classifier_top1
            reason = f"分类器直接决策 (原图, Top1置信度: {classifier_confidence:.2f})"
            decision_meta = {
                'decision_route': 'classifier_only_full_image',
                'used_low_similarity_fallback': False,
                'used_feature_rule': False,
                'lesion_detection_effect_applied': False
            }
            arbitration_debug = {
                'classifier_top1': classifier_top1,
                'classifier_confidence': classifier_confidence,
                'classifier_top3': classifier_top3,
                'fusion_score_breakdown': {
                    'mode': 'classifier_only',
                    'model_scores': {
                        cls: float(score)
                        for cls, score in zip(self.rag_system.classes, probs_model)
                    }
                },
                'lesion_detection_effect': {
                    'lesion_detected': False,
                    'detected_class': None,
                    'detected_confidence': 0.0,
                    'detected_class_used_in_scoring': False,
                    'binary_lesion_presence_used': False,
                    'lesion_presence_metadata_only': True,
                    'final_decision_route': decision_meta['decision_route'],
                    'final_prediction': final_result,
                    'effect_summary': 'not_applicable',
                    'final_effect_summary': 'classifier_only_no_detection'
                }
            }
        elif mode == 'roi_classifier_only':
            self.logger.info("阶段3: ROI分类器基线推理...")
            probs_model, feature_vec = self._run_classifier_forward(roi_img)
            classifier_top3 = self._build_classifier_topk(probs_model)
            classifier_top1 = classifier_top3[0]['class']
            classifier_confidence = classifier_top3[0]['confidence']
            final_result = classifier_top1
            reason = f"ROI分类器直接决策 (Top1置信度: {classifier_confidence:.2f})"
            decision_meta = {
                'decision_route': 'classifier_only_roi',
                'used_low_similarity_fallback': False,
                'used_feature_rule': False,
                'lesion_detection_effect_applied': False
            }
            arbitration_debug = {
                'classifier_top1': classifier_top1,
                'classifier_confidence': classifier_confidence,
                'classifier_top3': classifier_top3,
                'fusion_score_breakdown': {
                    'mode': 'roi_classifier_only',
                    'model_scores': {
                        cls: float(score)
                        for cls, score in zip(self.rag_system.classes, probs_model)
                    }
                },
                'lesion_detection_effect': {
                    'lesion_detected': False,
                    'detected_class': None,
                    'detected_confidence': 0.0,
                    'detected_class_used_in_scoring': False,
                    'binary_lesion_presence_used': False,
                    'lesion_presence_metadata_only': True,
                    'final_decision_route': decision_meta['decision_route'],
                    'final_prediction': final_result,
                    'effect_summary': 'not_applicable',
                    'final_effect_summary': 'classifier_only_no_detection'
                }
            }
        else:
            # 阶段3: 认知推理
            probs_model, probs_rag, feature_vec, rag_top1, rag_max_sim = \
                self._stage3_cognitive_reasoning(roi_img)

            if mode == 'simple_classifier':
                classifier_top3 = self._build_classifier_topk(probs_model)
                classifier_top1 = classifier_top3[0]['class']
                classifier_confidence = classifier_top3[0]['confidence']
                final_result = classifier_top1
                reason = (
                    f"分类器直接决策 (ROI, Top1置信度: {classifier_confidence:.2f}); "
                    f"RAG仅解释: {rag_top1} ({rag_max_sim:.2f})"
                )
                decision_meta = {
                    'decision_route': 'simple_classifier_final',
                    'used_low_similarity_fallback': False,
                    'used_feature_rule': False,
                    'lesion_detection_effect_applied': False
                }
                arbitration_debug = {
                    'classifier_top1': classifier_top1,
                    'classifier_confidence': classifier_confidence,
                    'classifier_top3': classifier_top3,
                    'fusion_score_breakdown': {
                        'mode': 'simple_classifier',
                        'model_scores': {
                            cls: float(score)
                            for cls, score in zip(self.rag_system.classes, probs_model)
                        },
                        'rag_scores': {
                            cls: float(score)
                            for cls, score in zip(self.rag_system.classes, probs_rag)
                        },
                        'decision_top1': classifier_top1
                    },
                    'lesion_detection_effect': {
                        'lesion_detected': det_box is not None,
                        'detected_class': det_cls if det_box is not None else None,
                        'detected_confidence': float(det_conf),
                        'detected_class_used_in_scoring': False,
                        'binary_lesion_presence_used': False,
                        'lesion_presence_metadata_only': True,
                        'final_decision_route': decision_meta['decision_route'],
                        'final_prediction': final_result,
                        'effect_summary': (
                            'metadata_only_lesion_present'
                            if det_box is not None else 'metadata_only_no_lesion'
                        ),
                        'final_effect_summary': 'classifier_only_rag_explanation_only'
                    }
                }
            else:
                # 阶段4: 特征分析
                feat_dict = self._stage4_feature_analysis(roi_img, det_box, det_img_height)

                # 阶段5: 决策仲裁
                final_result, reason, decision_meta, arbitration_debug = self._stage5_decision_arbitration(
                    det_cls, det_conf, probs_model, probs_rag,
                    rag_top1, rag_max_sim, feat_dict
                )

            evidence_chain = self.rag_system.get_evidence_chain(feature_vec)
        
        self.logger.info(f"🏆 最终诊断: {final_result}")
        self.logger.info(f"💡 决策依据: {reason}\n")
        
        # 构建结果
        result = {
            'diagnosis': final_result,
            'reason': reason,
            'detection': {'class': det_cls, 'confidence': det_conf},
            'rag_top1': rag_top1,
            'rag_similarity': rag_max_sim,
            'features': feat_dict,
            'debug': {
                **arbitration_debug,
                'lesion_detection_attempts': lesion_detection_attempts,
                'selected_lesion_detection_debug': selected_detection_debug,
                'pipeline_mode': mode
            },
            'evidence_chain': evidence_chain,
            'runtime': {
                'roi_mask_found': mask is not None,
                'roi_fallback_used': mask is None and mode != 'classifier_only',
                'roi_shape': [int(roi_img.shape[0]), int(roi_img.shape[1])],
                'detection_found': det_box is not None,
                'lesion_detection_pass': lesion_detection_pass,
                'lesion_detected_second_pass': lesion_detected_second_pass,
                'lesion_raw_box_count': selected_detection_debug.get('raw_box_count', 0),
                'lesion_raw_top_confidence': selected_detection_debug.get('raw_top_confidence', 0.0),
                'lesion_filtered_box_count': selected_detection_debug.get('filtered_box_count', 0),
                'lesion_detector_conf_threshold': selected_detection_debug.get('conf_threshold', 0.0),
                'lesion_detector_input_source': selected_detection_debug.get('input_source', 'none'),
                'pipeline_mode': mode,
                **decision_meta
            }
        }
        
        # 可视化
        if save_result:
            output_dir = output_dir or self.config.paths.get('output_dir', 'output')
            self._visualize_result(
                img_arr, roi_img, result, img_path, output_dir
            )

        if debug_output_dir:
            self._save_evaluation_debug_view(
                img_arr, roi_img, mask, roi_bbox, result, img_path,
                debug_output_dir, true_label=debug_true_label,
                detection_source_images=detection_source_images
            )
        
        return result
    
    def _visualize_result(
        self,
        orig_img: np.ndarray,
        roi_img: np.ndarray,
        result: Dict[str, Any],
        img_path: str,
        output_dir: str
    ):
        """可视化诊断结果"""
        os.makedirs(output_dir, exist_ok=True)
        
        fig_size = self.config.get('visualization.figure_size', [14, 6])
        dpi = self.config.get('visualization.dpi', 150)
        
        plt.figure(figsize=fig_size)
        
        # 原图 + 诊断结果
        plt.subplot(1, 4, 1)
        plt.imshow(cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB))
        plt.title(f"诊断: {result['diagnosis']}", color='red', fontsize=12, weight='bold')
        plt.axis('off')
        
        # ROI
        plt.subplot(1, 4, 2)
        plt.imshow(cv2.cvtColor(roi_img, cv2.COLOR_BGR2RGB))
        plt.title("ROI区域", fontsize=10)
        plt.axis('off')
        
        # 决策依据
        plt.subplot(1, 4, 3)
        wrapped_reason = "\n".join(textwrap.wrap(result['reason'], width=20))
        plt.text(0.1, 0.5, f"依据:\n{wrapped_reason}", fontsize=12, wrap=True)
        plt.axis('off')
        
        # 参考证据
        evidence = result['evidence_chain']
        if len(evidence) > 0:
            ev = evidence[0]
            if os.path.exists(ev['path']):
                ev_img = cv2_imread(ev['path'])
                if ev_img is not None:
                    plt.subplot(1, 4, 4)
                    plt.imshow(cv2.cvtColor(ev_img, cv2.COLOR_BGR2RGB))
                    plt.title(
                        f"参考: {ev['class']}\n相似度: {ev['similarity']:.3f}",
                        color='blue'
                    )
                    plt.axis('off')
        
        plt.tight_layout()
        
        # 保存
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        save_path = os.path.join(output_dir, f"{base_name}_diagnosis.jpg")
        plt.savefig(save_path, dpi=dpi)
        plt.close()
        
        self.logger.info(f"🖼️ 诊断报告已保存: {save_path}")
