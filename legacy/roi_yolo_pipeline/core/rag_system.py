"""RAG检索系统模块 - 重构版"""
import os
import pickle
import numpy as np
import faiss
from typing import List, Dict, Any, Tuple
from utils.logger import get_logger


class RAGSystem:
    """RAG知识库检索系统"""
    
    def __init__(self, db_path: str, top_k: int = 5):
        """
        初始化RAG系统
        
        Args:
            db_path: 数据库文件路径
            top_k: 检索Top-K数量
        """
        self.logger = get_logger()
        self.db_path = db_path
        self.top_k = top_k
        
        # 加载数据库
        self._load_database()
    
    def _load_database(self):
        """加载RAG数据库"""
        if not os.path.exists(self.db_path):
            raise FileNotFoundError(f"RAG数据库不存在: {self.db_path}")
        
        self.logger.info(f"加载RAG知识库: {self.db_path}")
        
        with open(self.db_path, "rb") as f:
            db = pickle.load(f)
        
        self.index = db["index"]
        self.db_labels = db["labels"]
        self.classes = db["classes"]
        self.db_paths = db["paths"]
        
        # 兼容性处理：检查 index 类型
        try:
            total_records = self.index.ntotal
        except (TypeError, AttributeError):
            # 如果是旧版本的 index，尝试获取记录数
            total_records = len(self.db_labels) if hasattr(self, 'db_labels') else 0
        
        self.logger.info(f"知识库加载完成，共 {total_records} 条记录")
        self.logger.info(f"类别: {self.classes}")
    
    def search(
        self,
        query_feature: np.ndarray,
        top_k: int = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        检索相似样本
        
        Args:
            query_feature: 查询特征向量 [1, dim]
            top_k: 检索数量（None则使用默认值）
        
        Returns:
            (distances, indices) - 距离和索引
        """
        k = top_k if top_k is not None else self.top_k
        
        # 确保特征已归一化
        if query_feature.ndim == 1:
            query_feature = query_feature.reshape(1, -1)
        
        norm = np.linalg.norm(query_feature, axis=1, keepdims=True)
        if norm > 0:
            query_feature = query_feature / norm
        
        # FAISS检索
        distances, indices = self.index.search(query_feature, k)
        
        return distances, indices
    
    def get_evidence_chain(
        self,
        query_feature: np.ndarray,
        top_k: int = None
    ) -> List[Dict[str, Any]]:
        """
        获取证据链
        
        Args:
            query_feature: 查询特征向量
            top_k: 检索数量
        
        Returns:
            证据列表，每个证据包含 {path, class, label_id, similarity}
        """
        distances, indices = self.search(query_feature, top_k)
        
        evidence_chain = []
        for i, idx in enumerate(indices[0]):
            label_id = self.db_labels[idx]
            label_name = self.classes[label_id]
            similarity = float(distances[0][i])
            
            evidence = {
                "path": self.db_paths[idx],
                "class": label_name,
                "label_id": label_id,
                "similarity": similarity,
                "rank": i + 1
            }
            evidence_chain.append(evidence)
        
        return evidence_chain
    
    def compute_rag_probs(
        self,
        query_feature: np.ndarray,
        top_k: int = None
    ) -> Tuple[np.ndarray, str, float]:
        """
        计算RAG概率分布
        
        Args:
            query_feature: 查询特征向量
            top_k: 检索数量
        
        Returns:
            (概率分布, Top1类别, 最高相似度)
        """
        evidence_chain = self.get_evidence_chain(query_feature, top_k)
        
        # 投票统计
        rag_votes = np.zeros(len(self.classes))
        max_similarity = 0.0
        
        for evidence in evidence_chain:
            label_id = evidence["label_id"]
            similarity = evidence["similarity"]
            rag_votes[label_id] += similarity
            
            if similarity > max_similarity:
                max_similarity = similarity
        
        # 归一化为概率
        if rag_votes.sum() > 0:
            probs_rag = rag_votes / rag_votes.sum()
        else:
            probs_rag = np.zeros_like(rag_votes)
        
        # Top1类别
        top1_id = np.argmax(probs_rag)
        top1_class = self.classes[top1_id]
        
        return probs_rag, top1_class, max_similarity
    
    def get_class_id(self, class_name: str) -> int:
        """获取类别ID"""
        try:
            return self.classes.index(class_name)
        except ValueError:
            return -1
    
    def get_class_name(self, class_id: int) -> str:
        """获取类别名称"""
        if 0 <= class_id < len(self.classes):
            return self.classes[class_id]
        return "Unknown"
