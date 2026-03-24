"""配置管理模块"""
import os
import yaml
from pathlib import Path
from typing import Any, Dict


class Config:
    """配置管理类"""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self._config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """加载配置文件"""
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"配置文件不存在: {self.config_path}")
        
        with open(self.config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        return config
    
    def get(self, key_path: str, default: Any = None) -> Any:
        """
        获取配置项
        
        Args:
            key_path: 配置路径，用.分隔，如 "paths.model_a"
            default: 默认值
        
        Returns:
            配置值
        """
        keys = key_path.split('.')
        value = self._config
        
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        
        return value
    
    def set(self, key_path: str, value: Any):
        """设置配置项"""
        keys = key_path.split('.')
        config = self._config
        
        for key in keys[:-1]:
            if key not in config:
                config[key] = {}
            config = config[key]
        
        config[keys[-1]] = value
    
    def save(self, path: str = None):
        """保存配置到文件"""
        save_path = path or self.config_path
        with open(save_path, 'w', encoding='utf-8') as f:
            yaml.dump(self._config, f, allow_unicode=True, default_flow_style=False)
    
    @property
    def paths(self) -> Dict[str, str]:
        """获取所有路径配置"""
        return self._config.get('paths', {})
    
    @property
    def thresholds(self) -> Dict[str, float]:
        """获取所有阈值配置"""
        return self._config.get('thresholds', {})
    
    @property
    def model_config(self) -> Dict[str, Any]:
        """获取模型配置"""
        return self._config.get('model', {})
    
    @property
    def fusion_weights(self) -> Dict[str, float]:
        """获取融合权重"""
        return self._config.get('fusion', {})
    
    def __getitem__(self, key: str) -> Any:
        """支持字典式访问"""
        return self._config[key]
    
    def __repr__(self) -> str:
        return f"Config(config_path='{self.config_path}')"


# 全局配置实例
_global_config = None


def get_config(config_path: str = "config.yaml") -> Config:
    """获取全局配置实例"""
    global _global_config
    if _global_config is None:
        _global_config = Config(config_path)
    return _global_config
