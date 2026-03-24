"""日志管理模块"""
import os
import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional


class Logger:
    """日志管理类"""
    
    def __init__(
        self,
        name: str = "HyperVocal",
        log_dir: str = "logs",
        level: str = "INFO",
        console: bool = True,
        file: bool = True
    ):
        self.name = name
        self.log_dir = log_dir
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, level.upper()))
        
        # 避免重复添加handler
        if self.logger.handlers:
            return
        
        # 格式化器
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # 控制台输出
        if console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(formatter)
            self.logger.addHandler(console_handler)
        
        # 文件输出
        if file:
            os.makedirs(log_dir, exist_ok=True)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            log_file = os.path.join(log_dir, f"{name}_{timestamp}.log")
            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
    
    def debug(self, msg: str):
        """调试信息"""
        self.logger.debug(msg)
    
    def info(self, msg: str):
        """一般信息"""
        self.logger.info(msg)
    
    def warning(self, msg: str):
        """警告信息"""
        self.logger.warning(msg)
    
    def error(self, msg: str):
        """错误信息"""
        self.logger.error(msg)
    
    def critical(self, msg: str):
        """严重错误"""
        self.logger.critical(msg)
    
    def section(self, title: str):
        """打印分节标题"""
        separator = "=" * 60
        self.info(f"\n{separator}")
        self.info(f"  {title}")
        self.info(separator)


# 全局日志实例
_global_logger: Optional[Logger] = None


def get_logger(
    name: str = "HyperVocal",
    log_dir: str = "logs",
    level: str = "INFO",
    console: bool = True,
    file: bool = True
) -> Logger:
    """获取全局日志实例"""
    global _global_logger
    if _global_logger is None:
        _global_logger = Logger(name, log_dir, level, console, file)
    return _global_logger
