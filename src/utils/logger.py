import logging
import sys
from typing import Optional
from enum import Enum


class LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class StructuredLogger:
    def __init__(self, name: str, level: LogLevel = LogLevel.INFO, verbose: bool = True):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, level.value))
        self.verbose = verbose
        
        if not self.logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            handler.setLevel(getattr(logging, level.value))
            
            if verbose:
                formatter = logging.Formatter(
                    '%(asctime)s | %(name)s | %(levelname)s | %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S'
                )
            else:
                formatter = logging.Formatter(
                    '%(levelname)s | %(message)s'
                )
            
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
    
    def debug(self, message: str, **kwargs):
        if self.verbose:
            extra = " | ".join([f"{k}={v}" for k, v in kwargs.items()])
            msg = f"{message} | {extra}" if extra else message
            self.logger.debug(msg)
    
    def info(self, message: str, **kwargs):
        extra = " | ".join([f"{k}={v}" for k, v in kwargs.items()])
        msg = f"{message} | {extra}" if extra else message
        self.logger.info(msg)
    
    def warning(self, message: str, **kwargs):
        extra = " | ".join([f"{k}={v}" for k, v in kwargs.items()])
        msg = f"{message} | {extra}" if extra else message
        self.logger.warning(msg)
    
    def error(self, message: str, **kwargs):
        extra = " | ".join([f"{k}={v}" for k, v in kwargs.items()])
        msg = f"{message} | {extra}" if extra else message
        self.logger.error(msg)
    
    def critical(self, message: str, **kwargs):
        extra = " | ".join([f"{k}={v}" for k, v in kwargs.items()])
        msg = f"{message} | {extra}" if extra else message
        self.logger.critical(msg)


def get_logger(name: str, level: LogLevel = LogLevel.INFO, verbose: bool = True) -> StructuredLogger:
    return StructuredLogger(name, level, verbose)


