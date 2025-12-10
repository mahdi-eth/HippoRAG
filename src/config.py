import os
from pydantic import Field
from pydantic_settings import BaseSettings
from typing import Optional
from dotenv import load_dotenv

from src.utils.logger import LogLevel

load_dotenv()


class Settings(BaseSettings):
    openai_api_key: str = Field(..., description="OpenAI API key")
    openai_model: str = Field(default="gpt-4", description="OpenAI model for generation")
    openai_embedding_model: str = Field(default="text-embedding-ada-002", description="OpenAI embedding model")
    
    log_level: LogLevel = Field(default=LogLevel.INFO, description="Logging level")
    verbose_logging: bool = Field(default=True, description="Enable verbose logging")
    
    ppr_damping: float = Field(default=0.85, ge=0.0, le=1.0, description="PageRank damping factor")
    ppr_max_iterations: int = Field(default=100, ge=1, description="Max PPR iterations")
    ppr_tolerance: float = Field(default=1e-6, ge=0.0, description="PPR convergence tolerance")
    
    retrieval_top_k: int = Field(default=10, ge=1, description="Top K nodes to retrieve")
    retrieval_alpha: float = Field(default=0.5, ge=0.0, le=1.0, description="PPR/embedding fusion weight")
    subgraph_depth: int = Field(default=2, ge=1, description="Subgraph extraction depth")
    
    embedding_batch_size: int = Field(default=100, ge=1, description="Embedding batch size")
    extraction_batch_size: int = Field(default=10, ge=1, description="OpenIE extraction batch size")
    
    max_retries: int = Field(default=3, ge=0, description="Max API retries")
    retry_backoff: float = Field(default=1.5, ge=1.0, description="Exponential backoff multiplier")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


def get_settings() -> Settings:
    settings = Settings()
    
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY environment variable is required")
    
    return settings

