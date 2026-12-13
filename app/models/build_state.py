"""
构建状态 ORM 模型

记录某份 meta_config 上一次构建时配置文件的哈希值，用于配置级变更检测：
hash 相同说明配置一个字都没改，整次构建可以直接跳过。
"""

from datetime import datetime

from sqlalchemy import DateTime, String
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base


class BuildStateMySQL(Base):
    """单份配置的构建状态"""

    __tablename__ = "build_state"

    # 用配置文件路径作为主键，允许项目里同时维护多份配置
    config_path: Mapped[str] = mapped_column(
        String(255), primary_key=True, comment="配置文件路径"
    )
    config_hash: Mapped[str] = mapped_column(
        String(64), nullable=False, comment="配置文件内容的 sha256"
    )
    built_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, comment="最近一次构建完成时间"
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, comment="SUCCESS / FAILED"
    )
