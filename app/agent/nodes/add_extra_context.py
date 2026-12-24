"""
额外上下文补全节点

负责在 SQL 生成前补齐不来自召回结果、但模型必须知道的运行环境信息
当前包括日期信息和数据库方言/版本，后续可继续扩展权限、租户、时区等上下文
"""

import asyncio
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from langgraph.runtime import Runtime

from app.agent.context import DataAgentContext
from app.agent.state import DataAgentState, DateInfoState, DBInfoState
from app.conf.app_config import app_config
from app.core.log import logger

# 中文星期用显式映射而不是 strftime("%A")：
# %A 依赖进程 locale，C locale 下输出 "Friday"，zh_CN 下输出 "星期五"，
# Windows 和 Linux 也有差异。同一个问题在 dev 和 prod 得到不同的 prompt，
# 评测集失效、线上问题无法复现。
WEEKDAY_CN = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]


@dataclass(frozen=True)
class _CachedDBInfo:
    """进程级缓存的数据库环境信息，服务生命周期内不变"""

    dialect: str
    version: str


# 第 32 项：方言和版本属于进程级静态上下文。第一次请求时查询一次并缓存，
# 后续请求直接复用，避免每个请求都执行 select version() 多一次 DB 往返。
_db_info_cache: _CachedDBInfo | None = None
_db_info_lock = asyncio.Lock()


async def get_cached_db_info(dw_mysql_repository) -> DBInfoState:
    """获取进程级缓存的数据库方言和版本，首次调用时从数仓查询"""
    global _db_info_cache
    if _db_info_cache is None:
        async with _db_info_lock:
            if _db_info_cache is None:
                db = await dw_mysql_repository.get_db_info()
                _db_info_cache = _CachedDBInfo(
                    dialect=str(db["dialect"]),
                    version=str(db["version"]),
                )
                logger.info(f"数据库信息已加载并缓存：{_db_info_cache}")
    cached = _db_info_cache
    assert cached is not None
    return DBInfoState(dialect=cached.dialect, version=cached.version)


def reset_db_info_cache() -> None:
    """清空进程级缓存，仅供测试隔离使用"""
    global _db_info_cache
    _db_info_cache = None


def build_date_info(now: datetime) -> DateInfoState:
    """把当前时刻转成提示词用的日期上下文

    独立成函数便于单测：传入固定时刻就能断言输出，不依赖系统时钟。
    """
    return DateInfoState(
        date=now.strftime("%Y-%m-%d"),
        weekday=WEEKDAY_CN[now.weekday()],
        quarter=f"第{(now.month - 1) // 3 + 1}季度",
    )


async def add_extra_context(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """补齐 SQL 生成所需的日期和数据库环境信息"""

    writer = runtime.stream_writer
    step = "添加额外上下文"
    writer({"type": "progress", "step": step, "status": "running"})
    try:
        dw_mysql_repository = runtime.context["dw_mysql_repository"]

        # 当前日期信息会帮助模型处理“今天 本月 本季度 最近 N 天”等相对时间表达。
        # 时区从配置读，不能硬编码：服务器常跑在 UTC，
        # 业务在 Asia/Shanghai 时，UTC 16:00-24:00 这段「今天」会错一天，
        # 用户凌晨问「今天的订单」实际查的是昨天。
        now = datetime.now(ZoneInfo(app_config.timezone))
        date_info = build_date_info(now)

        # 数据库方言和版本会影响函数名 日期运算 limit 语法等 SQL 细节。
        # 先查进程级缓存，避免每个请求都直连 DW 执行 select version()
        db_info = await get_cached_db_info(dw_mysql_repository)
        logger.info(f"数据库信息：{db_info}")
        logger.info(f"日期信息：{date_info}")

        writer({"type": "progress", "step": step, "status": "success"})
        return {"date_info": date_info, "db_info": db_info}

    except Exception as e:
        logger.error(f"{step} failed: {e}")
        writer({"type": "progress", "step": step, "status": "error"})
        raise
