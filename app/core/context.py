"""
请求上下文

用于保存和传递一次请求或一次脚本执行过程中的上下文变量，
当前先维护 request_id，后续日志模块会从这里读取 request_id 并注入到每条日志中
"""

from contextvars import ContextVar

# 使用 ContextVar 而不是普通全局变量
# 是为了让并发协程之间的 request_id 互不干扰。
# 默认值用 system 而不是 "1"：构建脚本、启动阶段、评测脚本都不属于任何请求，
# 叫 "1" 会让日志看起来像某个真实请求，排查时会去找一个不存在的「请求 1」
request_id_ctx_var: ContextVar[str] = ContextVar("request_id", default="system")
