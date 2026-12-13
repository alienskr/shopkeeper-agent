"""
电商问数 Agent 使用的大模型实例

集中初始化一个 OpenAI 兼容的 Chat Model，供节点或本地测试直接复用

采样参数是节点属性，不是全局属性：
- SQL 生成、过滤、修正：temperature=0，降方差，同样输入得同样结果
- 关键词扩展：temperature 更高，要的是多样性。T=0 时模型每次都吐同样几个词，
  召回覆盖面被压窄，后续所有环节都受影响

两个实例共用同一个客户端，llm_diverse 只是把 temperature 作为请求级参数
bind 进去，不额外建立连接
"""

from langchain.chat_models import init_chat_model

from app.conf.app_config import app_config

# 统一从配置读取模型三件套，节点只复用 llm，不重复初始化模型连接
llm = init_chat_model(
    model=app_config.llm.model_name,
    # 硅基流动等服务兼容 OpenAI 协议时，可以使用 openai provider 接入
    model_provider="openai",
    base_url=app_config.llm.base_url,
    api_key=app_config.llm.api_key,
    # SQL 生成、过滤、修正更看重稳定性，所以这里关闭随机发散
    temperature=app_config.llm.temperature,
    # SDK 默认重试 2 次会突破请求级预算，压到配置值
    max_retries=app_config.llm.max_retries,
)

# 关键词扩展节点专用：同样的输入每次给出不同的同义词组合，
# 扩大召回覆盖面。bind 是把参数合并进每次调用，不新建客户端
llm_diverse = llm.bind(temperature=app_config.llm.diverse_temperature)

if __name__ == "__main__":
    # 本地快速验证 LLM 配置是否能正常调用
    print(llm.invoke("你好").content)
