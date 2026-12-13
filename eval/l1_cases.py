"""L1 用例派生

L1 验证的是「这个输入能不能召回这个字段」，不调 LLM、不过图。
用例不手写，从三处派生：

1. meta_config.yaml —— 每个字段的 name 和每个 alias 都是一条用例。
   期望是「用这个词检索，该字段必须出现在 top-k 里」。

2. 数仓实际取值 —— sync: true 的字段从库里抽样，每个值一条用例。
   期望是「用这个值做全文检索，必须返回对应的 column_id」。

3. 手工业务问法 —— HANDWRITTEN 列表。

**1 和 2 是自证式用例，得分恒为 1.0。** 字段向量点是 name/alias/desc
三份文本分别 embedding 的，用 alias 去搜，命中的就是那个 alias 点，
余弦相似度是 1.000（实测 54 条 alias 用例 top1 分数全是 1.000）。
同理取值用例的查询词就是 ES 文档里的 value。

它们仍然有价值，但价值不在于「断言通过」，而在于：

- 回归保护：改了 embedding 模型、向量维度、payload 结构之后，这些用例
  如果失败，说明写入或读取链路坏了，不是召回质量问题
- 集合完整性：如果某个 alias 在 Qdrant 里根本没有对应的点（构建漏了），
  用例会失败。构建幂等性和增量更新靠它兜底

真正衡量召回的只有第 3 类。实测手工问法 top1 分数 0.614–0.937，
默认阈值 0.6 时全部通过，但在阈值 0.95 时全部失败 —— 这才是有效断言。

结论：**报告里要分开看两类通过率**，把自证式的 100% 当成召回质量是误读。
"""

from dataclasses import dataclass
from pathlib import Path

from omegaconf import OmegaConf

from app.conf.meta_config import MetaConfig


@dataclass
class Case:
    """一条 L1 用例

    kind 决定怎么执行：
    - column / metric：走向量检索，query 是文本，先 embedding 再查 Qdrant
    - value：走全文检索，query 直接是关键词
    两种都不会调用 LLM。

    source 决定这条用例能证明什么：
    - name / alias / sample：自证式，得分恒为 1.0。测的是写入-读取链路完整性
    - handwritten：真召回，分数在 0.6-0.94 区间浮动。测的是检索质量
    """

    kind: str  # column / metric / value
    query: str
    expect_id: str
    source: str  # name / alias / sample / handwritten
    # 手工用例的期望是「至少召回到这一批中的一个」，因为同一语义可能有多个字段
    expect_any: bool = False

    @property
    def is_self_proving(self) -> bool:
        """这条用例的分数是否恒为 1.0

        自证式用例（查询词就是向量点文本本身）失败只可能是链路坏了，
        不可能是因为「召回质量不够」。报告里要单独统计，不能和真召回混在一起。
        """
        return self.source in ("name", "alias", "sample")


# 手工业务问法。这些词不在任何 alias 里，用来发现「用户会这么说，
# 但配置里没写」的缺口。
#
# 这是 L1 里唯一有效的召回断言。配置别名和样本取值的用例分数恒为 1.0，
# 它们只验证写入-读取链路，不验证检索质量。
#
# 覆盖策略：每个用来做筛选或分组的维度字段至少一条，金额和数量字段多条
# （问法最多样）。主键和 ID 类字段不测 —— 用户不会用「客户ID」提问。
#
# 维护方式：线上或评测里发现某个问法召不回，补一条进来。
HANDWRITTEN: list[tuple[str, str]] = [
    # 金额 / 数量：问法最丰富，一个字段配多条
    ("卖出去多少钱", "fact_order.order_amount"),
    ("赚了多少", "fact_order.order_amount"),
    ("一共花了多少钱", "fact_order.order_amount"),
    ("营业额", "fact_order.order_amount"),
    ("下单量", "fact_order.order_quantity"),
    ("买了多少件", "fact_order.order_quantity"),
    ("卖了多少个", "fact_order.order_quantity"),
    # 地区
    ("哪个省的单子多", "dim_region.province"),
    ("按大区看", "dim_region.region_name"),
    ("哪个区域卖得好", "dim_region.region_name"),
    # 客户
    ("男的女的各多少", "dim_customer.gender"),
    ("金卡会员", "dim_customer.member_level"),
    ("会员等级分布", "dim_customer.member_level"),
    ("谁买的最多", "dim_customer.customer_name"),
    # 商品
    ("什么牌子", "dim_product.brand"),
    ("商品类型", "dim_product.category"),
    ("哪类商品卖得好", "dim_product.category"),
    # 时间
    ("什么时候下的单", "fact_order.date_id"),
    ("哪个月的销量最高", "dim_date.month"),
    ("各季度的表现", "dim_date.quarter"),
    ("今年的数据", "dim_date.year"),
]


def load_meta_config(path: Path) -> MetaConfig:
    """加载并校验 meta_config.yaml

    和构建脚本用同一条路径：OmegaConf.structured 负责把 YAML 转成
    dataclass，缺字段会在这里就报错，不会等到跑用例才发现配置坏了。
    """
    context = OmegaConf.load(path)
    schema = OmegaConf.structured(MetaConfig)
    return OmegaConf.to_object(OmegaConf.merge(schema, context))


def column_cases(meta_config: MetaConfig) -> list[Case]:
    """从字段配置派生用例：每个 name + 每个 alias 各一条"""
    cases: list[Case] = []
    for table in meta_config.tables:
        for column in table.columns:
            column_id = f"{table.name}.{column.name}"
            # 字段名本身：order_amount 这种英文名，召回靠的是向量语义
            cases.append(
                Case(
                    kind="column", query=column.name, expect_id=column_id, source="name"
                )
            )
            for alias in column.alias or []:
                cases.append(
                    Case(
                        kind="column", query=alias, expect_id=column_id, source="alias"
                    )
                )
    return cases


def metric_cases(meta_config: MetaConfig) -> list[Case]:
    """从指标配置派生用例，指标库只有个位数，name + alias 都测"""
    cases: list[Case] = []
    for metric in meta_config.metrics:
        cases.append(
            Case(kind="metric", query=metric.name, expect_id=metric.name, source="name")
        )
        for alias in metric.alias or []:
            cases.append(
                Case(kind="metric", query=alias, expect_id=metric.name, source="alias")
            )
    return cases


def handwritten_cases() -> list[Case]:
    """手工业务问法"""
    return [
        Case(kind="column", query=query, expect_id=column_id, source="handwritten")
        for query, column_id in HANDWRITTEN
    ]


def value_cases(samples: dict[str, list[str]]) -> list[Case]:
    """从数仓取值派生全文检索用例

    samples 的 key 是字段 id，value 是该字段抽到的真实值。
    这些值来自 sync: true 字段的抽样，构建时会写进 ES 索引，
    所以「用这个值搜，必须能搜回这个 column_id」是确定成立的前提。
    """
    cases: list[Case] = []
    for column_id, values in samples.items():
        for value in values:
            cases.append(
                Case(kind="value", query=value, expect_id=column_id, source="sample")
            )
    return cases
