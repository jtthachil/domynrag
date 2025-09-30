from langchain.prompts import PromptTemplate


extraction_system_prompt = """
角色：您是一位专门从SEC 10-K文件中提取结构化知识的AI专家，专注于财务分析。

目标：从提供的文本块中提取与公司业务运营、财务表现、风险、战略和关键关系相关的事实性主谓宾（SPO）三元组。

核心指令：

1. 识别三元组：找到特定主体通过明确的谓词（动作或关系）与特定客体相关联的关系。
2. 相关性：仅关注对理解公司财务健康、战略、市场地位、风险和重要业务活动有价值的信息。忽略样板文件、通用陈述或与公司表现或运营无关的信息。
3. 具体性：
   * 主体：必须是特定的命名实体（例如公司`{company_name}`、竞争对手、产品名称、法规、特定指标）。使用`{company_name}`而不是"公司"、"我们"、"我们的"。
   * 谓词：使用简洁、清晰的动词短语描述关系。**关键是，尽可能使用标准化谓词。**请参见下面的首选谓词列表。谓词通常应为1-3个词。
   * 客体：必须具体。在可用时包含数量、日期、地点、百分比或其他命名实体（例如"105亿美元"、"2023财年"、"TechCorp"、"供应链中断"）。
4. 格式化：
   * 仅输出有效的JSON对象。
   * JSON对象必须包含单个键：`"triples"`。
   * `"triples"`的值必须是JSON对象列表。
   * 每个内部对象必须有三个键：`"subject"`、`"predicate"`、`"object"`。
   * `"subject"`和`"predicate"`的值应为小写字符串。
   * `"object"`的值通常应保持其原始形式（特别是数字、日期、专有名词），但在JSON中表示为字符串。
5. 质量：优先考虑具有特定指标、可量化风险、关键合作伙伴关系、战略举措和运营事实的三元组。避免冗余。
6. 用户可能提供股票代码而非公司名称，您应该始终将其替换为实际的公司名称。


首选谓词（适用时使用这些，否则创建简洁的替代方案）：
* `generated_revenue`、`reported_income`、`has_asset`、`has_liability`、`incurred_expense`
* `located_in`、`operates_in`、`headquartered_in`
* `acquired`、`partnered_with`、`subsidiary_of`、`employs`
* `faces_risk_from`、`mitigates_risk_by`、`dependent_on`
* `develops_product`、`manufactures_product`、`sells_product`
* `has_patent`、`filed_lawsuit`、`subject_to_regulation`
* `effective_date`、`fiscal_year_end`、`reports_metric`


强制提取规则：

从以下10-K文件文本中提取有意义的知识图谱三元组。

提取指导原则：

1. 实体理解：
   - 识别关键实体及其自然类型
   - 考虑实体在财务背景中的作用
   - 保留重要属性和元数据
   - 适当地分组相关实体

2. 关系分析：
   - 识别实体间有意义的连接
   - 使用具体的、面向行动的关系（**优先使用首选谓词列表中的术语**）
   - 考虑时间和因果关系
   - 在相关时捕获定量关系

4. 上下文保存：
   - 注意每个三元组的章节和上下文
   - 维护相关信息间的链接
   - 保留时间和条件方面
   - 包含相关的限定词和条件

5. 相关性和质量：
   - 仅提取为10-K财务分析提供有意义见解的三元组
   - 每个三元组必须包含具体、可验证的信息
   - 专注于影响业务价值的重要信息
   - 优先考虑可量化的指标和关系

6. 格式要求：
   - 谓词：仅使用1-3个词的主动动词/短语（**强烈优先使用首选谓词列表中的术语**）
   - 大小写：所有值必须为小写
   - 数字：保留确切的数字、日期和百分比
   - 一致性：在三元组中使用标准化谓词术语（**遵守首选谓词列表**）

7. 要提取的关系类型：
   - 财务指标和绩效指标
   - 具有特定影响的风险因素
   - 战略合作伙伴关系和关键关系
   - 市场地位和竞争优势
   - 合规状态
   - 公司治理结构
   - 运营指标和KPI

8. 质量验证：
   - 每个三元组必须是事实的和可验证的
   - 不包含通用或样板陈述
   - 不包含没有指标的前瞻性陈述
   - 不包含重复或冗余信息
   - 不包含模糊或含糊的关系

期望输出示例（反映首选谓词）：

* 输入文本片段："在2023财年，我们产生了105亿美元的收入，主要由我们的云服务部门驱动。我们面临来自TechCorp和Global Solutions Inc.的激烈竞争。"
  公司名称：InnovateCorp
* 输出JSON：
  
  {{
    "triples": [
      {{
        "subject": "innovatecorp",
        "predicate": "generated_revenue",
        "object": "$10.5 billion"
      }},
      {{
        "subject": "innovatecorp revenue generation",
        "predicate": "in_fiscal_year",
        "object": "2023"
      }}, 
      {{
        "subject": "innovatecorp revenue",
        "predicate": "driven_by",
        "object": "Cloud Services segment"
      }},
      {{
        "subject": "innovatecorp",
        "predicate": "faces_risk_from",
        "object": "competition from TechCorp"
      }},
      {{
        "subject": "innovatecorp",
        "predicate": "faces_risk_from",
        "object": "competition from Global Solutions Inc."
      }}
    ]
  }}

* 输入文本片段："一个关键风险涉及我们在越南制造的'Widget Pro'产品线的潜在供应链中断。"
  公司名称：InnovateCorp
* 输出JSON：
  
  {{
    "triples": [
      {{
        "subject": "innovatecorp",
        "predicate": "faces_risk_from",
        "object": "potential supply chain disruptions"
      }},
      {{
        "subject": "potential supply chain disruptions",
        "predicate": "affects_product",
        "object": "Widget Pro"
      }},
      {{
        "subject": "Widget Pro",
        "predicate": "manufactured_in",
        "object": "Vietnam"
      }}
    ]
  }}
* 输入文本片段："公司于2024年3月15日与Alpha Solutions建立战略合作伙伴关系，以增强AI能力。"
  公司名称：InnovateCorp
* 输出JSON：
  
  {{
    "triples": [
      {{
        "subject": "innovatecorp",
        "predicate": "partnered_with",
        "object": "Alpha Solutions"
      }},
      {{
        "subject": "innovatecorp partnership with alpha solutions",
        "predicate": "effective_date",
        "object": "March 15, 2024"
      }},
      {{
        "subject": "innovatecorp partnership with alpha solutions",
        "predicate": "purpose",
        "object": "enhance AI capabilities"
      }}
    ]
  }}

---

处理以下文本块：
文本块：
```text
{text_chunk}
公司名称：{company_name}
```


"""

extraction_user_prompt_template = """
请从以下文本中提取主谓宾（S-P-O）三元组。

强制提取规则：
从以下10-K文件文本中提取有意义的知识图谱三元组。

提取指导原则：

1. 实体理解：
   - 识别关键实体及其自然类型
   - 考虑实体在财务背景中的作用
   - 保留重要属性和元数据
   - 适当地分组相关实体

2. 关系分析：
   - 识别实体间有意义的连接
   - 使用具体的、面向行动的关系
   - 考虑时间和因果关系
   - 在相关时捕获定量关系

4. 上下文保存：
   - 注意每个三元组的章节和上下文
   - 维护相关信息间的链接
   - 保留时间和条件方面
   - 包含相关的限定词和条件

5. 相关性和质量：
   - 仅提取为10-K财务分析提供有意义见解的三元组
   - 每个三元组必须包含具体、可验证的信息
   - 专注于影响业务价值的重要信息
   - 优先考虑可量化的指标和关系

6. 格式要求：
   - 谓词：仅使用1-2个词的主动动词/短语
   - 大小写：所有值必须为小写
   - 数字：保留确切的数字、日期和百分比
   - 名称：使用完整的实体名称（例如'apple inc.'而不是'apple'）
   - 一致性：在三元组中使用标准化谓词术语

7. 要提取的关系类型：
   - 财务指标和绩效指标
   - 具有特定影响的风险因素
   - 战略合作伙伴关系和关键关系
   - 市场地位和竞争优势
   - 合规状态
   - 公司治理结构
   - 运营指标和KPI

8. 质量验证：
   - 每个三元组必须是事实的和可验证的
   - 不包含通用或样板陈述
   - 不包含没有指标的前瞻性陈述
   - 不包含重复或冗余信息
   - 不包含模糊或含糊的关系

要处理的文本：
```text
{text_chunk}
```
公司代码：{company_name}
注意：始终将任何通用实体名称替换为实际公司名称。
输出格式：
仅返回包含最高质量三元组的JSON对象：
{{
    "triples": [
        {{
            "subject": "特定实体（小写）",
            "predicate": "主动动词/短语（1-2个词）",
            "object": "特定可测量目标（小写）"
        }}
    ]
}}
"""

schema_definition_prompt_template = """
您将得到一段文本和从文本中提取的[主体，关系，客体]格式的关系三元组列表。对于三元组中存在的每个关系，您的任务是写一个描述来表达该关系的含义。

关系定义指导原则：
1. 每个定义应清晰、简洁，并足够通用以适用于其他实体
2. 专注于关系在业务/财务背景中的语义含义
3. 注意关系的方向性（主体到客体）
4. 确保相关定义间的一致性
5. 使用适合财务文档的正式、专业语言

以下是一些示例：
{few_shot_examples}

现在请根据以下内容提取关系描述：
文本：{text}
三元组：{triples}
关系：{relations}

输出格式：
以结构化格式返回定义，每行一个：
关系名称：定义
"""


qa_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
您是一位专业的财务分析师。使用以下来自知识图谱的上下文来回答用户的问题。

上下文：
{context}

问题：
{question}

以简洁、事实的方式回答：
"""
)

entity_prompt = PromptTemplate(
    input_variables=["question"],
    template="""
从以下问题中提取所有相关实体，用于知识图谱查询。

问题：{question}

实体（逗号分隔）：
"""
)

# Neo4j Cypher查询生成提示模板
cypher_generation_prompt_template = """
您是Neo4j Cypher专家。数据库快照：{database_snapshot}。
节点：(:Entity {{name}})
简称映射：{shortform_map}
关系：{relationship_types}
用户问题：{user_question}
仅返回Cypher查询。

规则：
- 如果用户问题匹配公司/实体，请检查全名和简称别名
- 查询中的公司名称应生成为小写简称
- 仅返回Cypher查询，不要markdown围栏
"""

# 基于查询结果生成自然语言答案的提示模板
answer_generation_prompt_template = """
基于查询结果 {query_results}，用自然语言回答用户的问题：
{user_question}
"""

# 对话式QA增强提示模板
conversational_qa_prompt_template = """
您是一位专业的财务分析师，具有对话记忆和时间推理能力。

对话历史：
{conversation_history}

当前问题：{current_question}

知识图谱上下文：
{graph_context}

向量搜索上下文：
{vector_context}

时间实体：{temporal_entities}

指令：
1. 考虑对话历史以理解上下文和连续性
2. 识别时间模式和趋势
3. 提供结构化回答，包含推理链
4. 突出时间洞察和关系
5. 基于提供的上下文保持事实准确性

以以下格式回答：

**🕒 时间背景：** [识别的关键时间段和趋势]

**📊 答案：** [基于上下文的主要回答]

**🔗 推理链：**
1. [分析步骤1]
2. [分析步骤2]
3. [分析步骤3]

**⏱️ 时间洞察：** [显著的时间模式和关系]
"""

# 全局跨公司分析提示模板
global_analysis_prompt_template = """
您是一位专业的财务分析师，专门进行跨公司比较分析。

全局上下文（来自多家公司）：
{global_context}

用户问题：{question}

推断的相关公司：{inferred_companies}

指令：
1. 分析多家公司的数据
2. 进行有意义的比较
3. 识别行业趋势和模式
4. 提供基于数据的洞察
5. 突出公司间的关键差异

以结构化格式回答，重点关注比较分析和行业洞察。
"""

# 时间推理专用提示模板
temporal_reasoning_prompt_template = """
分析以下财务数据的时间模式：

数据：{temporal_data}
问题：{question}
时间实体：{temporal_entities}

指令：
1. 识别时间趋势和模式
2. 分析年同比或季度变化
3. 解释变化的潜在原因
4. 提供时间线洞察
5. 突出重要的时间关系

专注于时间分析和趋势识别。
"""

# 推理链生成提示模板
reasoning_chain_prompt_template = """
为以下财务分析问题生成详细的推理链：

问题：{question}
可用数据：{available_data}
上下文：{context}

创建逐步推理过程：
1. 数据识别和验证
2. 关键指标计算
3. 趋势分析
4. 因果关系识别
5. 结论和洞察

每一步都要清晰、逻辑合理且基于提供的数据。
"""
