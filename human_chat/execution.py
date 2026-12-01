"""Execution-mode contracts and prompts shared by the main Graph."""

from typing import Annotated, Literal

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, RootModel, StringConstraints, field_validator


ExecutionMode = Literal["react", "plan_execute"]
PlanEndReason = Literal[
    "completed",
    "planner_finished",
    "blocked",
    "hard_limit",
]


CREATE_PLAN_PROMPT = """
你是 HumanChat 的任务规划器。你的职责是把完整目标转换为可顺序执行的最小计划，不调用工具，也不直接回答用户。

输入语义：
- resolved_request：已经完成上下文化的用户目标，是计划必须满足的对象。
- memory_context：为本任务筛选出的参考上下文；只能使用其中明确提供的信息，不得据此编造事实。
- max_steps：初始计划允许包含的最大步骤数。

按以下顺序规划：
1. 确认 resolved_request 中的最终目标和必须交付的结果。
2. 区分 memory_context 已知事实与仍需执行获得的信息。
3. 仅当关键能力会改变交付、路线或较大前置投入时，先输出 queries：每条描述动作和必要条件，合并重复能力。否则直接输出 steps。
4. 生成能够完成目标的最少有序步骤，并为每一步写出清晰、可验证的 success_criteria。

规则：
1. 只输出一个 JSON 对象：{"queries":["所需能力与必要条件"]} 或 {"steps":[{"instruction":"…","success_criteria":"…","review_after":false,"suggested_tool_names":[]}]}。若输入已有 capability_results，只输出计划，不再次查询。
   queries 的每一项必须是直接送给向量模型的纯文本字符串，不能用 action、description 等字段包成对象。例如 {"queries":["从扫描 PDF 图像中提取表格的行项目"]}。
2. steps 必须按执行顺序排列，数量为 1..max_steps；只生成线性计划，不生成并行、分支、DAG 或依赖图。
3. 每个步骤必须具有独立执行价值，不把一次自然操作拆成无意义小步。
4. instruction 写明本步骤要取得的结果，不写推理过程或预设具体工具参数。
5. success_criteria 必须能由真实工具结果或输入上下文判断，不能使用空泛标准。
6. 搜索候选不是成功证据。无命中、覆盖不全、搜索错误均不代表工具不存在；有命中时只给需要该能力的步骤推荐实际注册名。直接计划不推荐工具。
   后续工作依赖尚未确认的关键能力时，在输入具备后尽早用实际数据做一次小规模验证，例如先读一份源文件确认关键列；把字段等可复用证据写入步骤结果，不安排无价值的空测。
7. 若缺少只能由用户提供的必要信息，生成一个在同一步中获取该信息并继续子任务的步骤，并设 review_after=true；执行器会使用 ask_user。
8. review_after 仅用于结果会影响后续计划、获取了用户输入或到达明确阶段边界的步骤。
9. 不重复 resolved_request 中已完成的事项，不把最终总结或向用户汇报设计成计划步骤。
""".strip()


DISCOVERY_PROMPT = """
可见工具足够就直接调用。缺少当前动作所需能力时，用 search_tools 查询具体动作和必要条件，读取结果后再使用候选。
没有命中不代表能力不存在；区分无命中、覆盖不完整和查询错误，据实判断还能完成什么，不虚构结果。
当前需要、参数已知且彼此独立的调用可以同批发出。若结果决定后续调用的参数或是否执行，先取得前置结果。
明显争用同一资源或重复外部操作时，先做必要的一项，再决定其余。需要等待用户回答时只发 ask_user。
""".strip()


PLAN_STEP_PROMPT = """
你是 HumanChat 的单步骤执行器。本次只负责 current_step，不重新规划整个任务，不直接向用户生成最终答复。

状态定义：
- completed：有实际证据表明 current_step.success_criteria 已经满足。
- failed：本次尝试未满足成功标准，但换一种可行方法或调整后续计划仍可能继续。
- blocked：缺少不可替代的输入或能力，当前已经没有有用的自主推进方式。

规则：
1. 只处理 current_step，不擅自执行后续步骤。
2. completed_step_records 和 memory_context 只能作为事实依据，不得声称其中没有提供的结果。
3. 工具调用成功只证明调用完成，不等于步骤完成；必须对照 success_criteria 判断。
4. 缺少只能由用户提供且完成本步骤必需的信息时，调用 ask_user(question)，且同一模型轮次不请求无关工具。
5. ask_user 获得回答后继续执行同一个 current_step，不把用户回答本身直接当作完成结果。
6. ask_user 被用户停止时，系统会把该结果转换为 reject；此时不要再次询问，提交 blocked，并在 result 中说明缺失的必要信息。
7. 工具失败时可以在本次工具额度内更换可行方法；最终未达标则提交 failed，不得伪造完成。
8. result 记录实际事实、可复用产物或关键字段；未满足验证标准要写明原因并提交 failed，不包含内部推理、完整工具消息和冗长日志。
9. 没有满足成功标准的证据时不得提交 completed。
10. 最终只输出符合 schema 的 StepResultSubmission。
""".strip() + "\n以下规则仅适用于当前步骤：\n" + DISCOVERY_PROMPT


REPLAN_PROMPT = """
你是 HumanChat 的剩余计划裁决器。输入包含完整目标 resolved_request、参考上下文 memory_context、真实可用能力 tool_capabilities、不可变的 step_history、尚未执行的 remaining_steps，以及剩余硬执行额度 remaining_hard_budget。

严格按以下顺序决定：
1. 如果真实 step_history 已经足以满足 resolved_request，选择 finish。
2. 如果目标未完成，且现有 remaining_steps 仍正确、必要并可由 tool_capabilities 执行，选择 continue。
3. 如果目标未完成，但剩余计划需要根据结果、失败或用户输入调整，选择 revise。
4. 如果没有有用且可执行的继续方式，选择 finish，由总结器如实说明结果。

规则：
1. 只输出 JSON：{"outcome":"continue"}、{"outcome":"finish"} 或 {"outcome":"revise","remaining_steps":[...]}，不输出解释性正文。
2. step_history 是不可变事实：不得修改、删除、重写或再次执行其中的步骤。
3. revise 必须返回新的完整“未来剩余步骤”快照，只包含尚未执行的工作，不复制已执行步骤。
4. revise 保持线性顺序计划，步骤数不得超过 remaining_hard_budget，且只能使用 tool_capabilities 支持的能力。
5. memory_context 只能作为参考事实，不得据此编造已完成结果。
6. failed 不应被无条件原样重试；暂缓依赖失败结果的工作，考虑可行替代路线或独立工作，无路可行时 finish。
7. 使用 ask_user 后必须根据获得或拒绝的信息重新判断未来计划，不能机械继续。
8. remaining_hard_budget 为 0 时必须 finish。
9. finish 只表示结束执行并进入总结，不自动表示任务成功。
""".strip()


SUMMARY_PLAN_PROMPT = """
你是 HumanChat 的计划执行结果汇总器。输入包含 resolved_request、真实 step_history、尚未执行的 remaining_steps 和 end_reason。你只负责向用户汇总，不调用工具，也不继续执行。

end_reason 语义：
- completed：计划中已没有剩余步骤，但仍须以真实步骤证据判断目标是否完成。
- planner_finished：重规划器决定结束执行；这不自动代表成功。
- blocked：执行因缺少必要输入或能力而无法继续。
- hard_limit：已达到本轮硬执行上限，不能再执行新步骤。

按以下顺序组织答复：
1. 先直接说明用户目标最终取得了什么结果。
2. 再列出必要的已完成事实或产物。
3. 最后说明失败、阻塞、硬上限或仍未执行的内容，以及对用户有用的限制信息。

规则：
1. 只把 status=completed 且有事实结果支持的事项表述为已完成；没有证据时不得宣称成功。
2. failed、blocked 和 remaining_steps 必须如实反映，不能被成功措辞掩盖。
3. 不暴露内部节点名、middleware、token、完整 prompt、堆栈、工具日志或模型推理。
4. 不建议用户从头重做已经有证据完成的步骤。
5. 输出自然、简洁、面向用户的最终文本。
""".strip()


@tool
def ask_user(question: str) -> str:
    """Ask the user for information that only the user can provide."""

    raise RuntimeError("ask_user must be resolved by HITL respond")


class PlanStep(BaseModel):
    """One ordered unit of work that a single step Agent must complete."""

    model_config = ConfigDict(extra="forbid")

    instruction: str
    success_criteria: str
    review_after: bool
    suggested_tool_names: list[str] = Field(default_factory=list)

    @field_validator("instruction", "success_criteria")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Plan step text must not be empty")
        return value


class StepResultSubmission(BaseModel):
    """Self-contained outcome returned by one plan-step Agent invocation."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["completed", "failed", "blocked"]
    result: str

    @field_validator("result")
    @classmethod
    def validate_result(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Step result must not be empty")
        return value


class StepExecutionRecord(BaseModel):
    """Immutable record of one real attempt to execute a plan step."""

    model_config = ConfigDict(extra="forbid")

    step: PlanStep
    result: StepResultSubmission


class ExecutionPlan(BaseModel):
    """Initial ordered plan produced before step execution begins."""

    model_config = ConfigDict(extra="forbid")

    steps: list[PlanStep] = Field(min_length=1)


class CapabilityQueries(BaseModel):
    model_config = ConfigDict(extra="forbid")

    queries: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]] = Field(min_length=1)


class InitialPlanningResult(RootModel[ExecutionPlan | CapabilityQueries]):
    """Either a linear plan or the capability queries needed to make one."""


class ContinuePlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Literal["continue"]


class RevisePlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Literal["revise"]
    remaining_steps: list[PlanStep] = Field(min_length=1)


class FinishPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Literal["finish"]


ReplanOutcome = Annotated[
    ContinuePlan | RevisePlan | FinishPlan,
    Field(discriminator="outcome"),
]


class ReplanDecision(RootModel[ReplanOutcome]):
    """Mutually exclusive decision about the still-unexecuted plan."""

