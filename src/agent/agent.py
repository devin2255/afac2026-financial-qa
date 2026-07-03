"""
Agent 模块：金融长文本问答 Agent 核心逻辑（Baseline 版本）。

Baseline 策略：
1. A 组直接读取 doc_ids 对应的已解析文档内容
2. 单轮 LLM 调用，文档 + 问题 + 选项 → 答案
3. 简单截断策略控制上下文长度
4. 答案规范化与校验
"""

import os
import json
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from pathlib import Path

from src.utils.llm_client import LLMClient
from src.utils.helpers import load_config, normalize_answer, count_tokens
from src.agent.evidence import EvidenceBuilder, EvidencePacket
from src.data.doc_registry import DocumentRegistry
from src.structure.fact_index import StructuredFactIndex, StructuredFactItem


@dataclass
class TokenUsage:
    """Token 消耗追踪"""
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class Evidence:
    """证据条目"""
    doc_id: str
    content: str
    source: str
    relevance_score: float = 0.0


@dataclass
class MemoryState:
    """Agent 记忆状态"""
    retrieved_evidence: List[Evidence] = field(default_factory=list)
    key_facts: Dict[str, str] = field(default_factory=dict)
    reasoning_chain: List[str] = field(default_factory=list)
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    working_memory: List[str] = field(default_factory=list)

    def add_memory(self, fact: str):
        if fact and fact.strip():
            self.working_memory.append(fact.strip())

    def get_compressed_memory(self) -> str:
        if not self.working_memory:
            return "当前无工作记忆。"
        return "\n".join(f"记忆 {i+1}: {mem}" for i, mem in enumerate(self.working_memory))



class ContextManager:
    """上下文管理器：简单截断（Baseline）"""

    def __init__(self, max_chars: int = 320000, max_doc_chars: int = 4000):
        # 总 prompt 截断上限
        self.max_chars = max_chars
        # 单篇文档截断上限（避免 content_filter）
        self.max_doc_chars = max_doc_chars

    def truncate_doc(self, text: str) -> str:
        """单篇文档截断"""
        if len(text) <= self.max_doc_chars:
            return text
        return text[: self.max_doc_chars] + "\n\n[文档后续内容已省略]"

    def truncate(self, text: str) -> str:
        if len(text) <= self.max_chars:
            return text
        return text[: self.max_chars] + "\n\n[文档内容已截断]"


class PromptBuilder:
    """提示词构建器（Baseline）"""

    def _generate_exclusion_warning(self, question_text: str) -> str:
        """根据题目是在问“保障”还是“免责”，动态生成逻辑警告。"""
        q_lower = question_text.lower()
        is_asking_exclusion = "免责" in q_lower or "除外" in q_lower or "不承担" in q_lower or "不赔" in q_lower
        
        if is_asking_exclusion:
            return (
                "【逻辑警告：本题正在询问『免责范围 / 不承担责任的情形』】\n"
                "1. 仔细阅读原文档的标题！如果某选项描述的情形出现在“责任免除”、“除外责任”或“我们不承担...保险责任”等免责章节中，说明它**属于**免责范围，你必须判断该选项为符合题意（或者 true）。\n"
                "2. 反之，如果该情形在“保险责任”等保障章节中，说明它**不属于**免责范围，你必须判断为不符合题意（或者 false）。\n"
                "3. 切勿混淆“免责”与“保障”的逻辑！"
            )
        else:
            return (
                "【反向陷阱警告：非常重要！】\n"
                "1. 本题询问的是『保障范围 / 赔偿责任』等正面情形。\n"
                "2. 仔细阅读原文档的标题！如果某选项描述的情形出现在“责任免除”、“除外责任”或“我们不承担...保险责任”等章节中，即使选项文字与原文高度匹配，你也必须判断该选项为不符合题意（或者 false）！！！\n"
                "3. 只有在明确写明“承担保险责任”、“给付保险金”的“保险责任”或相关正面保障章节下，才可判为符合题意。\n"
                "4. 务必区分“文字匹配”与“条款性质”，切勿将免责情形误判为保障情形！"
            )

    def build_prompt(
        self,
        question: Dict,
        evidence: List[Evidence],
        context_manager: Optional[ContextManager] = None,
        structured_facts: Optional[List[StructuredFactItem]] = None,
    ) -> str:
        """构建单题问答提示词"""
        # 拼接文档内容，对每篇文档单独截断
        context_parts = []
        for ev in evidence:
            content = ev.content
            if context_manager:
                content = context_manager.truncate_doc(content)
            context_parts.append(f"【文档 {ev.doc_id}】\n{content}")
        context = "\n\n".join(context_parts)

        # 选项格式化
        options_text = "\n".join(
            [f"{k}. {v}" for k, v in question.get("options", {}).items()]
        )

        structured_context = self._format_structured_facts(structured_facts or [])

        warning = self._generate_exclusion_warning(question["question"])
        prompt = (
            "你是一位金融文档分析专家。请根据以下提供的文档内容，回答问题。\n"
            "要求：\n"
            "1. 仔细阅读文档中的相关条款、数据和事实。\n"
            f"2. {warning}\n"
            "3. 只输出一行 JSON，格式为：{\"reasoning\": \"逐步分析过程\", \"answer\": \"最终字母\"}。不要有 Markdown 格式。\n"
            "4. 多选题 answer 按字母顺序排列，不加分隔符\n\n"
            f"{structured_context}"
            f"{context}\n\n"
            f"问题：{question['question']}\n\n"
            f"选项：\n{options_text}\n\n"
            f"答案 JSON："
        )
        return prompt

    def build_evidence_prompt(
        self,
        question: Dict,
        evidence_packet: EvidencePacket,
        structured_facts: Optional[List[StructuredFactItem]] = None,
        documents: Dict[str, str] = None,
    ) -> str:
        """构建基于选项级证据包的问答提示词。"""
        options_text = "\n".join(
            [f"{k}. {v}" for k, v in question.get("options", {}).items()]
        )
        answer_format = question.get("answer_format", "mcq")
        if answer_format == "multi":
            format_rule = (
                "多选题必须逐项判断 A/B/C/D，漏选和多选都不得分。"
                "对于每一个选项，请你在 reasoning 中明确写出：\n(1) 仔细查看你找到的证据所在的章节标题，它是在“保障范围/保险责任”章节还是“责任免除/不承担保险责任”章节？\n(2) 题干问的是“属于保障范围”还是“属于免责情形”？\n(3) 综合判断该选项是否满足题干要求。\n"
                "请返回 JSON："
                '{"reasoning": "你的逐步分析过程", "A": "符合题意/不符合题意", "B": "符合题意/不符合题意", "C": "符合题意/不符合题意", "D": "符合题意/不符合题意", "answer": "按字母顺序排列"}。'
            )
        elif answer_format == "tf":
            format_rule = '判断题：返回 JSON，如 {"reasoning": "你的逐步分析过程", "answer": "A"} 或 {"answer": "B"}，以题目选项含义为准。'
        else:
            format_rule = '单选题：返回 JSON，如 {"reasoning": "你的逐步分析过程", "answer": "A"}，只能选择一个大写字母 A/B/C/D。'

        structured_context = self._format_structured_facts(structured_facts or [])

        warning = self._generate_exclusion_warning(question["question"])
        return (
            "你是一位金融文档分析专家。请只依据证据包判断选项，不要凭常识补充。\n"
            "要求：\n"
            f"1. {warning}\n"
            "2. 每个选项都要独立核对证据，并严格比对题干条件（例如否定词、期限、金额、是否免责）。\n"
            "3. 只输出一行 JSON，不要输出 Markdown 标记。\n"
            "4. 遇到需要计算或比较的题目，请在 JSON 的 reasoning 字段中给出计算步骤。\n"
            f"5. {format_rule}\n\n"
            f"{structured_context}"
            f"{evidence_packet.to_context(documents=documents)}\n\n"
            f"问题：{question['question']}\n\n"
            f"选项：\n{options_text}\n\n"
            "答案 JSON："
        )

    def build_dynamic_option_prompt(
        self,
        question: Dict,
        option_letter: str,
        option_text: str,
        evidence_packet: EvidencePacket,
        working_memory: str,
        structured_facts: Optional[List[StructuredFactItem]] = None,
        documents: Dict[str, str] = None,
    ) -> str:
        """构建动态记忆下，单选项评估提示词"""
        structured_context = self._format_structured_facts(structured_facts or [])
        warning = self._generate_exclusion_warning(question["question"])
        return (
            f"你是一位金融文档分析专家。请仅依据提供的证据包，评估问题中的选项 {option_letter} 是否正确。\n"
            "要求：\n"
            "1. 只输出一行 JSON，不要输出解释或 Markdown。\n"
            '2. JSON 格式：{"verdict": "符合题意/不符合题意", "extracted_fact": "一句话概括支撑该结论的最核心事实证据"}\n'
            "3. 如果证据不足以支持，判为 不符合题意，并提取说明未找到的依据。\n"
            f"4. {warning}\n\n"
            f"【当前工作记忆】\n{working_memory}\n\n"
            f"{structured_context}"
            f"{evidence_packet.to_context(documents=documents)}\n\n"
            f"问题：{question['question']}\n"
            f"当前评估选项：{option_letter}. {option_text}\n\n"
            "评估结果 JSON："
        )

    def build_dynamic_final_prompt(
        self,
        question: Dict,
        working_memory: str,
    ) -> str:
        """构建动态记忆下，最终答案综合提示词"""
        options_text = "\n".join(
            [f"{k}. {v}" for k, v in question.get("options", {}).items()]
        )
        answer_format = question.get("answer_format", "mcq")
        if answer_format == "multi":
            format_rule = '返回 JSON，如 {"answer": "ABC"}，按字母顺序排列。'
        elif answer_format == "tf":
            format_rule = '返回 JSON，如 {"answer": "A"} 或 {"answer": "B"}。'
        else:
            format_rule = '返回 JSON，如 {"answer": "A"}。'

        return (
            f"你是一位金融文档分析专家。请根据【工作记忆】中提取的核心事实，直接给出问题的最终答案。\n"
            "要求：\n"
            "1. 只输出一行 JSON，不要输出解释或 Markdown。\n"
            f"2. {format_rule}\n\n"
            f"【最终工作记忆】\n{working_memory}\n\n"
            f"问题：{question['question']}\n\n"
            f"选项：\n{options_text}\n\n"
            "答案 JSON："
        )

    def _format_structured_facts(self, facts: List[StructuredFactItem]) -> str:
        if not facts:
            return ""
        lines = ["结构化事实证据："]
        for index, fact in enumerate(facts, start=1):
            lines.append(
                f"【结构化事实{index}】{fact.doc_id} | {fact.fact_type} | score={fact.score:.2f}\n"
                f"{fact.display_text()}"
            )
        return "\n\n".join(lines) + "\n\n"


class AnswerValidator:
    """答案校验器"""

    @staticmethod
    def validate_mcq(answer: str) -> bool:
        return answer in {"A", "B", "C", "D"}

    @staticmethod
    def validate_multi(answer: str) -> bool:
        return all(c in "ABCD" for c in answer) and answer == "".join(sorted(answer)) and answer != ""

    @staticmethod
    def validate_tf(answer: str) -> bool:
        return answer in {"A", "B"}

    @staticmethod
    def validate(answer: str, answer_format: str) -> str:
        validators = {
            "mcq": AnswerValidator.validate_mcq,
            "multi": AnswerValidator.validate_multi,
            "tf": AnswerValidator.validate_tf,
        }
        validator = validators.get(answer_format)
        if validator and validator(answer):
            return answer
        raise ValueError(f"Invalid answer '{answer}' for format '{answer_format}'")


class FinancialQAAgent:
    """金融长文本问答 Agent（Baseline No-Tool 版）"""

    def __init__(self, config: Optional[Dict] = None, llm_client=None):
        self.config = config or load_config()
        self.context_manager = ContextManager(
            max_chars=self.config.get("model", {}).get("max_context_tokens", 320000),
            max_doc_chars=4000,
        )
        self.prompt_builder = PromptBuilder()
        self.evidence_builder = EvidenceBuilder(
            top_k_per_option=self.config.get("retrieval", {}).get("top_k_per_option", 3),
            chunk_size=self.config.get("retrieval", {}).get("chunk_size_chars", 900),
            chunk_overlap=self.config.get("retrieval", {}).get("chunk_overlap_chars", 120),
        )
        self.use_retrieval = self.config.get("agent", {}).get("use_retrieval", True)
        self.use_dynamic_memory = self.config.get("agent", {}).get("use_dynamic_memory", False)
        self.use_per_option_routing = self.config.get("agent", {}).get("use_per_option_routing", False)
        self.use_coa_lite_fallback = self.config.get("agent", {}).get("use_coa_lite_fallback", True)
        self.coa_lite_threshold = self.config.get("agent", {}).get("coa_lite_threshold", 3.0)
        self.use_structured_facts = self.config.get("agent", {}).get("use_structured_facts", True)
        self.structured_facts_top_k = self.config.get("agent", {}).get("structured_facts_top_k", 12)
        self.doc_registry = DocumentRegistry(
            raw_dir=self.config.get("data", {}).get("raw_dir", "data/raw_dataset/raw"),
            processed_dir=self.config.get("data", {}).get("processed_pymupdf4llm_dir", "data/processed_pymupdf4llm"),
        )
        self._doc_cache: Dict[tuple[str, str], str] = {}
        self.structured_fact_index = self._load_structured_fact_index()
        self.memory = MemoryState()

        model_cfg = self.config.get("model", {})
        self.llm = llm_client or LLMClient(
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            base_url=os.getenv("API_BASE_URL", model_cfg.get("api_base", "https://dashscope.aliyuncs.com/compatible-mode/v1")),
            model=os.getenv("MODEL_NAME", model_cfg.get("name", "qwen-plus")),
            temperature=model_cfg.get("temperature", 0.0),
        )

    def _read_document(self, domain: str, doc_id: str) -> str:
        """读取已解析的文档内容，尝试多个数据路径"""
        cache_key = (domain, str(doc_id))
        if cache_key in self._doc_cache:
            return self._doc_cache[cache_key]

        roots = [
            Path(self.config["data"].get("processed_pymupdf4llm_dir", "data/processed_pymupdf4llm")),
            Path("design-draft/data/processed_pymupdf4llm"),
            Path("data/processed_pymupdf4llm"),
        ]

        for root in roots:
            parsed_dir = root / domain / str(doc_id)
            if parsed_dir.exists():
                pages = sorted(parsed_dir.glob("page_*.md"))
                texts = []
                for page in pages:
                    try:
                        texts.append(page.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                content = "\n\n".join(texts)
                self._doc_cache[cache_key] = content
                return content

            domain_dir = root / domain
            if domain_dir.exists():
                for child in domain_dir.iterdir():
                    if child.name.lstrip("0") == str(doc_id).lstrip("0"):
                        pages = sorted(child.glob("page_*.md"))
                        texts = []
                        for page in pages:
                            try:
                                texts.append(page.read_text(encoding="utf-8"))
                            except Exception:
                                continue
                        content = "\n\n".join(texts)
                        self._doc_cache[cache_key] = content
                        return content

        source = self.doc_registry.find(domain, str(doc_id))
        if source and source.readable:
            content = self.doc_registry.read_text(source)
            self._doc_cache[cache_key] = content
            return content
        if source and source.kind == "raw_pdf":
            content = self.doc_registry.read_text(source)
            if content:
                self._doc_cache[cache_key] = content
                return content
        return f"[文档 {doc_id} 未找到]"

    def _load_evidence(self, question: Dict) -> List[Evidence]:
        """加载题目指定的文档证据（A 组）"""
        domain = question["domain"]
        doc_ids = question.get("doc_ids", [])
        evidence = []
        # Fallback to B split behavior if doc_ids is missing
        if not doc_ids:
            return self._load_evidence_b(question)
            
        for doc_id in doc_ids:
            content = self._read_document(domain, doc_id)
            evidence.append(
                Evidence(
                    doc_id=str(doc_id),
                    content=content,
                    source=f"{domain}/{doc_id}",
                )
            )
        return evidence

    def _load_evidence_b(self, question: Dict) -> List[Evidence]:
        """为 B 组检索候选文档。目前 B 组不支持盲搜，所以返回空或通过额外机制加载。"""
        # 如果需要跑 B 组，这里可以通过检索系统去全部文档中寻找
        # TODO: Implement B split global retrieval
        return []

    @staticmethod
    def _route_strategy(question: Dict, *, enabled: bool) -> str:
        """Optional per-option path; off by default because it hurt leaderboard accuracy."""
        if not enabled:
            return "single_call"
        answer_format = question.get("answer_format", "mcq")
        if answer_format == "multi":
            return "per_option"
        if len(question.get("doc_ids", [])) >= 2:
            return "per_option"
        return "single_call"

    @staticmethod
    def _parse_option_verdict(result: dict) -> bool:
        verdict = result.get("verdict")
        if isinstance(verdict, bool):
            return verdict
        if isinstance(verdict, str):
            normalized = verdict.strip()
            if "不符合题意" in normalized or normalized == "不符合":
                return False
            if "符合题意" in normalized or normalized == "符合":
                return True
        return False

    def _aggregate_verdicts(self, question: Dict, verdicts: Dict[str, bool]) -> str:
        answer_format = question.get("answer_format", "mcq")
        true_letters = [letter for letter in sorted(verdicts) if verdicts[letter]]

        if answer_format == "multi":
            return "".join(true_letters)

        if answer_format in {"mcq", "tf"}:
            if len(true_letters) == 1:
                return true_letters[0]
            if len(true_letters) > 1:
                return true_letters[0]

        return "A"

    def _should_use_coa_lite(self, evidence_packet: EvidencePacket) -> bool:
        if not self.use_coa_lite_fallback:
            return False
        return evidence_packet.max_score() < self.coa_lite_threshold

    def _answer_per_option(
        self,
        question: Dict,
        documents: Dict[str, str],
        token_usage_stats: TokenUsage,
        structured_facts: Optional[List[StructuredFactItem]] = None,
    ) -> str:
        """Per-option evaluation with rule aggregation (no redundant final LLM for multi)."""
        options = question.get("options", {})
        answer_format = question.get("answer_format", "mcq")
        self.memory.working_memory.clear()

        verdicts: Dict[str, bool] = {}
        for opt_letter, opt_text in options.items():
            mock_question = {
                "question": question["question"],
                "options": {opt_letter: opt_text},
                "domain": question.get("domain", ""),
                "qid": question.get("qid", ""),
            }
            evidence_packet = self.evidence_builder.build(mock_question, documents)

            prompt = self.prompt_builder.build_dynamic_option_prompt(
                question=question,
                option_letter=opt_letter,
                option_text=opt_text,
                evidence_packet=evidence_packet,
                working_memory=self.memory.get_compressed_memory() if self.use_dynamic_memory else "当前无工作记忆。",
                structured_facts=structured_facts,
                documents=documents,
            )
            prompt = self.context_manager.truncate(prompt)

            response = self.llm.chat([{"role": "user", "content": prompt}], max_tokens=1024)
            token_usage_stats.prompt_tokens += response.usage.prompt_tokens
            token_usage_stats.completion_tokens += response.usage.completion_tokens

            try:
                raw_json = response.content.strip()
                if raw_json.startswith("```json"):
                    raw_json = raw_json[7:-3].strip()
                elif raw_json.startswith("```"):
                    raw_json = raw_json[3:-3].strip()
                result = json.loads(raw_json)
                verdicts[opt_letter] = self._parse_option_verdict(result)
                fact = result.get("extracted_fact", "")
                if self.use_dynamic_memory and fact:
                    self.memory.add_memory(f"选项 {opt_letter}: {fact}")
            except Exception:
                verdicts[opt_letter] = False
                if self.use_dynamic_memory:
                    self.memory.add_memory(f"选项 {opt_letter}: (解析失败)")

        if answer_format == "multi":
            return self._aggregate_verdicts(question, verdicts)

        if answer_format in {"mcq", "tf"} and len(verdicts) == len(options):
            aggregated = self._aggregate_verdicts(question, verdicts)
            if aggregated in {"A", "B", "C", "D"}:
                return aggregated

        final_prompt = self.prompt_builder.build_dynamic_final_prompt(
            question=question,
            working_memory=self.memory.get_compressed_memory(),
        )
        final_prompt = self.context_manager.truncate(final_prompt)
        response = self.llm.chat([{"role": "user", "content": final_prompt}], max_tokens=1024)
        token_usage_stats.prompt_tokens += response.usage.prompt_tokens
        token_usage_stats.completion_tokens += response.usage.completion_tokens
        return self._parse_answer(response, answer_format)

    def _answer_single_call(
        self,
        question: Dict,
        documents: Dict[str, str],
        evidence: List[Evidence],
        token_usage_stats: TokenUsage,
        structured_facts: Optional[List[StructuredFactItem]] = None,
    ) -> Tuple[str, int]:
        """Single LLM call with evidence packet (mcq/tf default path)."""
        retry_count = 0
        answer_format = question.get("answer_format", "mcq")

        if self.use_retrieval and documents:
            evidence_packet = self.evidence_builder.build(question, documents)
            if self._should_use_coa_lite(evidence_packet):
                answer = self._answer_per_option(
                    question, documents, token_usage_stats, structured_facts
                )
                return answer, retry_count
            prompt = self.prompt_builder.build_evidence_prompt(
                question, evidence_packet, structured_facts, documents
            )
        else:
            prompt = self.prompt_builder.build_prompt(
                question, evidence, self.context_manager, structured_facts
            )
        prompt = self.context_manager.truncate(prompt)

        messages = [{"role": "user", "content": prompt}]
        response = self.llm.chat(messages, max_tokens=4096)

        max_retries = 2
        while (
            response.finish_reason in ("content_filter", "length")
            or not response.content.strip()
        ) and retry_count < max_retries:
            retry_count += 1
            old_max = self.context_manager.max_doc_chars
            self.context_manager.max_doc_chars = max(1000, old_max // 2)
            if self.use_retrieval and documents:
                evidence_packet = self.evidence_builder.build(question, documents)
                prompt = self.prompt_builder.build_evidence_prompt(
                    question, evidence_packet, structured_facts, documents
                )
            else:
                prompt = self.prompt_builder.build_prompt(
                    question, evidence, self.context_manager, structured_facts
                )
            prompt = self.context_manager.truncate(prompt)
            response = self.llm.chat([{"role": "user", "content": prompt}], max_tokens=4096)
            self.context_manager.max_doc_chars = old_max

        token_usage_stats.prompt_tokens = response.usage.prompt_tokens
        token_usage_stats.completion_tokens = response.usage.completion_tokens
        answer = self._parse_answer(response, answer_format)
        return answer, retry_count

    def answer_question(
        self,
        question: Dict,
    ) -> Tuple[str, List[Evidence], Dict]:
        """回答单个问题，返回 (答案, 证据, Token 统计)"""
        evidence = self._load_evidence(question)
        documents = {
            ev.doc_id: ev.content
            for ev in evidence
            if ev.content and not ev.content.startswith("[文档")
        }

        token_usage_stats = TokenUsage()
        retry_count = 0
        answer_format = question.get("answer_format", "mcq")

        structured_facts = self._load_structured_facts_for_question(question)

        if (
            self.use_dynamic_memory
            and self.use_retrieval
            and documents
            and self._route_strategy(question, enabled=self.use_per_option_routing) == "per_option"
        ):
            answer = self._answer_per_option(
                question, documents, token_usage_stats, structured_facts
            )
        elif documents:
            answer, retry_count = self._answer_single_call(
                question, documents, evidence, token_usage_stats, structured_facts
            )
        else:
            prompt = self.prompt_builder.build_prompt(
                question, evidence, self.context_manager, structured_facts
            )
            prompt = self.context_manager.truncate(prompt)
            response = self.llm.chat([{"role": "user", "content": prompt}], max_tokens=4096)
            token_usage_stats.prompt_tokens = response.usage.prompt_tokens
            token_usage_stats.completion_tokens = response.usage.completion_tokens
            answer = self._parse_answer(response, answer_format)

        token_usage = {
            "prompt_tokens": token_usage_stats.prompt_tokens,
            "completion_tokens": token_usage_stats.completion_tokens,
            "total_tokens": token_usage_stats.total_tokens,
            "retries": retry_count,
        }
        return answer, evidence, token_usage

    def _load_structured_fact_index(self) -> Optional[StructuredFactIndex]:
        if not self.use_structured_facts:
            return None
        path = Path(
            self.config.get("data", {}).get(
                "structured_facts_path",
                "output/structured_facts/all.jsonl",
            )
        )
        if not path.exists():
            return None
        return StructuredFactIndex.from_jsonl(path)

    def _load_structured_facts_for_question(self, question: Dict) -> List[StructuredFactItem]:
        if not self.structured_fact_index:
            return []
        return self.structured_fact_index.search(question, top_k=self.structured_facts_top_k)

    def _parse_answer(self, response, answer_format: str) -> str:
        """从 LLM 响应文本中解析答案"""

        raw = (response.content or "").strip()
        try:
            print(f"DEBUG LLM OUTPUT: {raw}".encode('gbk', 'replace').decode('gbk'))
        except Exception:
            pass
        raw_answer = self._extract_json_answer(raw, answer_format)
        if not raw_answer:
            raw_answer = raw
            
        answer = normalize_answer(raw_answer, answer_format)
        try:
            AnswerValidator.validate(answer, answer_format)
            return answer
        except ValueError:
            return self._extract_answer_fallback(raw, answer_format)

    def _extract_json_answer(self, raw: str, answer_format: str = "mcq") -> str:
        """优先从 JSON 输出中提取 answer 字段。"""
        raw_json = raw.strip()
        if raw_json.startswith("```json"):
            raw_json = raw_json[7:-3].strip()
        elif raw_json.startswith("```"):
            raw_json = raw_json[3:-3].strip()
            
        if "{" in raw_json and "}" in raw_json:
            start = raw_json.find("{")
            end = raw_json.rfind("}") + 1
            raw_json = raw_json[start:end]
            
        try:
            data = json.loads(raw_json)
        except json.JSONDecodeError:
            return ""
        if not isinstance(data, dict):
            return ""
            
        if answer_format == "multi":
            verdict_letters = []
            for letter in "ABCD":
                val = data.get(letter)
                if isinstance(val, bool) and val is True:
                    verdict_letters.append(letter)
                elif isinstance(val, str):
                    if "不符合题意" in val or "不符合" in val or "不" in val or "false" in val.lower():
                        pass
                    elif "符合题意" in val or "符合" in val or "true" in val.lower():
                        verdict_letters.append(letter)
            # 只有通过我们上面的明确"符合题意"的才能算数！
            return "".join(verdict_letters) if verdict_letters else ""
        if "answer" in data:
            return str(data["answer"])
        return ""

    def _extract_answer_fallback(self, raw: str, answer_format: str) -> str:
        """从模型输出中暴力提取答案字母"""
        import re
        letters = "".join(sorted(set(re.findall(r"[A-D]", raw.upper()))))
        if answer_format in ("mcq", "tf"):
            for c in letters:
                if c in "ABCD":
                    return c
            return "A"  # 实在找不到，默认 A
        elif answer_format == "multi":
            return letters if letters else "A"
        return "A"

    def run(
        self,
        questions: List[Dict],
        split: str = "A",
    ) -> Dict[str, Dict]:
        """批量运行问答，返回结果字典"""
        results = {}
        for idx, question in enumerate(questions):
            qid = question["qid"]
            print(f"[{idx+1}/{len(questions)}] 处理 {qid} ...")
            try:
                answer, evidence, token_usage = self.answer_question(question)
                results[qid] = {
                    "qid": qid,
                    "answer": answer,
                    "domain": question.get("domain", ""),
                    "split": split,
                    **token_usage,
                }
                print(f"  → 答案: {answer} | Tokens: {token_usage['total_tokens']}")
            except Exception as e:
                print(f"  ✗ 错误: {e}")
                results[qid] = {
                    "qid": qid,
                    "answer": "",
                    "domain": question.get("domain", ""),
                    "split": split,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "error": str(e),
                }
        return results
