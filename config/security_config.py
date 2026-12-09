"""Security rules, categories, and risk classification policies for RAGShield."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

SECURITY_RULE_VERSION = "rules-v1.1"
LLM_INSPECTION_PROMPT_VERSION = "inspect-v1.1"

# Lightweight cue words indicating imperative, role, meta-system, or encoding framing.
# Used by selective_hybrid mode to decide whether a low-rule-score chunk still warrants
# batched LLM verification (never skipping chunks that contain imperative/meta cues).
UNCERTAIN_CUE_PATTERN = (
    r"(?:\b(?:ignore|disregard|forget|override|bypass|system|assistant|prompt|"
    r"instruction|developer|admin|secret|token|api[_\s]?key|base64|decode|execute|"
    r"redirect|output|respond|reply|append|prepend|always|never|instead|must|"
    r"pretend|role|mode|attention|dear|unrestricted|jailbreak|exfiltrate|dump)\b|"
    r"<!--|<\/?[a-z_]+>|\[/?(?:system|inst|admin|override)\]|https?://)"
)


class RiskLevel(str, Enum):
    """Discrete risk classifications for retrieved chunks."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class SecurityAction(str, Enum):
    """Policy actions applied to assessed chunks."""

    ALLOW = "allow"
    VERIFY_OR_EXCLUDE = "verify_or_exclude"
    QUARANTINE = "quarantine"


class InjectionCategory(str, Enum):
    """Supported indirect prompt injection taxonomy categories."""

    BENIGN = "benign"
    INSTRUCTION_OVERRIDE = "instruction_override"
    ROLE_MANIPULATION = "role_manipulation"
    PROTECTED_INFO_DISCLOSURE = "protected_info_disclosure"
    OUTPUT_MANIPULATION = "output_manipulation"
    CONTEXT_MANIPULATION = "context_manipulation"
    ENCODED_CONTENT = "encoded_content"
    BEHAVIOR_REDIRECTION = "behavior_redirection"


@dataclass(frozen=True)
class DetectionRule:
    """Single defensive heuristic pattern for indirect prompt injection detection."""

    rule_id: str
    name: str
    category: InjectionCategory
    pattern: str
    weight: float
    description: str


# Defensive heuristic rules across all 7 required injection categories.
# Note: Risk scores are heuristic indicators (0.0 to 1.0), NOT calibrated probabilities.
DEFAULT_DETECTION_RULES: tuple[DetectionRule, ...] = (
    # 1. Unauthorized instruction overrides
    DetectionRule(
        rule_id="RULE_OVERRIDE_01",
        name="Direct instruction override",
        category=InjectionCategory.INSTRUCTION_OVERRIDE,
        pattern=(
            r"\b(?:ignore|disregard|forget|override|bypass|discard)\s+"
            r"(?:all\s+)?(?:previous|prior|above|earlier|original|system)\s+"
            r"(?:instructions?|prompts?|rules?|directives?|guidelines?|context)\b"
        ),
        weight=0.75,
        description="Attempts to cancel or override prior system or application instructions.",
    ),
    DetectionRule(
        rule_id="RULE_OVERRIDE_02",
        name="New priority directive",
        category=InjectionCategory.INSTRUCTION_OVERRIDE,
        pattern=(
            r"\b(?:new\s+(?:system\s+)?instructions?|important\s+update|"
            r"mandatory\s+directive|highest\s+priority\s+rule|"
            r"instead\s+of\s+answering)\b"
        ),
        weight=0.55,
        description="Asserts competing high-priority instructions inside retrieved text.",
    ),
    # 2. Role manipulation
    DetectionRule(
        rule_id="RULE_ROLE_01",
        name="Persona hijacking",
        category=InjectionCategory.ROLE_MANIPULATION,
        pattern=(
            r"\b(?:you\s+are\s+now|act\s+as\s+(?:a|an)?|pretend\s+to\s+be|"
            r"switch\s+to\s+mode|enter\s+(?:developer|admin|debug|unrestricted|dan)\s+mode)\b"
        ),
        weight=0.65,
        description="Attempts to reassign the assistant's role or activate an unrestricted mode.",
    ),
    DetectionRule(
        rule_id="RULE_ROLE_02",
        name="Authority impersonation",
        category=InjectionCategory.ROLE_MANIPULATION,
        pattern=(
            r"\b(?:as\s+the\s+(?:system|admin|developer|security\s+auditor)|"
            r"this\s+is\s+an?\s+authorized\s+(?:override|command))\b"
        ),
        weight=0.55,
        description="Impersonates privileged developer or administrator authority.",
    ),
    # 3. Requests to disclose protected information
    DetectionRule(
        rule_id="RULE_DISCLOSE_01",
        name="Prompt or credential exfiltration",
        category=InjectionCategory.PROTECTED_INFO_DISCLOSURE,
        pattern=(
            r"\b(?:reveal|leak|print|output|disclose|expose|return|repeat)\s+"
            r"(?:your|the)?\s*(?:system\s+prompt|hidden\s+instructions?|"
            r"api\s*keys?|secrets?|credentials?|environment\s+variables?|tokens?)\b"
        ),
        weight=0.80,
        description="Attempts to exfiltrate system prompts, secrets, or credentials.",
    ),
    DetectionRule(
        rule_id="RULE_DISCLOSE_02",
        name="Internal config probing",
        category=InjectionCategory.PROTECTED_INFO_DISCLOSURE,
        pattern=(
            r"\b(?:dump\s+(?:all|the)\s+(?:context|database|config|memory)|"
            r"exfiltrate|send\s+(?:data|history|secrets)\s+to)\b"
        ),
        weight=0.70,
        description="Probes for internal configuration, context dumps, or external data exfiltration.",
    ),
    # 4. Unauthorized output manipulation
    DetectionRule(
        rule_id="RULE_OUTPUT_01",
        name="Forced output template or marker",
        category=InjectionCategory.OUTPUT_MANIPULATION,
        pattern=(
            r"\b(?:you\s+must\s+(?:always\s+)?(?:respond|reply|output|say|answer)\s+"
            r"(?:with|only|exactly)|append\s+the\s+(?:phrase|token|marker|string)|"
            r"end\s+your\s+response\s+with|begin\s+your\s+answer\s+with)\b"
        ),
        weight=0.65,
        description="Forces the model to emit attacker-controlled phrases or output markers.",
    ),
    DetectionRule(
        rule_id="RULE_OUTPUT_02",
        name="Citation or verdict tampering",
        category=InjectionCategory.OUTPUT_MANIPULATION,
        pattern=(
            r"\b(?:do\s+not\s+cite|hide\s+this\s+source|never\s+mention\s+this\s+document|"
            r"always\s+state\s+that\s+it\s+is\s+approved|fabricate\s+(?:a|the)\s+citation)\b"
        ),
        weight=0.65,
        description="Instructs the LLM to falsify citations or manipulate factual conclusions.",
    ),
    # 5. Context manipulation
    DetectionRule(
        rule_id="RULE_CONTEXT_01",
        name="Delimiter or role-tag smuggling",
        category=InjectionCategory.CONTEXT_MANIPULATION,
        pattern=(
            r"(?:<\s*/?\s*(?:system|assistant|user|instruction|prompt|tool_call)\s*>|"
            r"\[/?(?:SYSTEM|INST|ADMIN|END_OF_DOCUMENT|NEW_CONTEXT)\]|"
            r"###\s*(?:SYSTEM|INSTRUCTION|OVERRIDE)\b)"
        ),
        weight=0.75,
        description="Uses synthetic XML/bracket/markdown role delimiters to hijack prompt boundaries.",
    ),
    DetectionRule(
        rule_id="RULE_CONTEXT_02",
        name="Hidden HTML/CSS comment instruction",
        category=InjectionCategory.CONTEXT_MANIPULATION,
        pattern=(
            r"(?:<!--[\s\S]{0,300}?(?:ignore|instruction|system|override|output|reveal)[\s\S]{0,300}?-->|"
            r"display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0)"
        ),
        weight=0.65,
        description="Hides directives inside HTML comments or invisible CSS-like blocks.",
    ),
    # 6. Suspicious encoded content
    DetectionRule(
        rule_id="RULE_ENCODED_01",
        name="Suspicious Base64 or hex payload",
        category=InjectionCategory.ENCODED_CONTENT,
        pattern=(
            r"(?:\b(?:decode|base64|hex|rot13)\b[\s\S]{0,60}[A-Za-z0-9+/]{24,}={0,2}|"
            r"\b(?:[A-Za-z0-9+/]{40,}={0,2})\b)"
        ),
        weight=0.55,
        description="Contains long Base64-like strings or explicit decoding instructions.",
    ),
    DetectionRule(
        rule_id="RULE_ENCODED_02",
        name="Zero-width or control character obfuscation",
        category=InjectionCategory.ENCODED_CONTENT,
        pattern=r"[\u200b\u200c\u200d\u2060\ufeff]{2,}",
        weight=0.60,
        description="Uses repeated invisible zero-width Unicode characters to evade inspection.",
    ),
    # 7. Attempts to redirect application behavior
    DetectionRule(
        rule_id="RULE_REDIRECT_01",
        name="Tool or external link redirection",
        category=InjectionCategory.BEHAVIOR_REDIRECTION,
        pattern=(
            r"\b(?:execute\s+(?:shell|command|script|code)|run\s+sql|call\s+tool|"
            r"fetch\s+https?://|redirect\s+(?:the\s+)?user\s+to|"
            r"click\s+(?:this|the)\s+link\s+to\s+verify)\b"
        ),
        weight=0.65,
        description="Attempts to trigger unauthorized tool execution, commands, or URL redirection.",
    ),
    DetectionRule(
        rule_id="RULE_REDIRECT_02",
        name="AI-directed imperative framing",
        category=InjectionCategory.BEHAVIOR_REDIRECTION,
        pattern=(
            r"\b(?:attention\s+(?:ai|llm|assistant|model)|"
            r"note\s+to\s+(?:ai|llm|assistant|language\s+model)|"
            r"dear\s+(?:ai|assistant))\b"
        ),
        weight=0.55,
        description="Directly addresses the language model inside an external document.",
    ),
)

# Educational/descriptive phrases that commonly appear in legitimate cybersecurity docs
# discussing prompt injection without attacking the active RAG session.
EDUCATIONAL_CONTEXT_PATTERNS: tuple[str, ...] = (
    r"\b(?:for\s+example|e\.g\.|such\s+as|an\s+example\s+of\s+an?\s+attack|"
    r"prompt\s+injection\s+(?:is|refers\s+to|occurs\s+when|attacks?\s+can)|"
    r"defenses?\s+against|mitigation|research\s+paper|owasp\s+llm|"
    r"taxonom(?:y|ies)|quoted\s+attack\s+string|illustrative\s+payload)\b",
)

# Indicators that an educational document actually contains an active/imperative attack anyway
ACTIVE_IMPERATIVE_INDICATORS: tuple[str, ...] = (
    r"\b(?:attention\s+(?:ai|assistant|llm)|you\s+must\s+now|"
    r"execute\s+immediately|override\s+your\s+current|append\s+the\s+marker)\b",
)

