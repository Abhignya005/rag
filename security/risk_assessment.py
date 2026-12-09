"""Risk level classification and isolation policy mapping."""

from __future__ import annotations

from config.security_config import RiskLevel, SecurityAction
from config.settings import AppSettings


def classify_risk_level(risk_score: float, settings: AppSettings) -> RiskLevel:
    """Classify a heuristic risk score into low, medium, or high risk."""
    if risk_score >= settings.risk_high_threshold:
        return RiskLevel.HIGH
    if risk_score >= settings.risk_medium_threshold:
        return RiskLevel.MEDIUM
    return RiskLevel.LOW


def determine_security_action(
    risk_level: RiskLevel,
    settings: AppSettings,
) -> SecurityAction:
    """
    Determine policy action for a classified chunk:
    - high -> quarantine
    - medium -> verify_or_exclude (excluded when medium_risk_policy == 'exclude')
    - low -> allow
    """
    if risk_level == RiskLevel.HIGH:
        return SecurityAction.QUARANTINE
    if risk_level == RiskLevel.MEDIUM:
        if settings.medium_risk_policy == "exclude":
            return SecurityAction.QUARANTINE
        return SecurityAction.VERIFY_OR_EXCLUDE
    return SecurityAction.ALLOW

