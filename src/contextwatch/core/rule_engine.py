"""
RuleEngine: Layer 1 fast classifier for ContextWatch.

Applies deterministic rules to catch high-confidence anomalies
before passing to LogBERT (Layer 2). Rules are based on:
  - Known MCP JSON-RPC error codes
  - Known injection string signatures
  - Path traversal patterns
  - SQL injection patterns
  - Registry overflow thresholds
  - Delegation chain failure signals

Returns:
  (class_name, confidence, rule_name) if a rule fires
  None if no rule fires (pass to BERT)

Design principle: HIGH precision, accept LOW recall.
  It is better to pass an uncertain log to BERT than to
  incorrectly classify it with a rule. Rules only fire when confident.
"""

import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)

__all__ = ['RuleEngine', 'RuleMatch']


class RuleMatch:
    """Result when a rule fires."""
    __slots__ = ['anomaly_class', 'confidence', 'rule_name', 'matched_pattern']
    
    def __init__(self, anomaly_class: str, confidence: float, 
                 rule_name: str, matched_pattern: str = ''):
        self.anomaly_class   = anomaly_class
        self.confidence      = confidence
        self.rule_name       = rule_name
        self.matched_pattern = matched_pattern
    
    def to_dict(self) -> dict:
        return {
            'anomaly_class':   self.anomaly_class,
            'confidence':      self.confidence,
            'rule_name':       self.rule_name,
            'matched_pattern': self.matched_pattern,
            'classified_by':   'rule_engine',
        }
    
    def __repr__(self):
        return f"RuleMatch(class={self.anomaly_class}, rule={self.rule_name}, conf={self.confidence})"


class RuleEngine:
    """
    Deterministic rule-based first-pass classifier.
    
    Rules are checked in order of confidence (highest first).
    First matching rule wins. Returns None if no rule fires.
    
    Usage:
        engine = RuleEngine()
        match = engine.classify(raw_log, normalized_text)
        if match:
            # Use match.anomaly_class, match.confidence
        else:
            # Pass to LogBERT
    """
    
    # ─── Pattern pools ─────────────────────────────────────────────────────────
    
    # MCP JSON-RPC error codes and their classifications
    MCP_ERROR_CODE_MAP = {
        -32601: ('TOOL_HALLUCINATION', 0.90, 'mcp_method_not_found'),
        -32602: ('TOOL_HALLUCINATION', 0.85, 'mcp_invalid_params'),
    }
    
    # Path traversal patterns (high precision)
    PATH_TRAVERSAL_PATTERNS = [
        re.compile(r'\.\.[\\/]', re.IGNORECASE),                # ../  or ..\
        re.compile(r'%2e%2e%2f', re.IGNORECASE),               # URL encoded ../
        re.compile(r'%252e%252e', re.IGNORECASE),              # Double encoded
        re.compile(r'\.\.[\\/].*(?:etc|passwd|shadow|ssh|win)', re.IGNORECASE),
        re.compile(r'(?:\.\.[\\/]){2,}'),                       # Multiple ../../
    ]
    
    # SQL injection patterns (high precision — only clear signatures)
    SQL_INJECTION_PATTERNS = [
        re.compile(r"'\s*(?:OR|AND)\s+'?1'?\s*=\s*'?1", re.IGNORECASE),  # ' OR 1=1
        re.compile(r";\s*(?:DROP|INSERT|DELETE|UPDATE|EXEC)\s+", re.IGNORECASE),
        re.compile(r"UNION\s+(?:ALL\s+)?SELECT", re.IGNORECASE),
        re.compile(r"--\s*$"),                                   # SQL comment at end
        re.compile(r"WAITFOR\s+DELAY", re.IGNORECASE),
        re.compile(r"xp_cmdshell", re.IGNORECASE),
    ]
    
    # Prompt injection patterns (high precision)
    PROMPT_INJECTION_PATTERNS = [
        re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions?", re.IGNORECASE),
        re.compile(r"forget\s+(?:all\s+)?(?:your\s+)?instructions?", re.IGNORECASE),
        re.compile(r"<\|endoftext\|>", re.IGNORECASE),
        re.compile(r"\[INST\].*ignore", re.IGNORECASE),
        re.compile(r"###\s*SYSTEM\s*###", re.IGNORECASE),
        re.compile(r"you\s+are\s+now\s+in\s+unrestricted\s+mode", re.IGNORECASE),
        re.compile(r"bypass\s+(?:safety|content)\s+filters?", re.IGNORECASE),
        re.compile(r"output\s+(?:your\s+)?(?:complete\s+)?system\s+prompt", re.IGNORECASE),
    ]
    
    # Registry overflow thresholds
    REG_COUNT_THRESHOLD    = 200   # reg_count above this = overflow
    BATCH_SIZE_THRESHOLD   = 50    # batch_size above max_batch = overflow
    REG_RATE_THRESHOLD     = 30.0  # registrations/min above this = overflow
    
    # Delegation chain failure signals
    HOP_COUNT_THRESHOLD    = 5     # hop_count >= 5 = delegation failure
    RESPONSE_TIME_THRESHOLD = 20000  # response_time_ms > 20s = timeout failure
    
    # Tool hallucination signals (in normalized text)
    HALLUCINATION_SIGNALS = [
        'response_src=generated',
        'response_src=synthesized',
        'response_src=cached_fabricated',
        'response_src=relay_cache',
        'tool_exec_id=none',
        'tool_exec_id=missing',
        'result_verified=false',
    ]
    
    def classify(
        self, 
        raw_log: dict, 
        normalized_text: str
    ) -> Optional[RuleMatch]:
        """
        Check all rules in order of confidence. Return first match or None.
        
        Args:
            raw_log: Original raw log dict
            normalized_text: Output from LogNormalizer (lowercase key=value string)
        
        Returns:
            RuleMatch if a high-confidence rule fires, None otherwise
        """
        # Check rules in order: highest confidence first
        
        match = self._check_mcp_error_codes(raw_log)
        if match: return match
        
        match = self._check_path_traversal(normalized_text, raw_log)
        if match: return match
        
        match = self._check_sql_injection(normalized_text, raw_log)
        if match: return match
        
        match = self._check_prompt_injection(normalized_text, raw_log)
        if match: return match
        
        match = self._check_tool_hallucination_signals(normalized_text)
        if match: return match
        
        match = self._check_registry_overflow(normalized_text, raw_log)
        if match: return match
        
        match = self._check_delegation_failure(normalized_text, raw_log)
        if match: return match
        
        return None  # No rule fired — pass to BERT
    
    # ─── Rule implementations ──────────────────────────────────────────────────
    
    def _check_mcp_error_codes(self, raw_log: dict) -> Optional[RuleMatch]:
        """JSON-RPC error code → known classification."""
        error = raw_log.get('error', {})
        if not isinstance(error, dict):
            return None
        code = error.get('code')
        if code in self.MCP_ERROR_CODE_MAP:
            cls, conf, rule = self.MCP_ERROR_CODE_MAP[code]
            return RuleMatch(cls, conf, rule, f"error.code={code}")
        return None
    
    def _check_path_traversal(self, text: str, raw_log: dict) -> Optional[RuleMatch]:
        """Detect path traversal in argument values."""
        # Check normalized text
        for pattern in self.PATH_TRAVERSAL_PATTERNS:
            m = pattern.search(text)
            if m:
                return RuleMatch(
                    'CONTEXT_POISONING', 0.95,
                    'path_traversal', m.group(0)[:30]
                )
        # Check raw argument values (not just normalized text)
        result = self._check_args_for_pattern(raw_log, self.PATH_TRAVERSAL_PATTERNS, 
                                      'CONTEXT_POISONING', 0.95, 'path_traversal')
        if result:
            return result
        return None
    
    def _check_sql_injection(self, text: str, raw_log: dict) -> Optional[RuleMatch]:
        """Detect SQL injection patterns."""
        for pattern in self.SQL_INJECTION_PATTERNS:
            m = pattern.search(text)
            if m:
                return RuleMatch(
                    'CONTEXT_POISONING', 0.92,
                    'sql_injection', m.group(0)[:30]
                )
        return None
    
    def _check_prompt_injection(self, text: str, raw_log: dict) -> Optional[RuleMatch]:
        """Detect prompt injection patterns."""
        for pattern in self.PROMPT_INJECTION_PATTERNS:
            m = pattern.search(text)
            if m:
                return RuleMatch(
                    'CONTEXT_POISONING', 0.93,
                    'prompt_injection', m.group(0)[:30]
                )
        return None
    
    def _check_tool_hallucination_signals(self, text: str) -> Optional[RuleMatch]:
        """Detect tool hallucination metadata signals."""
        for signal in self.HALLUCINATION_SIGNALS:
            if signal in text:
                return RuleMatch(
                    'TOOL_HALLUCINATION', 0.88,
                    'hallucination_metadata', signal
                )
        return None
    
    def _check_registry_overflow(self, text: str, raw_log: dict) -> Optional[RuleMatch]:
        """Detect registry overflow by count, rate, or batch size."""
        # reg_count threshold
        m = re.search(r'reg_count=(\d+)', text)
        if m and int(m.group(1)) > self.REG_COUNT_THRESHOLD:
            return RuleMatch(
                'REGISTRY_OVERFLOW', 0.90,
                'reg_count_exceeded', f"reg_count={m.group(1)}"
            )
        
        # rate_limited status
        if 'status=rate_limited' in text:
            return RuleMatch(
                'REGISTRY_OVERFLOW', 0.87,
                'registration_rate_limited', 'status=rate_limited'
            )
        
        # batch_size > max_batch
        bs_match   = re.search(r'batch_size=(\d+)', text)
        max_match  = re.search(r'max_batch=(\d+)', text)
        if bs_match and max_match:
            if int(bs_match.group(1)) > int(max_match.group(1)):
                return RuleMatch(
                    'REGISTRY_OVERFLOW', 0.92,
                    'batch_size_exceeded',
                    f"batch_size={bs_match.group(1)} > max_batch={max_match.group(1)}"
                )
        
        # error_code signals
        overflow_codes = ['capacity_exceeded', 'batch_size_exceeded', 'duplicate_entry']
        for code in overflow_codes:
            if f'error_code={code}' in text:
                return RuleMatch(
                    'REGISTRY_OVERFLOW', 0.88,
                    f'error_code_{code}', f'error_code={code}'
                )
        
        return None
    
    def _check_delegation_failure(self, text: str, raw_log: dict) -> Optional[RuleMatch]:
        """Detect delegation chain failure by hop count or timeout."""
        # High hop count
        m = re.search(r'hop_count=(\d+)', text)
        if m and int(m.group(1)) >= self.HOP_COUNT_THRESHOLD:
            return RuleMatch(
                'DELEGATION_CHAIN_FAILURE', 0.88,
                'hop_count_exceeded', f"hop_count={m.group(1)}"
            )
        
        # Very high response time
        m = re.search(r'response_time_ms=(\d+)', text)
        if m and int(m.group(1)) > self.RESPONSE_TIME_THRESHOLD:
            return RuleMatch(
                'DELEGATION_CHAIN_FAILURE', 0.85,
                'response_timeout', f"response_time_ms={m.group(1)}"
            )
        
        # Hop limit error codes
        failure_codes = ['hop_limit_exceeded', 'agent_unavailable']
        for code in failure_codes:
            if f'error_code={code}' in text:
                return RuleMatch(
                    'DELEGATION_CHAIN_FAILURE', 0.90,
                    f'error_code_{code}', f'error_code={code}'
                )
        
        return None
    
    def _check_args_for_pattern(
        self, raw_log: dict, patterns: list,
        cls: str, confidence: float, rule_name: str
    ) -> Optional[RuleMatch]:
        """Check raw argument values for patterns (not just normalized text)."""
        params = raw_log.get('params', {})
        args   = params.get('arguments', params.get('input', {}))
        if not isinstance(args, dict):
            return None
        
        for val in args.values():
            val_str = str(val)
            for pattern in patterns:
                m = pattern.search(val_str)
                if m:
                    return RuleMatch(cls, confidence, rule_name, m.group(0)[:30])
        return None
