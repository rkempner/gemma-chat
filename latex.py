"""Terminal-friendly LaTeX preprocessing for streamed Markdown.

Rich's Markdown renderer ignores LaTeX entirely, so expressions like
`$$50 \\text{MM} \\times 12\\%$$` show up as literal source in the terminal.
Terminals can't render real math, but we can do a lot better by stripping
delimiters and substituting LaTeX commands with Unicode equivalents
(\\times -> ×, \\alpha -> α, \\text{MM} -> MM, etc.).
"""

import re


_SYMBOLS: dict[str, str] = {
    # Binary operators
    r"\times": "×",
    r"\cdot": "·",
    r"\div": "÷",
    r"\pm": "±",
    r"\mp": "∓",
    r"\ast": "∗",
    r"\star": "⋆",
    r"\circ": "∘",
    r"\bullet": "•",
    # Relations
    r"\leq": "≤",
    r"\le": "≤",
    r"\geq": "≥",
    r"\ge": "≥",
    r"\neq": "≠",
    r"\ne": "≠",
    r"\approx": "≈",
    r"\equiv": "≡",
    r"\sim": "~",
    r"\simeq": "≃",
    r"\cong": "≅",
    r"\propto": "∝",
    r"\ll": "≪",
    r"\gg": "≫",
    # Arrows
    r"\to": "→",
    r"\rightarrow": "→",
    r"\leftarrow": "←",
    r"\Rightarrow": "⇒",
    r"\Leftarrow": "⇐",
    r"\leftrightarrow": "↔",
    r"\Leftrightarrow": "⇔",
    r"\mapsto": "↦",
    r"\uparrow": "↑",
    r"\downarrow": "↓",
    # Big operators
    r"\sum": "Σ",
    r"\prod": "∏",
    r"\int": "∫",
    r"\oint": "∮",
    r"\partial": "∂",
    r"\nabla": "∇",
    # Set/logic
    r"\in": "∈",
    r"\notin": "∉",
    r"\ni": "∋",
    r"\subset": "⊂",
    r"\supset": "⊃",
    r"\subseteq": "⊆",
    r"\supseteq": "⊇",
    r"\cup": "∪",
    r"\cap": "∩",
    r"\emptyset": "∅",
    r"\forall": "∀",
    r"\exists": "∃",
    r"\neg": "¬",
    r"\land": "∧",
    r"\lor": "∨",
    r"\infty": "∞",
    # Misc
    r"\ldots": "…",
    r"\cdots": "⋯",
    r"\vdots": "⋮",
    r"\ddots": "⋱",
    r"\degree": "°",
    r"\angle": "∠",
    r"\perp": "⊥",
    r"\parallel": "∥",
    # Lowercase Greek
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\delta": "δ",
    r"\epsilon": "ε",
    r"\varepsilon": "ε",
    r"\zeta": "ζ",
    r"\eta": "η",
    r"\theta": "θ",
    r"\vartheta": "ϑ",
    r"\iota": "ι",
    r"\kappa": "κ",
    r"\lambda": "λ",
    r"\mu": "μ",
    r"\nu": "ν",
    r"\xi": "ξ",
    r"\pi": "π",
    r"\varpi": "ϖ",
    r"\rho": "ρ",
    r"\varrho": "ϱ",
    r"\sigma": "σ",
    r"\varsigma": "ς",
    r"\tau": "τ",
    r"\upsilon": "υ",
    r"\phi": "φ",
    r"\varphi": "ϕ",
    r"\chi": "χ",
    r"\psi": "ψ",
    r"\omega": "ω",
    # Uppercase Greek
    r"\Gamma": "Γ",
    r"\Delta": "Δ",
    r"\Theta": "Θ",
    r"\Lambda": "Λ",
    r"\Xi": "Ξ",
    r"\Pi": "Π",
    r"\Sigma": "Σ",
    r"\Upsilon": "Υ",
    r"\Phi": "Φ",
    r"\Psi": "Ψ",
    r"\Omega": "Ω",
    # Escaped specials -> literal
    r"\%": "%",
    r"\$": "$",
    r"\&": "&",
    r"\#": "#",
    r"\_": "_",
    r"\{": "{",
    r"\}": "}",
    # Spacing commands — just drop
    r"\,": " ",
    r"\:": " ",
    r"\;": " ",
    r"\!": "",
    r"\quad": "  ",
    r"\qquad": "    ",
    # Left/right delimiter scalers — drop the scaling command
    r"\left": "",
    r"\right": "",
}

# Longest-first so `\leq` is replaced before `\le`.
_SORTED_SYMBOLS = sorted(_SYMBOLS.items(), key=lambda kv: -len(kv[0]))


def _clean_math(src: str) -> str:
    """Convert a LaTeX math fragment into terminal-readable plain text."""
    # \text{X}, \mathrm{X}, \mathbf{X}, etc. -> just X
    src = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", src)
    src = re.sub(
        r"\\math(?:rm|bf|it|sf|tt|cal|bb|frak|scr)\s*\{([^{}]*)\}", r"\1", src
    )
    src = re.sub(r"\\operatorname\s*\{([^{}]*)\}", r"\1", src)

    # \frac{a}{b} -> (a)/(b)
    src = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1)/(\2)", src)
    # \sqrt{x} -> √(x); \sqrt[n]{x} -> ⁿ√(x) (best-effort)
    src = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"√(\1)", src)
    src = re.sub(r"\\sqrt\s*\[([^\[\]]*)\]\s*\{([^{}]*)\}", r"\1√(\2)", src)

    # Symbol substitutions — longest first.
    for latex, char in _SORTED_SYMBOLS:
        src = src.replace(latex, char)

    # Simple single-char super/subscripts: x^2 / x_n (leave multi-char braces alone).
    # After this pass, collapse ^{x} -> ^x and _{x} -> _x for short groups.
    src = re.sub(r"\^\{([^{}]{1,4})\}", r"^\1", src)
    src = re.sub(r"_\{([^{}]{1,4})\}", r"_\1", src)

    return src


_BLOCK_DOLLAR = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_BLOCK_BRACKET = re.compile(r"\\\[(.+?)\\\]", re.DOTALL)
_INLINE_PAREN = re.compile(r"\\\((.+?)\\\)", re.DOTALL)
# Inline $...$ on one line. We only transform if the content looks like LaTeX
# (contains a backslash) so plain currency like `$50 and $60` is left alone.
# Allow `\$` inside the content so math with escaped currency (e.g.
# `$\$6M \times 7 = \$42M$`) is recognized as one math region.
_INLINE_DOLLAR = re.compile(r"(?<!\\)\$((?:[^\$\n]|\\\$)+?)(?<!\\)\$")

# Fenced and inline code — we protect these from rewriting so user code that
# happens to contain `\times` or `\_` isn't mangled.
_FENCED_CODE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE = re.compile(r"`[^`\n]+`")
_SENTINEL = "\x00GCODE{}\x00"


def preprocess(text: str) -> str:
    """Replace LaTeX math in `text` with terminal-friendly Unicode text.

    Order matters: handle `$$...$$` and `\\[...\\]` (display math) before
    `\\(...\\)` (inline) before `$...$` (ambiguous with currency). Then do a
    final global pass for bare LaTeX commands (`\\alpha`, `\\text{…}`) emitted
    without math delimiters. Code regions are stashed and restored to avoid
    rewriting legitimate source.
    """
    stash: list[str] = []

    def _stash(m: re.Match[str]) -> str:
        stash.append(m.group(0))
        return _SENTINEL.format(len(stash) - 1)

    text = _FENCED_CODE.sub(_stash, text)
    text = _INLINE_CODE.sub(_stash, text)

    def _repl(m: re.Match[str]) -> str:
        return _clean_math(m.group(1)).strip()

    text = _BLOCK_DOLLAR.sub(_repl, text)
    text = _BLOCK_BRACKET.sub(_repl, text)
    text = _INLINE_PAREN.sub(_repl, text)

    def _dollar_repl(m: re.Match[str]) -> str:
        inner = m.group(1)
        if "\\" not in inner:
            return m.group(0)  # looks like currency, leave it
        return _clean_math(inner).strip()

    text = _INLINE_DOLLAR.sub(_dollar_repl, text)

    # Final pass: clean up bare LaTeX commands the model emitted without
    # delimiters, or residue from malformed delimiter pairs.
    text = _clean_math(text)

    # Restore code regions.
    text = re.sub(
        r"\x00GCODE(\d+)\x00", lambda m: stash[int(m.group(1))], text
    )
    return text
