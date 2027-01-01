"""``langstage-hermes`` CLI — subcommands + chat REPL + slash-command dispatch.

SPEC §16 reproduction. Built on ``click`` for the same hyphenated subcommand
grammar Hermes ships (``langstage-hermes chat``, ``... cron list``, ...).

Subcommands:

  - ``chat``             — interactive REPL with slash-command dispatch
  - ``tools``            — list registered toolsets + check status
  - ``skills``           — list / show / install / validate / audit
  - ``audit``            — log / show / diff / rollback (skill mutation history)
  - ``cron``             — list / create / delete / pause / resume / run-due / daemon
  - ``curator``          — status / run / pause / resume / pin / unpin
  - ``plugins``          — list / enable / disable
  - ``doctor``           — env + permissions sanity check

Top-level ``--show-config`` short-circuits and prints the resolved config
(SPEC §2.acceptance). When no subcommand is given the CLI prints ``--help``.

The ``chat`` command imports the agent module lazily — if ``langstage_hermes.agent``
isn't integrated yet, we print a helpful message instead of crashing so the
rest of the CLI surface remains usable during partial builds.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import re
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple, NoReturn

import click

from langstage_hermes.keyhint import describe_error, with_key_hint

# ── exit codes ─────────────────────────────────────────────────────
# The LangStage family scheme (core ADR 0007,
# https://github.com/dkedar7/langstage-core/blob/main/docs/adr/0007-family-exit-codes.md):
# 0 success / 1 failure / 2 paused on a human-in-the-loop interrupt / 64 usage error.
# Defined here rather than imported from langstage_core.cli so hermes doesn't need a
# newer core floor just for four integers.
EXIT_OK = 0
EXIT_FAIL = 1
EXIT_PAUSED = 2
EXIT_USAGE = 64


class _FamilyExitGroup(click.Group):
    """A click group whose usage errors exit 64, not click's 2 (which the family
    reserves for "paused"). Parsing of the root group happens in ``make_context``;
    every subcommand and nested group is parsed and run inside ``invoke``, so
    wrapping both covers every ``UsageError`` (``BadParameter``, ``NoSuchOption``,
    a missing argument, an explicit ``raise click.UsageError``)."""

    def make_context(self, *args: Any, **kwargs: Any) -> click.Context:
        try:
            return super().make_context(*args, **kwargs)
        except click.UsageError as e:
            e.exit_code = EXIT_USAGE
            raise

    def invoke(self, ctx: click.Context) -> Any:
        try:
            return super().invoke(ctx)
        except click.UsageError as e:
            e.exit_code = EXIT_USAGE
            raise


# ── BUILTIN_SLASH_COMMANDS ──────────────────────────────────────────
#
# Module-level so ``plugins.context.register_slash_command`` can detect
# collisions without circular-importing the rest of the CLI.

BUILTIN_SLASH_COMMANDS: dict[str, str] = {
    # v1 essentials (must ship — SPEC §16.2)
    "new": "Start a new conversation (clears messages, keeps config).",
    "reset": "Reset the agent state to a fresh session.",
    "compress": "Force-run context compression.",
    "stop": "Cancel the in-flight turn.",
    "help": "List available slash commands.",
    "quit": "Exit the chat REPL.",
    "exit": "Alias for /quit.",
    "model": "Switch model for subsequent turns: /model anthropic:claude-haiku-4-5",
    "config": "Show the resolved config.",
    "skills": "List/manage skills.",
    "cron": "List cron jobs; /cron <subcommand> runs `langstage-hermes cron <subcommand>`.",
    "curator": "Curator status; /curator pause|resume|run [--dry-run] act on it.",
    "memory": "View MEMORY.md / USER.md snapshots.",
    "tools": "List registered toolsets.",
    "toolsets": "Show toolsets; /toolsets disable|enable <name> changes them for this session.",
    "verbose": "Toggle verbose stream output.",
    "yolo": "Toggle auto-approval of dangerous tool calls.",
    "reload": "Reload plugins / config from disk.",
    # v2 nice-to-haves: stub-only (print a one-liner).
    "rollback": "Rewind to a prior turn (v2).",
    "snapshot": "Save a state snapshot (v2).",
    "queue": "View the input queue (v2).",
    "steer": "Inject a steering message (v2).",
    "voice": "Toggle voice I/O (v2).",
    "skin": "Switch UI skin (v2).",
    "insights": "Show session insights (v2).",
}


# ── banner ─────────────────────────────────────────────────────────
# Pre-rendered FIGlet (font: small) for "hermes". Hard-coded rather than
# generated at startup so we don't pull in pyfiglet as a runtime dep,
# don't pay the render cost on every invocation, and don't risk a font
# lookup failing on a stripped install. Width: 28 cols, height: 4 lines
# — fits any terminal that can run a CLI at all.
_BANNER_ASCII = r""" _
| |_  ___ _ _ _ __  ___ ___
| ' \/ -_) '_| '  \/ -_|_-<
|_||_\___|_| |_|_|_\___/__/"""


def _print_banner(*, tagline: str | None = None) -> None:
    """Render the splash banner — cyan ASCII art over a dim tagline + version.

    Called from the chat REPL on startup and from the bare ``langstage-hermes``
    invocation (above the help text). Skipped silently if stdout isn't a TTY
    so piped invocations stay clean (``langstage-hermes --version | grep``,
    test harnesses, etc.).
    """
    try:
        is_tty = sys.stdout.isatty()
    except Exception:
        is_tty = False
    if not is_tty:
        return
    from langstage_hermes import __version__

    click.echo(click.style(_BANNER_ASCII, fg="cyan", bold=True))
    # ASCII separators — middle-dot looks nicer but mojibakes in cp1252
    # terminals (Windows default before sys.stdout.reconfigure runs).
    sub = tagline or "reflection | skills | memory"
    click.echo(click.style(f"  {sub}  |  v{__version__}", fg="bright_black"))
    click.echo()


def _shorten_path(p: str, *, max_len: int = 56) -> str:
    """Trim long absolute paths to fit on one line — keeps the head + tail,
    ellipsises the middle. Pure cosmetic; never used for any lookup."""
    if len(p) <= max_len:
        return p
    keep = (max_len - 3) // 2
    return f"{p[:keep]}...{p[-keep:]}"


def _instantiate_factory(target: Any, cfg: Any) -> Any:
    """Call a spec-loaded or built-in factory, falling back to bare call.

    The built-in factory is ``create_hermes_agent(cfg)``. User factories
    loaded via LANGSTAGE_AGENT_SPEC may not accept a config arg — they
    might be a zero-arg ``def make_graph(): ...`` or a partial. Try
    cfg-aware first, fall back to bare on TypeError. Anything else
    propagates (so a real bug in the factory body still surfaces).
    """
    try:
        return target(cfg)
    except TypeError as e:
        # The TypeError must come from the *signature* mismatch, not
        # from some downstream code that happens to raise TypeError.
        # Heuristic: cfg-rejecting signatures fail with "positional
        # arguments" / "unexpected keyword". If the message doesn't
        # match those patterns, re-raise — it was a real bug.
        msg = str(e).lower()
        if "positional argument" in msg or "unexpected keyword" in msg or "takes 0" in msg:
            return target()
        raise


def _print_chat_context(
    *,
    cfg: Any,
    workspace: Any,
    session_id: str,
    agent: Any,
    agent_source: str = "builtin",
    spec: str | None = None,
) -> None:
    """Print the per-session config block below the banner.

    Surfaces *what's actually being rendered* — the model, workspace,
    HERMES_HOME, session id, and the agent (factory or graph) loaded
    for this session. The historical chat startup printed just the
    session id, which left a user staring at a prompt with no way to
    tell which model they were burning credits on or where their
    state.db would land.

    Args:
        agent_source: ``"spec"`` if the agent was loaded from a spec
            (``-a`` flag, ``LANGSTAGE_AGENT_SPEC`` / legacy
            ``DEEPAGENT_AGENT_SPEC`` env, or the ``[agent] spec`` TOML
            field), ``"builtin"`` otherwise. Drives the framing of the
            ``spec`` row — when spec is *consumed* we drop the "advisory"
            annotation; when spec is *set but ignored* (e.g., on the bare
            invocation help path) the annotation reminds the user it's
            only advisory there.
        spec: The effective spec string to display (from any layer,
            incl. TOML). When ``None`` we fall back to the env vars, so
            a TOML-sourced spec is still surfaced (gh #85) without the
            row vanishing when the spec came from a file rather than env.
    """
    try:
        is_tty = sys.stdout.isatty()
    except Exception:
        is_tty = False
    if not is_tty:
        return

    # The "agent" surfaced here is whatever _resolve_agent returned —
    # either the built-in factory or the spec target. Render its import
    # path so the user knows what they're talking to.
    if callable(agent) and hasattr(agent, "__name__"):
        agent_qualname = f"{getattr(agent, '__module__', '?')}.{agent.__name__}"
    else:
        agent_qualname = f"{type(agent).__module__}.{type(agent).__name__}"

    # Model: prefer explicit override on cfg, fall back to default.
    # When the agent comes from a spec it holds its own model binding;
    # showing cfg.model_default would be misleading, so we annotate.
    model_id_raw = getattr(cfg, "model_default", None) or "(default: anthropic:claude-sonnet-4-5-20250929)"
    if agent_source == "spec":
        model_id = f"{model_id_raw}  (cfg default -- the spec graph owns its actual model)"
    else:
        model_id = str(model_id_raw)

    rows: list[tuple[str, str]] = [
        ("agent", agent_qualname),
        ("model", model_id),
    ]
    aux = _aux_model_to_check(getattr(cfg, "model_aux", None), str(model_id_raw)) if agent_source != "spec" else None
    if aux:
        # The reflection review runs on it; verify/doctor show it too (gh #189).
        rows.append(("aux model", aux))
    rows += [
        ("workspace", _shorten_path(str(workspace))),
        ("home", _shorten_path(str(getattr(cfg, "hermes_home", "(unset)")))),
        ("session", session_id),
    ]
    if spec is None:
        spec = os.environ.get("LANGSTAGE_AGENT_SPEC") or os.environ.get("DEEPAGENT_AGENT_SPEC")
    if spec:
        # Spec consumed → no advisory annotation; the spec (env or TOML) is
        # doing work. Spec set but not consumed (e.g., bare invocation that
        # bypassed _resolve_agent) → keep the advisory annotation so
        # the user knows the value isn't shaping this output.
        if agent_source == "spec":
            rows.append(("spec", f"{spec}  (active)"))
        else:
            rows.append(("spec", f"{spec}  (advisory -- built-in agent used here)"))

    label_w = max(len(k) for k, _ in rows)
    for label, value in rows:
        line = f"  {label:<{label_w}} : {value}"
        click.echo(click.style(line, fg="bright_black"))
    click.echo()


# ── helpers ────────────────────────────────────────────────────────


def _load_config() -> Any:
    """Resolve ``HermesConfig`` (caught here so subcommands stay clean)."""
    from langstage_hermes.config import HermesConfig

    return HermesConfig.resolve()


def _configured_hermes_home() -> Path | None:
    """The ``HERMES_HOME`` the user *explicitly* set via env, or ``None``.

    The override arm of :func:`config.hermes_home` (``LANGSTAGE_HERMES_HOME``,
    then ``HERMES_HOME``, then legacy ``DEEPAGENT_HERMES_HOME``; gh #145). Returns ``None`` when none is set, i.e. when
    ``hermes_home()`` would fall back to the implicit default
    (``~/.langstage-hermes``). ``demo`` uses this to decide whether to record
    into the user's real store (they signalled a persistent home) or a throwaway
    (a bare ``demo`` must not litter the default home) — the gh #88 fix that makes
    the documented ``demo`` -> ``search`` loop actually close.
    """
    from langstage_hermes.config import hermes_home_override

    override = hermes_home_override()
    return Path(override) if override else None


def _preflight_model_key(model_for_run: str, *, suggest_verify: bool = False, qualifier: str = "") -> None:
    """Provider-aware API-key preflight shared by ``verify`` and ``chat``.

    If the configured model's provider key is missing, print the same clean,
    colored guidance ``verify``/``doctor`` give and exit 1 — instead of leaking a
    raw provider exception mid-REPL on the ``anthropic:*`` path or a bare
    ``Missing credentials`` at build on the ``openai:*`` path the way ``chat``
    used to (gh #76). Factored out of ``verify``'s "(3) model API key sanity"
    gate so the two commands can't drift. ``suggest_verify`` appends a pointer to
    the full preflight, used at ``chat`` startup.

    ``qualifier`` (e.g. ``"aux "``) names *which* model the message is about, so
    the aux-model preflight reads ``aux model is anthropic:* but ...``. Without it,
    a user on the documented mixed-provider path (an ``openai:*`` main model with
    its key set + the default ``anthropic:*`` aux missing ``ANTHROPIC_API_KEY``)
    reads a bare ``model is anthropic:*`` failure two lines under an ``openai:*``
    main-model row and thinks their (fine) main model is at fault (gh #103).
    Mirrors ``_doctor_report_model_key``'s ``label`` qualifier so ``verify`` and
    ``doctor`` name the aux model identically and can't drift.
    """
    if model_for_run.startswith("anthropic:") and not os.getenv("ANTHROPIC_API_KEY"):
        msg = f"{qualifier}model is anthropic:* but ANTHROPIC_API_KEY not set"
    elif model_for_run.startswith("openai:") and not (os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY")):
        msg = f"{qualifier}model is openai:* but neither OPENAI_API_KEY nor OPENROUTER_API_KEY set"
    else:
        return
    click.echo(click.style(f"  ✗ {msg}", fg="red"))
    if suggest_verify:
        click.echo(click.style("    run `langstage-hermes verify` or `doctor` for a full preflight", fg="yellow"))
    sys.exit(EXIT_FAIL)


def _required_key_detail(model_for_run: str, *, qualifier: str = "") -> str | None:
    """The missing-required-key message for a model, or ``None`` when the key is
    present / not required.

    Same provider-aware logic and phrasing as ``_preflight_model_key``, but PURE
    (no print, no ``sys.exit``) so ``verify --json`` can record the key status as
    a structured check instead of hard-exiting mid-report (gh #108).
    """
    if model_for_run.startswith("anthropic:") and not os.getenv("ANTHROPIC_API_KEY"):
        return f"{qualifier}model is anthropic:* but ANTHROPIC_API_KEY not set"
    if model_for_run.startswith("openai:") and not (os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY")):
        return f"{qualifier}model is openai:* but neither OPENAI_API_KEY nor OPENROUTER_API_KEY set"
    return None


_MEMORY_PROVIDER_FIX = (
    "fix the name in [memory] provider (or LANGSTAGE_HERMES_MEMORY_PROVIDER), or leave it empty "
    "to turn the notes provider off; `langstage-hermes tools --toolset memory` shows what the agent gets"
)


def _memory_provider_check(cfg: Any) -> tuple[bool, str] | None:
    """``(ok, detail)`` for ``memory.provider``, or ``None`` when it isn't set (gh #263)."""
    name = getattr(cfg, "memory_provider", "") or ""
    if not name:
        return None
    from langstage_hermes.tools.toolsets import memory_provider_problem

    problem = memory_provider_problem(cfg)
    return (False, problem) if problem else (True, f"{name} (registered)")


def _aux_model_to_check(model_aux: str | None, model_for_run: str) -> str | None:
    """The aux model id when it needs its own key check: set and not the main model."""
    aux = (model_aux or "").strip()
    return aux if aux and aux != model_for_run else None


def _warn_aux_model_key(model_aux: str | None, model_for_run: str) -> None:
    """``chat``'s check of the aux model's key: the one ``verify``/``doctor`` run (gh #189).

    The reflection review (skill and memory creation) runs on ``model_aux``, and
    ``--model`` overrides only the main model, so ``chat --model openai:...`` with no
    ``ANTHROPIC_API_KEY`` still has the default ``anthropic:*`` aux model. When the
    review then fails, ``reflection.py`` only logs it, so this startup line is the one
    place the user is told. A warning, not an exit: chatting itself works.
    """
    aux = _aux_model_to_check(model_aux, model_for_run)
    detail = _required_key_detail(aux, qualifier="aux ") if aux else None
    if detail is None:
        return
    lost = "skill and memory creation will fail, and long conversations will be compressed without a summary"
    click.echo(click.style(f"  ! {detail}: {lost}", fg="yellow"), err=True)
    click.echo(
        click.style(
            "    set LANGSTAGE_HERMES_MODEL_AUX (or [model] aux_model) to a model you have a key for",
            fg="yellow",
        ),
        err=True,
    )


class _ProviderPkg(NamedTuple):
    """How a model-id prefix maps to the package that makes it work.

    ``module`` is the importable module name (what ``find_spec`` takes);
    ``install`` is the command WE document for getting it — the hermes extra
    where one exists, so we never point a user at a raw langchain distribution
    the README doesn't mention; ``label`` names the provider family for the
    human-readable install line.
    """

    module: str
    install: str
    label: str


# Single source of truth for provider → package/extra, shared by ``chat``,
# ``verify`` and ``doctor``. Three divergent copies of this mapping is exactly
# how gh #78 survived the #41/#76 fixes — every command that talks about a
# missing provider package must read it from here. Keyed by model-id prefix and
# scoped to the providers hermes actually ships a build path for: ``openai:*``
# lives behind the ``[openai]`` extra, ``anthropic:*`` is a base dependency (so
# its hint is the plain package — there is no hermes extra to name).
_PROVIDER_PACKAGES: dict[str, _ProviderPkg] = {
    "openai:": _ProviderPkg("langchain_openai", 'pip install "langstage-hermes[openai]"', "OpenAI-compatible"),
    "anthropic:": _ProviderPkg("langchain_anthropic", "pip install langchain-anthropic", "Anthropic"),
}


def _provider_package(model_for_run: str) -> _ProviderPkg | None:
    """The provider package entry for a model id, or ``None`` if unknown.

    An unknown/custom prefix (``ollama:``, a bare model name, ...) returns
    ``None`` — we assert nothing about providers we don't ship a path for.
    """
    for prefix, entry in _PROVIDER_PACKAGES.items():
        if model_for_run.startswith(prefix):
            return entry
    return None


def _langchain_provider_package(model_for_run: str) -> _ProviderPkg | None:
    """The provider package LangChain itself maps a model prefix to, for ``doctor``.

    ``_PROVIDER_PACKAGES`` only covers the providers hermes ships a path for, so
    ``doctor`` used to assert nothing about ``ollama:``, ``google_genai:``,
    ``groq:`` and the rest, and passed a setup ``verify`` then failed with an
    ``ImportError`` (gh #236). ``init_chat_model`` resolves those prefixes from
    ``langchain.chat_models.base._BUILTIN_PROVIDERS`` (``prefix -> (module, class,
    ...)``). That attribute is private, so the lookup is guarded: if it's missing
    or shaped differently we return ``None`` and assert nothing, as before. A bare
    model name (no ``prefix:``) and a prefix LangChain doesn't know also return
    ``None``. There's no hermes extra for these providers, so the hint is the
    LangChain distribution itself (``langchain_ollama`` -> ``langchain-ollama``).
    """
    if ":" not in model_for_run:
        return None
    prefix = model_for_run.split(":", 1)[0].strip()
    if not prefix:
        return None
    try:
        from langchain.chat_models import base as _lc_base

        entry = getattr(_lc_base, "_BUILTIN_PROVIDERS", {}).get(prefix)
        module = entry[0] if isinstance(entry, tuple) and entry else None
    except Exception:
        return None
    if not isinstance(module, str) or not module:
        return None
    top = module.split(".", 1)[0]
    return _ProviderPkg(top, f"pip install {top.replace('_', '-')}", f"{prefix}:*")


def _doctor_provider_package(model_for_run: str) -> _ProviderPkg | None:
    """hermes' own entry first (its extras win), then LangChain's map (gh #236)."""
    return _provider_package(model_for_run) or _langchain_provider_package(model_for_run)


def _missing_provider_install_line(model_for_run: str, exc: BaseException) -> str | None:
    """Install guidance when ``exc`` is the model's provider package being absent.

    langchain raises its own ``ImportError`` naming the *distribution* it wants
    (``pip install langchain-openai``), which contradicts the README's documented
    ``pip install "langstage-hermes[openai]"`` (gh #78). Callers append the line
    this returns so the user is pointed at the supported install path instead.

    Returns ``None`` when the failure isn't a missing provider package, so an
    unrelated build error never gets a misleading "install the extra" hint. The
    exception text is checked first (it names the distribution even on a machine
    where the package IS importable — e.g. a simulated failure), with a real
    importability check as the fallback for when langchain rewords its message.
    """
    if not isinstance(exc, ImportError):
        return None
    entry = _provider_package(model_for_run)
    if entry is None:
        return None
    text = str(exc)
    hit = entry.module in text or entry.module.replace("_", "-") in text
    if not hit:
        try:
            hit = importlib.util.find_spec(entry.module) is None
        except (ImportError, ValueError):
            hit = True
    if not hit:
        return None
    return f"for {entry.label} models install: {entry.install}"


def _model_scheme(model: str) -> str:
    """The provider scheme of a model id (the part before ``:``).

    ``"openai:openai/gpt-4o-mini"`` → ``"openai"``, ``"anthropic:claude-…"`` →
    ``"anthropic"``. Used by ``doctor`` to decide whether ``model_aux`` needs its
    own key row: an aux model on the SAME scheme as the main model shares the same
    key check (already reported), so only a DIFFERENT-provider aux is surfaced —
    exactly the mixed-provider gap #96 is about.
    """
    return model.split(":", 1)[0] if ":" in model else model


def _doctor_report_model_key(model_for_run: str, *, label: str, as_json: bool = False) -> tuple[bool, list[dict[str, Any]]]:
    """Report one model's id + provider-aware API-key status, ``doctor``-style.

    Shared by the main model and the aux model (the reflection review subagent's
    model) so both get the identical provider→key check and can't drift (gh #96).
    ``label`` is ``"model"`` or ``"model (aux)"``; the missing-key line repeats the
    ``aux`` qualifier so a missing aux key reads distinctly from a missing main one.

    Returns ``(key_missing, checks)``: ``key_missing`` is ``True`` when a
    *required* provider key is missing, so ``doctor`` can exit non-zero to match
    ``verify`` (exit 1) and its own missing-provider-package path — a visible
    ``✗``/failure diagnostic must not coexist with a clean exit (gh #104). An
    unknown/custom provider has no required key, so it returns ``False``.
    ``checks`` is the structured pair (a ``model`` check + an ``api_key`` check)
    that feeds ``doctor --json`` (gh #108); the human lines are printed unless
    ``as_json`` is set, so the two renders share one source of truth.
    """
    qualifier = "aux " if "aux" in label else ""
    aux = "aux" in label
    model_key_name = "model_aux" if aux else "model"
    api_key_name = "api_key_aux" if aux else "api_key"

    def _echo(line: str) -> None:
        if not as_json:
            click.echo(line)

    _echo(f"  {label}: {model_for_run or '(unresolved)'}")
    model_check = {"name": model_key_name, "ok": bool(model_for_run), "detail": model_for_run or "(unresolved)"}

    if model_for_run.startswith("openai:"):
        if os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY"):
            _echo("  OPENAI_API_KEY / OPENROUTER_API_KEY: set")
            return False, [model_check, {"name": api_key_name, "ok": True, "detail": "OPENAI_API_KEY / OPENROUTER_API_KEY set"}]
        _echo(f"  OPENAI_API_KEY / OPENROUTER_API_KEY: not set (required for the configured {qualifier}openai:* model)")
        key_check = {
            "name": api_key_name,
            "ok": False,
            "detail": "OPENAI_API_KEY / OPENROUTER_API_KEY not set",
            "hint": "export OPENAI_API_KEY=… (or OPENROUTER_API_KEY=…)",
        }
        return True, [model_check, key_check]
    elif model_for_run.startswith("anthropic:"):
        if os.getenv("ANTHROPIC_API_KEY"):
            _echo("  ANTHROPIC_API_KEY: set")
            return False, [model_check, {"name": api_key_name, "ok": True, "detail": "ANTHROPIC_API_KEY set"}]
        _echo(f"  ANTHROPIC_API_KEY: not set (required for the configured {qualifier}anthropic:* model)")
        key_check = {
            "name": api_key_name,
            "ok": False,
            "detail": "ANTHROPIC_API_KEY not set",
            "hint": "export ANTHROPIC_API_KEY=…",
        }
        return True, [model_check, key_check]
    elif ":" in model_for_run and _model_scheme(model_for_run) != "openrouter":
        # A provider prefix hermes doesn't know the key variable for (ollama:,
        # google_genai:, groq:, ...). Don't list ANTHROPIC/OPENAI/OPENROUTER keys
        # here: a set OPENROUTER_API_KEY next to google_genai:* read as a passing
        # key check for a key that model never uses (gh #236).
        scheme = _model_scheme(model_for_run)
        _echo(f"  API key: not checked for {scheme}:* models (set the key that provider needs)")
        return False, [model_check, {"name": api_key_name, "ok": True, "detail": f"not checked for {scheme}:* models"}]
    else:
        # A bare model name (init_chat_model infers the provider) or openrouter:* —
        # report present keys without asserting one.
        present = []
        for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
            if os.getenv(var):
                _echo(f"  {var}: set")
                present.append(var)
        detail = f"{', '.join(present)} set" if present else "no required key for this provider scheme"
        return False, [model_check, {"name": api_key_name, "ok": True, "detail": detail}]


def _try_import_agent() -> tuple[Any | None, str | None]:
    """Lazy-import the built-in agent module; return (factory, error_message)."""
    try:
        agent_mod = importlib.import_module("langstage_hermes.agent")
    except ImportError as e:
        return None, (f"Agent module not yet integrated (import error: {e}). Run 'pytest' to verify subsystems work.")
    factory = getattr(agent_mod, "create_hermes_agent", None) or getattr(agent_mod, "graph", None)
    if factory is None:
        return None, (
            "langstage_hermes.agent loaded but exposes neither create_hermes_agent "
            "nor a 'graph' symbol. CLI cannot start an agent yet."
        )
    return factory, None


def _effective_agent_spec(cli_spec: str | None, config_spec: str | None = None) -> str | None:
    """The agent spec to load, in documented precedence order.

    ``-a/--agent`` flag  >  ``LANGSTAGE_AGENT_SPEC`` env (legacy
    ``DEEPAGENT_AGENT_SPEC``)  >  ``config_spec`` (the resolved
    ``[agent] spec`` TOML field, i.e. ``cfg.agent_spec``)  >  ``None``
    (built-in default). This is the single place the ``chat`` precedence
    is expressed, so ``_resolve_agent`` and the context block can't drift
    (gh #85).
    """
    return cli_spec or os.environ.get("LANGSTAGE_AGENT_SPEC") or os.environ.get("DEEPAGENT_AGENT_SPEC") or config_spec


def _resolve_agent(
    spec: str | None = None,
    config_spec: str | None = None,
    config_spec_dir: Path | None = None,
) -> tuple[Any | None, str, str | None]:
    """Resolve the chat agent source — flag / env var / TOML or built-in factory.

    ``spec`` (the ``-a/--agent`` CLI flag) wins; otherwise the
    ``LANGSTAGE_AGENT_SPEC`` env var (legacy ``DEEPAGENT_AGENT_SPEC`` still works) is the host-adoption convention
    every deep-agent surface respects (cowork-dash, deepagent-code, …);
    below that, ``config_spec`` — the resolved ``[agent] spec`` TOML field
    (``cfg.agent_spec``, the very value ``--show-config`` prints and
    ``langstage-agui`` already honours). If any is set, honour it here too:
    load the named callable/graph via :func:`langstage_core.load_agent_spec`.
    If not, fall through to the built-in ``create_hermes_agent`` factory.

    Passing ``config_spec`` closes the gap where a documented ``[agent] spec``
    resolved by ``--show-config`` was silently dropped by ``chat`` (gh #85);
    the env var and ``-a`` flag still win over it, matching every other layered
    field and how ``langstage-agui`` resolves the same key.

    Returns:
        ``(agent_or_factory, source, error_message)``:

        - ``agent_or_factory`` is the resolved object. When ``source ==
          "spec"`` it is the spec target itself (already a graph, or a
          callable that returns one); when ``source == "builtin"`` it
          is the ``create_hermes_agent`` factory.
        - ``source`` is ``"spec"`` when a spec (flag, env, or TOML) was
          honoured, ``"builtin"`` otherwise.
        - ``error_message`` is non-None when loading failed.

    Contract check on spec-loaded agents is intentionally light — we
    verify the object is either invokable (``has .invoke``) or callable
    (a factory returning a graph), and let the actual invocation
    surface deeper schema issues. A heavier check (probe-invoke with a
    fake message) would burn API budget on a setup smoke; the contract
    check below catches the common typo ("pointed the spec at a
    module, not a graph") without that cost.
    """
    spec = _effective_agent_spec(spec, config_spec)
    if spec:
        try:
            from langstage_core import load_agent_spec
        except ImportError as e:
            return (
                None,
                "spec",
                (f"agent spec {spec!r} is set but langstage-core is not installed (or load_agent_spec is missing): {e}"),
            )
        # A dotted `module:attr` spec from a TOML file imports relative to that file's
        # directory, like every other langstage surface (core's toml_dir_for; gh #162).
        # A flag / env spec stays cwd-relative.
        base_dir = config_spec_dir if (config_spec_dir is not None and spec == config_spec) else None
        try:
            target = load_agent_spec(spec, base_dir=base_dir) if base_dir is not None else load_agent_spec(spec)
        except Exception as e:
            return None, "spec", f"agent spec {spec!r} failed to load: {e}"
        if not (hasattr(target, "invoke") or callable(target)):
            return (
                None,
                "spec",
                (
                    f"agent spec {spec!r} loaded but the result is neither "
                    f"invokable nor callable (got {type(target).__name__}). The spec "
                    f"must point at a compiled LangGraph object or a callable that "
                    f"returns one."
                ),
            )
        return target, "spec", None
    factory, err = _try_import_agent()
    return factory, "builtin", err


# ── root ───────────────────────────────────────────────────────────


@click.group(
    cls=_FamilyExitGroup,
    invoke_without_command=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)
@click.option(
    "--show-config",
    is_flag=True,
    help="Print the resolved HermesConfig (defaults < TOML < env < CLI) and exit.",
)
@click.option(
    "--json",
    "show_config_json",
    is_flag=True,
    help="With --show-config: print the resolved config as one JSON object.",
)
@click.option(
    "--version",
    is_flag=True,
    help="Print the langstage-hermes version and exit.",
)
@click.pass_context
def cli(ctx: click.Context, show_config: bool, show_config_json: bool, version: bool) -> None:
    """langstage-hermes — Hermes-style reflection / skill-creation agent."""
    if version:
        from langstage_hermes import __version__

        # Name the command the user actually typed (gh #155): the deprecated
        # `deepagent-hermes` alias identifies as itself, not the new name.
        prog = LEGACY_PROG_NAME if ctx.find_root().info_name == LEGACY_PROG_NAME else "langstage-hermes"
        click.echo(f"{prog} {__version__}")
        ctx.exit(0)
    if show_config_json and not show_config:
        # Subcommands take their own `--json` after the subcommand name; a bare
        # top-level `--json` only means something next to --show-config.
        raise click.UsageError("--json here requires --show-config (e.g. `langstage-hermes --show-config --json`).")
    if show_config:
        cfg = _load_config()
        if show_config_json:
            # The structured twin of describe(): core's config_dict() carries the
            # same fields and source labels as the human table, so CI can assert on
            # the resolved value AND where it came from (gh #117).
            import json as _json

            click.echo(_json.dumps(cfg.config_dict(), default=str))
        else:
            click.echo(cfg.describe())
        ctx.exit(0)
    if ctx.invoked_subcommand is None:
        _print_banner()
        click.echo(ctx.get_help())


# ── chat ───────────────────────────────────────────────────────────


@cli.command()
@click.option("--model", "model_id", default=None, help="Override model for this session.")
@click.option(
    "--agent",
    "-a",
    "agent_spec",
    default=None,
    help="Agent spec (module:attr or path/to/file.py:attr); overrides LANGSTAGE_AGENT_SPEC (or legacy DEEPAGENT_AGENT_SPEC).",
)
@click.option(
    "--workspace",
    "workspace",
    default=None,
    type=click.Path(file_okay=False, dir_okay=True),
    help="Working directory for the agent's filesystem tools.",
)
def chat(model_id: str | None, agent_spec: str | None, workspace: str | None) -> None:
    """Interactive chat REPL with slash-command dispatch."""
    # Resolve config FIRST so the ``[agent] spec`` TOML field participates in
    # agent selection. It was loaded a few lines below and never consulted, so a
    # documented spec that ``--show-config`` resolves and attributes to the file
    # was silently dropped while only ``-a`` and ``LANGSTAGE_AGENT_SPEC`` worked —
    # and the sibling ``langstage-agui`` honoured the same key (gh #85). Model /
    # workspace overrides fold in here too so cfg is final before resolution.
    cfg = _load_config()
    overrides: dict[str, Any] = {}
    if model_id:
        overrides["model_default"] = model_id
    if workspace:
        overrides["workspace_root"] = workspace
    if overrides:
        from langstage_hermes.config import HermesConfig

        cfg = HermesConfig.resolve(overrides=overrides)

    # Precedence: -a flag > LANGSTAGE_AGENT_SPEC env > [agent] spec TOML
    # (cfg.agent_spec) > built-in. Mirrors langstage-agui, which passes --agent as
    # an override and then loads cfg.agent_spec.
    target, source, err = _resolve_agent(agent_spec, config_spec=cfg.agent_spec, config_spec_dir=cfg.toml_dir_for("agent_spec"))
    if err:
        click.echo(click.style(err, fg="red" if source == "spec" else "yellow"), err=True)
        if source == "builtin":
            click.echo(
                "(The rest of the CLI — cron, plugins, doctor, --show-config — still works.)",
                err=True,
            )
        sys.exit(1)

    # Provider-aware API-key preflight BEFORE building the agent / entering the
    # REPL — the same gate verify/doctor run. Without the configured model's key
    # the built-in anthropic:* path leaked a raw TypeError only AFTER the user's
    # first message, and openai:* a bare "Missing credentials" at build; gate
    # here so chat gives the same clean guidance instead (gh #76). Only the
    # built-in factory builds a model from cfg.model_default — a spec graph owns
    # its own model, so cfg.model_default doesn't describe it; don't second-guess
    # a BYO spec (that would re-introduce the #33 false-positive class).
    if source == "builtin":
        _preflight_model_key(model_id or cfg.model_default, suggest_verify=True)
        _warn_aux_model_key(cfg.model_aux, model_id or cfg.model_default)

    # Apply the resolved workspace as the shared source of truth (ADR 0005) BEFORE
    # building the agent. The built-in factory reads workspace_root() when no explicit
    # workspace is passed, so this roots the agent at --workspace/toml/env instead of
    # the launch cwd the chat path silently used before (verify already forwarded it).
    # No chdir — hermes roots via its FilesystemBackend, and a user spec must still
    # load against the invocation cwd.
    from langstage_core import apply_workspace, workspace_root

    apply_workspace(cfg.workspace_root)

    # Spec target may itself be a graph (use as-is) or a callable
    # (factory we should invoke). The built-in path is always a factory.
    # Distinguish: graphs expose ``.invoke``; callables don't (until
    # called). If it has .invoke we treat it as a ready graph.
    try:
        if source == "spec" and hasattr(target, "invoke"):
            agent = target
        else:
            # Factory path: call with cfg if the signature accepts it,
            # else call bare (so user-supplied callables that take no
            # args still work without forcing them to accept HermesConfig).
            agent = _instantiate_factory(target, cfg)
    except Exception as e:
        click.echo(click.style(f"Failed to build agent: {e}", fg="red"), err=True)
        # A missing provider package surfaces langchain's raw "pip install
        # langchain-openai" message, which contradicts the README's documented
        # `pip install "langstage-hermes[openai]"`. Append the same hermes-extra
        # guidance verify/doctor already give, from the one shared table (gh #78).
        # Only meaningful on the built-in path — a BYO spec owns its own model,
        # so cfg.model_default doesn't describe what failed to import.
        if source == "builtin":
            install_line = _missing_provider_install_line(model_id or cfg.model_default, e)
            if install_line:
                click.echo(click.style(f"  {install_line}", fg="yellow"), err=True)
        sys.exit(EXIT_FAIL)

    import uuid

    # One session_id for the entire REPL lifetime so the FTS5 recorder
    # threads turns together; /new can mint a fresh one.
    session_id = getattr(agent, "langstage_hermes_session_id", None) or f"sess-{uuid.uuid4().hex[:12]}"

    # Session-mutable state surfaced to slash commands.
    state: dict[str, Any] = {
        "messages": [],
        "model_override": model_id,
        "verbose": False,
        "yolo": False,
        "cfg": cfg,
        "session_id": session_id,
        "agent": agent,
        # --model / --workspace, so /reload re-applies them instead of dropping them.
        "cli_overrides": overrides,
    }

    _print_banner(tagline="chat | type /help for commands, /quit to exit")
    _print_chat_context(
        cfg=cfg,
        workspace=str(workspace_root()),  # the resolved root the agent actually uses
        session_id=session_id,
        agent=target,
        agent_source=source,
        spec=_effective_agent_spec(agent_spec, cfg.agent_spec),
    )
    from langstage_hermes.prompt import read_message

    while True:
        try:
            line, multiline = read_message()
        except (EOFError, KeyboardInterrupt):
            click.echo()
            break
        if not line:
            continue
        if line.startswith("/") and not multiline:
            should_exit = _dispatch_slash(line, state)
            if should_exit:
                break
            continue

        _run_agent_turn(state["agent"], line, state)  # /reload may have rebuilt it


# ── slash command dispatch ─────────────────────────────────────────


def _dispatch_slash(line: str, state: dict[str, Any]) -> bool:
    """Parse + dispatch a ``/command [args]`` line. Returns ``True`` to exit REPL."""
    parts = line[1:].split(None, 1)
    if not parts:
        click.echo("(empty slash command)")
        return False
    name = parts[0].lower()
    args = parts[1] if len(parts) > 1 else ""

    handler: Callable[[str, dict[str, Any]], bool] | None = _SLASH_HANDLERS.get(name)
    if handler is None:
        # Stub everything not implemented as a stub or built-in.
        if name in BUILTIN_SLASH_COMMANDS:
            click.echo(f"/{name} not implemented in v0.1.0")
            return False
        click.echo(f"Unknown slash command: /{name}. Try /help.")
        return False
    return bool(handler(args, state))


# Individual slash command handlers — each returns ``True`` to terminate REPL.


def _slash_quit(args: str, state: dict[str, Any]) -> bool:
    return True


def _slash_help(args: str, state: dict[str, Any]) -> bool:
    click.echo("Available slash commands:")
    for name in sorted(BUILTIN_SLASH_COMMANDS):
        click.echo(f"  /{name:<10}  {BUILTIN_SLASH_COMMANDS[name]}")
    return False


def _slash_new(args: str, state: dict[str, Any]) -> bool:
    """Fresh session — clears messages AND mints a new session_id so the FTS5
    recorder starts a new lineage. Previous session stays in the store and
    will surface in `session_search` queries.
    """
    import uuid

    state["messages"].clear()
    new_id = f"sess-{uuid.uuid4().hex[:12]}"
    state["session_id"] = new_id
    click.echo(click.style(f"(new session: {new_id})", fg="bright_black"))
    return False


def _slash_reset(args: str, state: dict[str, Any]) -> bool:
    state["messages"].clear()
    state["model_override"] = None
    state["verbose"] = False
    state["yolo"] = False
    click.echo("(state reset — session_id unchanged; use /new to start a fresh session)")
    return False


def _slash_model(args: str, state: dict[str, Any]) -> bool:
    if not args.strip():
        click.echo(f"Current model: {state.get('model_override') or state['cfg'].model_default}")
        return False
    model_id = args.strip()
    # Only the built-in agent reads the override (ModelOverrideMiddleware, gh #193);
    # an --agent spec graph owns its model, so saying "set" there would be false.
    if not hasattr(state.get("agent"), "langstage_hermes_config"):
        click.echo(click.style("(/model only applies to the built-in agent; an --agent spec picks its own model)", fg="yellow"))
        return False
    # Check now, not on the next turn: a missing key or provider package is
    # reported here and the current model stays.
    detail = _required_key_detail(model_id)
    if detail:
        click.echo(click.style(f"(model not changed: {detail})", fg="red"))
        return False
    try:
        from langstage_hermes.agent import _init_chat_model

        _init_chat_model(model_id)
    except Exception as e:  # unknown provider, missing package, bad id
        click.echo(click.style(f"(model not changed: {e})", fg="red"))
        install_line = _missing_provider_install_line(model_id, e)
        if install_line:
            click.echo(click.style(f"  {install_line}", fg="yellow"))
        return False
    state["model_override"] = model_id
    click.echo(f"(model override set: {model_id})")
    return False


def _slash_config(args: str, state: dict[str, Any]) -> bool:
    click.echo(state["cfg"].describe())
    return False


def _slash_verbose(args: str, state: dict[str, Any]) -> bool:
    # Read by _run_agent_turn_agui: tool arguments, tool results and reasoning (gh #193 follow-up).
    state["verbose"] = not state["verbose"]
    shown = "tool arguments, tool results and reasoning are shown" if state["verbose"] else "tool names only"
    click.echo(f"(verbose = {state['verbose']}: {shown})")
    return False


def _slash_yolo(args: str, state: dict[str, Any]) -> bool:
    # Read by _run_agent_turn_agui: a tool-approval pause is approved automatically.
    state["yolo"] = not state["yolo"]
    if state["yolo"]:
        click.echo("(yolo = True: tool calls that pause for approval are approved automatically)")
    else:
        click.echo("(yolo = False: a tool call that pauses for approval asks you to approve or reject it)")
    return False


def _slash_tools(args: str, state: dict[str, Any]) -> bool:
    """Inline summary of implemented toolsets — full taxonomy via `tools` subcommand."""
    from langstage_hermes.tools.toolsets import (
        IMPLEMENTED_TOOLSETS,
        TOOLSETS,
        config_off_reason,
        given_tools_for,
        toolset_note,
    )

    cfg = state.get("cfg")
    click.echo(click.style("Toolsets (implemented):", fg="cyan"))
    for ts in sorted(IMPLEMENTED_TOOLSETS):
        off = config_off_reason(ts, cfg) if cfg is not None else None
        if off:
            click.echo(click.style(f"  ✗ {ts:<18}  ({off})", fg="bright_black"))
            continue
        click.echo(f"  ● {ts:<18}  {', '.join(given_tools_for(ts, cfg))}")
        note = toolset_note(ts, cfg)
        if note:
            click.echo(click.style(f"      ({note})", fg="bright_black"))
    stubbed = len(TOOLSETS) - len(IMPLEMENTED_TOOLSETS)
    click.echo(
        click.style(
            f"  (+{stubbed} declared but stubbed — run `langstage-hermes tools` for the full taxonomy)",
            fg="bright_black",
        )
    )
    return False


def _slash_toolsets(args: str, state: dict[str, Any]) -> bool:
    """Show which toolsets are enabled, or ``/toolsets disable|enable <name>...`` for this session.

    A change rebuilds the built-in agent with the new ``disabled_toolsets``, keeping
    the conversation, so a disabled toolset's tools are really gone (gh #206). It
    lasts for this chat (``/reload`` keeps it) and is not written to the config.
    """
    from langstage_hermes.tools.toolsets import (
        IMPLEMENTED_TOOLSETS,
        NO_SHELL_REASON,
        TOOLSETS,
        config_off_reason,
        resolve_enabled,
        unknown_toolsets,
    )

    parts = args.split()
    if parts:
        action, names = parts[0].lower(), parts[1:]
        if action not in ("disable", "enable") or not names:
            click.echo(click.style("Usage: /toolsets [disable|enable <toolset> ...]", fg="yellow"))
            return False
        unknown = unknown_toolsets(names)
        if unknown:
            click.echo(click.style(f"(nothing changed: unknown toolset(s) {unknown}; run /tools for the names)", fg="red"))
            return False
        if not hasattr(state.get("agent"), "langstage_hermes_config"):
            click.echo(
                click.style("(/toolsets only changes the built-in agent; an --agent spec builds its own tools)", fg="yellow")
            )
            return False
        import dataclasses

        current = list(state["cfg"].agent_disabled_toolsets or [])
        if action == "disable":
            new_disabled = current + [n for n in names if n not in current]
        else:
            new_disabled = [n for n in current if n not in names]
        if new_disabled == current:
            click.echo(f"(no change: {', '.join(names)} already {action}d)")
        else:
            try:
                kept = _rebuild_builtin_agent(state, dataclasses.replace(state["cfg"], agent_disabled_toolsets=new_disabled))
            except Exception as e:
                click.echo(click.style(f"(nothing changed, still running the previous agent: {e})", fg="red"))
                return False
            # /reload re-resolves the config; carry the session's choice through it.
            state.setdefault("cli_overrides", {})["agent_disabled_toolsets"] = new_disabled
            click.echo(f"({action}d {', '.join(names)} for this session; agent rebuilt, {kept} message(s) kept)")
        unbound = [n for n in names if n in TOOLSETS and n not in IMPLEMENTED_TOOLSETS]
        if unbound:
            click.echo(click.style(f"  note: {', '.join(unbound)} has no tools in this version", fg="bright_black"))

    cfg = state["cfg"]

    disabled = set(cfg.agent_disabled_toolsets or [])
    enabled = resolve_enabled(disabled_toolsets=disabled, platform=os.getenv("HERMES_PLATFORM", "cli"))

    click.echo(click.style("Toolsets (this session):", fg="cyan"))
    for ts in sorted(IMPLEMENTED_TOOLSETS):
        # A config gate keeps a toolset from the model even when it isn't disabled:
        # `[cron] agent_tool = false` (the default) for cronjob (gh #248), both memory
        # layers off for memory (gh #228). Same check as `langstage-hermes tools`.
        off = config_off_reason(ts, cfg) if ts in enabled else None
        no_shell = getattr(state.get("agent"), "langstage_hermes_has_shell", None) is False
        if not off and ts == "terminal" and ts in enabled and no_shell:
            # The built-in agent's default backend has no shell, so no `execute` (gh #251).
            off = NO_SHELL_REASON
        if off:
            click.echo(click.style(f"  ✗ {ts}  ({off})", fg="bright_black"))
        elif ts in enabled:
            click.echo(click.style(f"  ✓ {ts}", fg="green"))
        else:
            click.echo(click.style(f"  ✗ {ts}  (disabled)", fg="bright_black"))
    if disabled:
        click.echo(click.style(f"\n  agent.disabled_toolsets = {sorted(disabled)}", fg="bright_black"))
    unknown = unknown_toolsets(disabled)
    if unknown:
        click.echo(
            click.style(f"  unknown toolset(s) {unknown} ignored: run `langstage-hermes tools` for the names", fg="yellow")
        )
    return False


def _slash_skills(args: str, state: dict[str, Any]) -> bool:
    """List skills, or `/skills <query>` to filter, or `/skills show <name>` to view."""
    lib = state.get("skill_lib") or _skill_library()
    state["skill_lib"] = lib
    parts = args.strip().split(maxsplit=1)
    if parts and parts[0] == "show" and len(parts) == 2:
        skill = lib.get(parts[1].strip())
        if not skill:
            click.echo(click.style(f"No skill named {parts[1]!r}.", fg="yellow"))
            return False
        click.echo(click.style(f"# {skill.name}", fg="cyan", bold=True))
        click.echo(click.style(f"  {skill.category or '(uncategorized)'}", fg="bright_black"))
        click.echo()
        click.echo(skill.description)
        click.echo()
        click.echo(click.style("─" * 50, fg="bright_black"))
        click.echo(skill.body[:1500])
        if len(skill.body) > 1500:
            extra = len(skill.body) - 1500
            click.echo(
                click.style(
                    f"\n... (+{extra} more chars — full body via `langstage-hermes skills show {skill.name}`)",
                    fg="bright_black",
                )
            )
        return False

    query = parts[0] if parts else ""
    items = lib.list()
    if query:
        q = query.lower()
        items = [s for s in items if q in s.name.lower() or q in s.description.lower()]
    if not items:
        click.echo(f"No skills match {query!r}.")
        return False
    click.echo(click.style(f"Skills ({len(items)}):", fg="cyan"))
    for s in sorted(items, key=lambda x: (x.category or "", x.name))[:25]:
        desc = (s.description or "").replace("\n", " ").strip()
        if len(desc) > 60:
            desc = desc[:57] + "..."
        click.echo(f"  · {s.name:<32}  {desc}")
    if len(items) > 25:
        click.echo(click.style(f"  (+{len(items) - 25} more — `/skills <query>` to filter)", fg="bright_black"))
    return False


def _run_cli_from_slash(argv: list[str]) -> None:
    """Run ``langstage-hermes <argv>`` inside the REPL; errors are printed, never fatal."""
    try:
        cli.main(args=argv, prog_name="langstage-hermes", standalone_mode=False)
    except click.ClickException as e:
        e.show()
    except (click.exceptions.Abort, click.exceptions.Exit, SystemExit):
        pass


def _slash_argv(args: str) -> list[str] | None:
    import shlex

    try:
        return shlex.split(args)
    except ValueError as e:
        click.echo(click.style(f"(could not parse arguments: {e})", fg="red"))
        return None


def _slash_cron(args: str, state: dict[str, Any]) -> bool:
    """List cron jobs, or ``/cron <subcommand ...>`` to run the ``cron`` subcommand (gh #206)."""
    argv = _slash_argv(args)
    if argv is None:
        return False
    if argv and argv[0] != "list":
        if argv[0] == "daemon":
            click.echo(
                click.style(
                    "(/cron daemon would block the chat; run `langstage-hermes cron daemon` in another terminal)",
                    fg="yellow",
                )
            )
            return False
        _run_cli_from_slash(["cron", *argv])
        return False
    from langstage_hermes.cron.jobs import list_jobs

    items = list_jobs()
    if not items:
        click.echo("No cron jobs scheduled. Add one with `langstage-hermes cron create --prompt ... --schedule ...`.")
        return False
    click.echo(click.style(f"Cron jobs ({len(items)}):", fg="cyan"))
    for job in items:
        flag = "▶" if job.get("enabled", True) and job.get("state") != "paused" else "⏸"
        click.echo(
            f"  {flag} {job['id'][:10]}  {(job.get('name') or '?')[:24]:<24}  "
            f"[{(job.get('schedule_display') or '?')[:16]:<16}]  next={job.get('next_run_at') or '—'}"
        )
    return False


def _slash_curator(args: str, state: dict[str, Any]) -> bool:
    """Inline curator state, or ``/curator pause|resume|run|pin|unpin ...`` to act (gh #206)."""
    argv = _slash_argv(args)
    if argv is None:
        return False
    if argv and argv[0] != "status":
        _run_cli_from_slash(["curator", *argv])
        return False
    try:
        cstate = _curator_state_get()
    except Exception as e:
        click.echo(click.style(f"(curator state unavailable: {e})", fg="yellow"))
        return False
    cfg = state["cfg"]
    last_run = float(cstate.get("last_run_at") or 0.0)
    last_act = float(cstate.get("last_user_activity") or 0.0)
    paused = bool(cstate.get("paused", False))

    click.echo(click.style("Curator:", fg="cyan"))
    click.echo(f"  enabled={cfg.curator_enabled}  paused={paused}  interval={cfg.curator_interval_hours}h")
    click.echo(f"  last run:      {_fmt_ts(last_run)}")
    click.echo(f"  last activity: {_fmt_ts(last_act)}")
    lib = state.get("skill_lib") or _skill_library()
    state["skill_lib"] = lib
    pinned = [s.name for s in lib.list() if s.pinned]
    if pinned:
        click.echo(f"  pinned ({len(pinned)}): {', '.join(pinned[:5])}{'...' if len(pinned) > 5 else ''}")
    return False


def _memory_layer_off(key: str, cfg: Any) -> str | None:
    """Why a memory layer is off, or ``None`` when it's live (gh #231).

    ``key`` is ``"user"`` (USER.md) or ``"memory"`` (MEMORY.md). The files stay on
    disk when a layer is switched off (gh #228), so readers still show them, but
    they must say the agent doesn't see them.
    """
    if cfg is None:
        return None
    if key == "user" and not getattr(cfg, "memory_user_profile_enabled", True):
        return "memory.user_profile_enabled = false"
    if key == "memory" and not getattr(cfg, "memory_enabled", True):
        return "memory.memory_enabled = false"
    return None


def _memory_off_note(reason: str) -> str:
    return f"OFF ({reason}): not in the agent's prompt, and the memory tool can't change it"


def _slash_memory(args: str, state: dict[str, Any]) -> bool:
    """Show MEMORY.md + USER.md current contents (live disk, not snapshot)."""
    from langstage_hermes.config import hermes_home

    # The running agent's own home if it was built with one (gh #285).
    agent_cfg = getattr(state.get("agent"), "langstage_hermes_config", None)
    home = getattr(agent_cfg, "home_override", None) or hermes_home()
    memory_md = home / "memories" / "MEMORY.md"
    user_md = home / "memories" / "USER.md"
    cfg = state.get("cfg")
    shown_anything = False
    for key, label, path in (("user", "USER.md", user_md), ("memory", "MEMORY.md", memory_md)):
        off = _memory_layer_off(key, cfg)
        if path.exists() and path.stat().st_size > 0:
            shown_anything = True
            content = path.read_text(encoding="utf-8")
            heading = click.style(f"{label}  ({path.stat().st_size} bytes)", fg="cyan", bold=True)
            if off:
                heading += click.style(f"  {_memory_off_note(off)}", fg="yellow")
            click.echo(heading)
            click.echo(click.style(f"  {path}", fg="bright_black"))
            click.echo(content)
            click.echo()
        else:
            click.echo(click.style(f"{label}: empty" + (f"  ({off})" if off else ""), fg="bright_black"))
    if not shown_anything:
        click.echo(
            click.style(
                "  Memory grows as the reflection subagent decides things are worth saving,",
                fg="bright_black",
            )
        )
        click.echo(
            click.style(
                '  or by user request ("remember that I prefer X").',
                fg="bright_black",
            )
        )
    return False


def _session_thread(state: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """The running agent and the thread config its turns use (``session_id``, else ``"hermes"``)."""
    agent = state.get("agent")
    sid = state.get("session_id") or getattr(agent, "langstage_hermes_session_id", None)
    return agent, {"configurable": {"thread_id": sid or "hermes"}}


def _thread_messages(state: dict[str, Any]) -> list[Any]:
    """The live conversation, read from the agent's checkpointer (empty when there is none)."""
    agent, thread = _session_thread(state)
    if agent is None or not callable(getattr(agent, "get_state", None)):
        return []
    try:
        snapshot = agent.get_state(thread)
    except Exception:  # no checkpointer (a custom --agent graph): nothing we can read
        return []
    return list((getattr(snapshot, "values", None) or {}).get("messages") or [])


def _slash_compress(args: str, state: dict[str, Any]) -> bool:
    """Force-run context compression on the current session now.

    Compression normally auto-fires once the context crosses the configured
    threshold; `/compress` runs the same pipeline on demand (gh #59). It builds a
    HermesCompressionMiddleware from the resolved config — mirroring how the agent
    wires it — and compresses the conversation in the agent's checkpointer, which
    is where the history lives (gh #268: it used to read a REPL-side list nothing
    filled, so it always said there was nothing to compress). Falls back to a
    non-model summary if the summariser can't run (so it works even keyless,
    unless `abort_on_summary_failure` is set).
    """
    messages = _thread_messages(state)
    if not messages:
        click.echo(click.style("(nothing to compress — no messages yet)", fg="bright_black"))
        return False
    n_before = len(messages)

    cfg = state["cfg"]
    from langstage_hermes.agent import _init_chat_model, compression_context_length
    from langstage_hermes.compression import HermesCompressionMiddleware, replace_messages

    try:
        main_model = _init_chat_model(cfg.model_default)
        aux_model = _init_chat_model(cfg.model_aux) if cfg.model_aux else main_model
        mw = HermesCompressionMiddleware(
            model=main_model,
            aux_model=aux_model,
            threshold_percent=cfg.compression_threshold,
            protect_first_n=cfg.compression_protect_first_n,
            protect_last_n=cfg.compression_protect_last_n,
            summary_target_ratio=cfg.compression_target_ratio,
            abort_on_summary_failure=cfg.compression_abort_on_summary_failure,
            context_length=compression_context_length(cfg),
        )
        before = mw.estimate_tokens(messages)
        # Force the pipeline regardless of the auto threshold — the point of a manual
        # trigger is to compress NOW. Zero the tail token budget too, so the tail is the
        # protect_last_n floor rather than the (large) budget derived from the auto
        # threshold — otherwise a below-threshold session keeps every message and nothing
        # gets summarised. Head (protect_first_n) + tail (protect_last_n) stay protected.
        mw.threshold_tokens = 0
        mw.tail_token_budget = 0
        compressed = mw.compress(list(messages))
    except Exception as e:  # broad on purpose — surfaced to the user, not a crash
        click.echo(click.style(f"Compression failed: {e}", fg="red"))
        return False

    after = mw.estimate_tokens(compressed)
    # No token benefit (a small/already-tight session where summarising doesn't shrink
    # the estimate) → leave the history untouched and say so, rather than churn it.
    if after >= before:
        click.echo(click.style("(already minimal — nothing to gain from compressing)", fg="bright_black"))
        return False

    agent, thread = _session_thread(state)
    try:
        # Replace, don't merge: `add_messages` would append the compressed list (gh #267).
        agent.update_state(thread, {"messages": replace_messages(compressed)})
    except Exception as e:
        click.echo(click.style(f"Compression failed: {e}", fg="red"))
        return False
    click.echo(
        click.style(
            f"Compressed context: ~{before} -> ~{after} tokens ({n_before} -> {len(compressed)} messages)",
            fg="green",
        )
    )
    return False


def _slash_stop(args: str, state: dict[str, Any]) -> bool:
    click.echo("(No in-flight turn to stop — REPL is synchronous in v0.1.)")
    return False


def _slash_reload(args: str, state: dict[str, Any]) -> bool:
    """Re-read config and plugins and rebuild the built-in agent, keeping the conversation.

    It used to refresh only the REPL's copy of the config (what ``/config`` shows),
    while the running agent kept everything it was built with, and it dropped
    ``--model`` / ``--workspace``. Now the CLI overrides are re-applied, and the
    built-in agent is rebuilt for the same session with the current conversation
    copied into it. If the rebuild fails, the old agent and config stay. An
    ``--agent`` spec graph isn't rebuilt: hermes can't rebuild what the spec made.
    """
    from langstage_hermes.config import HermesConfig

    try:
        cfg = HermesConfig.resolve(overrides=dict(state.get("cli_overrides") or {}))
    except Exception as e:
        click.echo(click.style(f"(reload failed, nothing changed: {e})", fg="red"))
        return False
    old = state.get("agent")
    if not hasattr(old, "langstage_hermes_config"):
        state["cfg"] = cfg
        click.echo("(config reloaded for /config; your --agent spec's graph isn't rebuilt — restart chat to reload it)")
        return False
    try:
        kept = _rebuild_builtin_agent(state, cfg)
    except Exception as e:
        click.echo(click.style(f"(reload failed, still running the previous agent: {e})", fg="red"))
        return False
    click.echo(f"(config and plugins reloaded; agent rebuilt, {kept} message(s) of this session kept)")
    return False


def _rebuild_builtin_agent(state: dict[str, Any], cfg: Any) -> int:
    """Rebuild the built-in agent from ``cfg`` for the same session, keeping the conversation.

    Returns how many messages were carried over. On failure it raises, and the
    previous agent, config and workspace stay in place.
    """
    from langstage_core import apply_workspace

    from langstage_hermes.agent import create_hermes_agent

    old = state["agent"]
    own_home = getattr(getattr(old, "langstage_hermes_config", None), "home_override", None)
    if own_home is not None and own_home != cfg.home_override:
        # An --agent spec that gave the agent its own home: a rebuild from the chat's
        # config would move it to the environment's home (gh #285).
        raise ValueError(f"this agent keeps its memory in its own home ({own_home}); restart chat to change it")
    sid = state.get("session_id") or getattr(old, "langstage_hermes_session_id", None)
    try:
        apply_workspace(cfg.workspace_root)
        new = create_hermes_agent(cfg, session_id=sid)
        thread = {"configurable": {"thread_id": sid}}
        messages = (old.get_state(thread).values or {}).get("messages") or []
        if messages:
            new.update_state(thread, {"messages": messages})
    except Exception:
        apply_workspace(state["cfg"].workspace_root)
        raise
    state["cfg"], state["agent"] = cfg, new
    state.pop("_agui_agent", None)  # the AG-UI wrapper is rebuilt around the new graph next turn
    return len(messages)


_SLASH_HANDLERS: dict[str, Callable[[str, dict[str, Any]], bool]] = {
    "quit": _slash_quit,
    "exit": _slash_quit,
    "help": _slash_help,
    "new": _slash_new,
    "reset": _slash_reset,
    "model": _slash_model,
    "config": _slash_config,
    "verbose": _slash_verbose,
    "yolo": _slash_yolo,
    "tools": _slash_tools,
    "toolsets": _slash_toolsets,
    "skills": _slash_skills,
    "cron": _slash_cron,
    "curator": _slash_curator,
    "memory": _slash_memory,
    "compress": _slash_compress,
    "stop": _slash_stop,
    "reload": _slash_reload,
}


# ── agent turn ─────────────────────────────────────────────────────


def _render_extraction_frame(frame: dict[str, Any]) -> None:
    """Frame-based twin of ``_pretty_extraction``: hermes' domain callouts, sourced
    from the core's ``extraction`` frames instead of ``ToolExtractedEvent`` objects."""
    et = frame.get("extracted_type")
    data = frame.get("data") if isinstance(frame.get("data"), dict) else {}
    if et == "skill_event":
        sub = data.get("extracted_subtype") or et
        name = data.get("name") or "?"
        verb = {"skill_created": "created", "skill_updated": "updated", "skill_deleted": "deleted"}.get(sub, sub)
        click.echo(click.style("  ◆ skill " + verb + ": ", fg="magenta") + click.style(name, fg="bright_magenta", bold=True))
    elif et == "skill_loaded":
        click.echo(click.style(f"  ◆ skill loaded into context  ({data.get('body_chars', '?')} chars)", fg="magenta"))
    elif et == "memory_updated":
        sub = data.get("extracted_subtype") or et
        if sub == "memory_read":
            return  # a read changes nothing; the ⚙ memory line already shows the call
        target = data.get("target") or "?"
        verb = {"memory_added": "added", "memory_replaced": "replaced", "memory_removed": "removed", "memory_read": "read"}.get(
            sub, sub
        )
        click.echo(click.style(f"  ◆ {target} memory {verb}", fg="cyan"))
    elif et == "compression_summary":
        before, after, ratio = data.get("before_tokens", "?"), data.get("after_tokens", "?"), data.get("ratio")
        tail = f"  ({ratio:.1f}x)" if isinstance(ratio, (int, float)) else ""
        click.echo(click.style(f"  ◆ context compressed: {before} → {after}{tail}", fg="yellow"))


def _run_agent_turn_agui(agent: Any, user_text: str, state: dict[str, Any]) -> None:
    """Experimental AG-UI render path (``LANGSTAGE_HERMES_AGUI=1``).

    Drives the agent through the core's ``iter_event_frames`` with hermes' four
    extractors wired, so the skill / memory / compression callouts surface (they
    were dead code on the legacy path). hermes' extra input keys ride ``state=``.
    """
    from langstage_hermes.agui_stream import build_session_agent, stream_frames_sync
    from langstage_hermes.extractors import _parse_json_content

    try:
        if "_agui_agent" not in state:
            state["_agui_agent"] = build_session_agent(agent)
    except RuntimeError as exc:
        click.echo(click.style(str(exc), fg="red"))
        return

    sid = state.get("session_id")
    agui_state = {
        "session_id": sid,
        "model_override": state.get("model_override"),
        "iteration_budget_remaining": state["cfg"].agent_max_iterations,
    }
    verbose = bool(state.get("verbose"))
    text_open = False
    resume: Any = None  # the first pass sends the message; a /yolo pass carries the approval
    try:
        while True:
            approve: dict[str, Any] | None = None
            paused: dict[str, Any] | None = None
            for frame in stream_frames_sync(state["_agui_agent"], user_text, sid or "hermes", state=agui_state, resume=resume):
                ftype = frame.get("type")
                if ftype == "content":
                    click.echo(frame.get("content", ""), nl=False)
                    text_open = True
                    continue
                if verbose and ftype == "reasoning":
                    click.echo(click.style(frame.get("content", ""), fg="bright_black"), nl=False)
                    text_open = True
                    continue
                if text_open:
                    click.echo()
                    text_open = False
                if ftype == "tool_start":
                    click.echo(click.style(f"  ⚙ {frame.get('name', 'tool')}", fg="green"))
                    if verbose and frame.get("args") not in (None, "", {}):
                        click.echo(click.style(f"    args: {_clip(frame.get('args'))}", fg="bright_black"))
                elif ftype == "tool_end" and verbose:
                    status = frame.get("status") or "success"
                    color = "red" if status == "error" else "bright_black"
                    click.echo(click.style(f"    {status}: {_clip(frame.get('result'))}", fg=color))
                elif ftype == "tool_end":
                    # Hermes's own tools report a failure in their result, not as a tool
                    # error, so without this a rejected save looks like a save (gh #271).
                    failed = _parse_json_content(frame.get("result")) or {}
                    if failed.get("success") is False:
                        click.echo(
                            click.style(f"  ✗ {frame.get('name', 'tool')}: {_clip(failed.get('error') or 'failed')}", fg="red")
                        )
                elif ftype == "extraction":
                    _render_extraction_frame(frame)
                elif ftype == "interrupt":
                    paused = frame
                elif ftype == "error":
                    # Core >= 1.0.69 already adds the key hint here; with_key_hint adds it once.
                    click.echo(click.style(f"Agent stream failed: {with_key_hint(str(frame.get('error')))}", fg="red"))
            if text_open:
                click.echo()
                text_open = False
            auto = False
            if paused is not None:
                if state.get("yolo"):
                    approve = _yolo_decision(paused)
                    auto = approve is not None
                if approve is None:
                    # Ask in the chat itself, so a gated tool (e.g. cronjob create) can
                    # be answered here as on the web and terminal stages.
                    approve = _ask_review(paused)
                if approve is None:
                    click.echo(
                        click.style(
                            "  ⚠ agent paused for approval and chat has no answer to give it (/yolo auto-approves tool calls)",
                            fg="yellow",
                        )
                    )
            if approve is None:
                break
            if auto:
                names = ", ".join(_action_name(a) for a in approve["requests"])
                click.echo(click.style(f"  ✓ auto-approved (/yolo): {names}", fg="yellow"))
            resume = approve["resume"]
    except KeyboardInterrupt:
        # Ctrl-C ends the turn, not the chat; at the prompt it leaves the chat (gh #288).
        if text_open:
            click.echo()
        click.echo(click.style("  ■ stopped", fg="yellow"))
    except Exception as exc:
        click.echo(click.style(f"Agent stream failed: {with_key_hint(str(exc), exc)}", fg="red"))


def _clip(value: Any, limit: int = 300) -> str:
    """One-line, length-capped rendering of a tool's args or result for /verbose."""
    import json as _json

    text = value if isinstance(value, str) else _json.dumps(value, default=str)
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + f"… ({len(text)} chars)"


def _action_name(action: Any) -> str:
    if isinstance(action, dict):
        return str(action.get("name") or action.get("action") or action.get("tool") or "tool")
    return "tool"


def _yolo_decision(frame: dict[str, Any]) -> dict[str, Any] | None:
    """The resume that approves every tool call in an approval pause, or ``None``.

    Only a tool-review interrupt (each request names a tool) that allows
    ``approve`` is auto-approved; a question the agent asks (a bare
    ``interrupt("…")``) still needs a person, so /yolo never answers it.
    """
    requests = frame.get("action_requests") or []
    is_review = bool(requests) and all(
        isinstance(a, dict) and (a.get("name") or a.get("action") or a.get("tool")) for a in requests
    )
    if not is_review or "approve" not in (frame.get("allowed_decisions") or []):
        return None
    from langstage_core import decisions_resume

    return {"requests": requests, "resume": decisions_resume([{"type": "approve"} for _ in requests])}


def _ask_review(frame: dict[str, Any]) -> dict[str, Any] | None:
    """Ask the person in the chat to approve or reject each tool call in an approval pause.

    Returns the resume that carries their answers, or ``None`` when this isn't a
    tool review that allows both answers (a bare ``interrupt("…")`` question) or
    when there's no one to ask (stdin closed). ``y``/``yes`` approves; anything
    else rejects, and text other than ``n``/``no`` goes to the agent as the reason.
    """
    requests = frame.get("action_requests") or []
    allowed = frame.get("allowed_decisions") or []
    is_review = bool(requests) and all(
        isinstance(a, dict) and (a.get("name") or a.get("action") or a.get("tool")) for a in requests
    )
    if not is_review or "approve" not in allowed or "reject" not in allowed:
        return None
    decisions: list[dict[str, Any]] = []
    for action in requests:
        click.echo(click.style(f"  ⚠ approval needed: {_action_name(action)}", fg="yellow"))
        description = str(action.get("description") or "").strip()
        if description:
            for line in description.splitlines():
                click.echo(f"    {line}")
        if action.get("args") not in (None, "", {}):
            click.echo(click.style(f"    args: {_clip(action.get('args'))}", fg="bright_black"))
        try:
            answer = input("  approve? [y/N, or type a reason to reject] ").strip()
        except (EOFError, OSError):
            return None
        if answer.lower() in ("y", "yes"):
            decisions.append({"type": "approve"})
            click.echo(click.style("  ✓ approved", fg="green"))
        else:
            decision: dict[str, Any] = {"type": "reject"}
            if answer and answer.lower() not in ("n", "no"):
                decision["message"] = answer
            decisions.append(decision)
            click.echo(click.style("  ✗ rejected", fg="red"))
    from langstage_core import decisions_resume

    return {"requests": requests, "resume": decisions_resume(decisions)}


def _run_agent_turn(agent: Any, user_text: str, state: dict[str, Any]) -> None:
    """Stream a turn through the in-process AG-UI adapter — the only path since
    langstage-core 1.0 retired StreamParser. hermes' four extractors ride the
    core's ``extractors=`` param so skill / memory / compression callouts surface
    (see :func:`_run_agent_turn_agui` and :func:`_render_extraction_frame`)."""
    _run_agent_turn_agui(agent, user_text, state)


# ── search ─────────────────────────────────────────────────────────


def _scroll_target_not_found(result: dict[str, Any]) -> bool:
    """True when a SCROLL result failed because a *named target* doesn't exist.

    ``search --session <id> --around N`` names a specific session AND a specific
    message. If either is missing that's a lookup failure exactly like
    ``skills show <missing>`` / ``audit show <missing>``, both of which exit 1.
    The missing-session case was fixed in gh #99; the out-of-range anchor
    (``--around 999999`` in a session that exists) carries the same ``error`` key
    in the same result dict and must exit 1 too (gh #134).
    """
    return result.get("mode") == "scroll" and bool(result.get("error"))


def _render_search_human(result: dict[str, Any]) -> None:
    """Compact, colored render of a structured search result — matches the
    audit/skills/cron CLI style (one line per hit, ids first). ASCII markers."""
    mode = result.get("mode")
    if mode == "discovery":
        results = result.get("results", [])
        if result.get("error"):
            click.echo(click.style(f'search: the query "{result.get("query", "")}" could not be run', fg="yellow"))
            click.echo(click.style(f"  ({result['error']}; try plain words)", fg="bright_black"))
            return
        if not results:
            click.echo(f'No sessions match "{result.get("query", "")}".')
            return
        click.echo(click.style(f'Search "{result["query"]}" — {result["count"]} session(s), by BM25 relevance:', fg="cyan"))
        for r in results:
            title = r["title"] or "(no title)"
            click.echo(f"  {r['session_id']}  #{r['message_id']}  {r['role']:<9}  {title}")
            if r["snippet"]:
                # Matches are bold via match_ranges (gh #140); plain text when piped.
                text, pieces, pos = r["snippet"], [], 0
                for a, b in r.get("match_ranges", []):
                    pieces.append(click.style(text[pos:a], fg="bright_black"))
                    pieces.append(click.style(text[a:b], bold=True))
                    pos = b
                pieces.append(click.style(text[pos:], fg="bright_black"))
                click.echo("      " + "".join(pieces))
        click.echo(
            click.style(
                "\n  Scroll a hit: `langstage-hermes search --session <id> --around <msg_id> --window 10`",
                fg="bright_black",
            )
        )
    elif mode == "browse":
        sessions = result.get("sessions", [])
        if not sessions:
            click.echo("No sessions in the store yet.")
            return
        click.echo(click.style(f"Recent sessions ({result['count']}):", fg="cyan"))
        for s in sessions:
            title = (s["title"] or "(no title)")[:28]
            click.echo(
                f"  {s['session_id']}  {title:<28}  [{s['source'] or '?'}]  "
                f"msgs={s['message_count']}  last={_fmt_ts(s.get('last_active'))}"
            )
            if s["preview"]:
                click.echo(click.style(f"      {s['preview']}", fg="bright_black"))
    elif mode == "scroll":
        if result.get("error"):
            click.echo(click.style(f"scroll: {result['error']}", fg="yellow"))
            return
        title = result.get("title") or "(no title)"
        click.echo(click.style(f"Session {result['session_id']} — {title}", fg="cyan"))
        click.echo(
            click.style(
                f"  anchor #{result['anchor_message_id']}  (+/-{result['window']}; "
                f"{result['messages_before']} before, {result['messages_after']} after)",
                fg="bright_black",
            )
        )
        for m in result.get("messages", []):
            marker = "  <- anchor" if m["anchor"] else ""
            tool = f" [{m['tool_name']}]" if m.get("tool_name") else ""
            click.echo(f"  #{m['message_id']} {m['role']}{tool}: {m['content']}{marker}")
        if result.get("at_start"):
            click.echo(click.style("  (at session start)", fg="bright_black"))
        if result.get("at_end"):
            click.echo(click.style("  (at session end)", fg="bright_black"))


@cli.command()
@click.argument("query", nargs=-1)
@click.option("--session", "session_id", default=None, help="SCROLL: session id to scroll within.")
@click.option("--around", "around_message_id", type=int, default=None, help="SCROLL: anchor message id.")
@click.option("--window", type=int, default=5, show_default=True, help="SCROLL: +/- messages around the anchor (1-20).")
@click.option("--browse", is_flag=True, help="BROWSE: list recent sessions chronologically (ignores QUERY).")
@click.option("--limit", type=int, default=10, show_default=True, help="Max results (DISCOVERY / BROWSE).")
@click.option("--json", "as_json", is_flag=True, help="Emit structured JSON for scripting / CI.")
def search(
    query: tuple[str, ...],
    session_id: str | None,
    around_message_id: int | None,
    window: int,
    browse: bool,
    limit: int,
    as_json: bool,
) -> None:
    """Search the local FTS5 session store — keyless, offline, no model.

    The FTS5 session index is a headline feature, but its only reader was the
    in-chat ``session_search`` tool (needs a live model + key). This exposes the
    SAME store to a human, in the three documented modes (SPEC §13.3):

    \b
      DISCOVERY  langstage-hermes search "profile slow python" [--limit N] [--json]
      SCROLL     langstage-hermes search --session <sid> --around <msg_id> [--window N]
      BROWSE     langstage-hermes search --browse [--limit N]

    Reads only ``<HERMES_HOME>/state.db`` (the path ``doctor`` / ``--show-config``
    report). Prints session_id + message_id so hits are actionable. (gh #79)
    """
    import json as _json

    from langstage_hermes.config import hermes_home
    from langstage_hermes.search.session_search import search_sessions_structured

    # --session / --around only mean something together (SCROLL). Given alone they
    # used to be silently dropped, so `search "q" --session <id>` returned unscoped
    # hits (even for a session id that doesn't exist) with exit 0. Reject the
    # half-specified combination up front instead of pretending it was applied
    # (gh #135). Exit 64, like any other bad-usage error (ADR 0007).
    if (session_id is None) != (around_message_id is None):
        given, missing = ("--session", "--around") if session_id is not None else ("--around", "--session")
        raise click.UsageError(
            f"{given} requires {missing} (SCROLL mode: --session <sid> --around <msg_id>). "
            "To find a session, run a DISCOVERY search first; each hit prints its session id and message id."
        )
    from langstage_hermes.store.sqlite_fts import SqliteFtsStore

    db_path = hermes_home() / "state.db"
    if not db_path.exists():
        # No store yet — a clear message, never a traceback, and never create an
        # empty DB as a side effect of a read command.
        if session_id is not None:
            # SCROLL names a session, which can't exist without a store: same
            # error and exit 1 as the store-present not-found path (gh #211).
            result = {"mode": "scroll", "session_id": session_id, "error": f"session_id {session_id!r} not found"}
            if as_json:
                click.echo(_json.dumps({**result, "db_path": str(db_path), "messages": []}))
            else:
                click.echo(click.style(f"scroll: {result['error']}", fg="yellow"))
                click.echo(click.style(f"  (no session store yet at {db_path})", fg="bright_black"))
            sys.exit(1)
        if as_json:
            click.echo(_json.dumps({"mode": "empty", "db_path": str(db_path), "results": [], "sessions": [], "messages": []}))
        else:
            click.echo(click.style(f"No session store yet at {db_path}.", fg="yellow"))
            # The hint has to be true for the path the user is actually on (gh #88).
            # `demo` records into the HERMES_HOME the user SET; with none set it uses
            # a throwaway and can't populate this default home — so don't tell an
            # unset user to just `demo` (that was the loop). Name the requirement.
            if _configured_hermes_home() is not None:
                click.echo(
                    click.style(
                        "  Populate it with `langstage-hermes demo` (records into this HERMES_HOME) "
                        "or a `chat` session, then search it.",
                        fg="bright_black",
                    )
                )
            else:
                click.echo(
                    click.style(
                        f"  Populate it: set HERMES_HOME to {db_path.parent} and run `langstage-hermes demo` "
                        "(or a `chat` session), then search it.",
                        fg="bright_black",
                    )
                )
        return

    store = SqliteFtsStore(db_path=str(db_path))
    try:
        result = search_sessions_structured(
            store,
            query=" ".join(query),
            session_id=session_id or "",
            around_message_id=around_message_id,
            window=window,
            browse=browse,
            limit=max(1, limit),
        )
    finally:
        store.close()

    if as_json:
        click.echo(_json.dumps(result, default=str))
    else:
        _render_search_human(result)
    # A named session or anchor message that doesn't exist is a lookup failure —
    # exit 1 on both the human and --json render paths, matching skills/audit
    # not-found (gh #99, #134). The correct message / JSON `error` was already
    # emitted above; only the exit code was wrong.
    if _scroll_target_not_found(result):
        sys.exit(1)
    # A query FTS5 rejected is a failure, not "no match" (gh #233).
    if result.get("mode") == "discovery" and result.get("error"):
        sys.exit(1)


# ── memory ─────────────────────────────────────────────────────────


def _parse_note_snippet(snippet: str) -> tuple[str | None, str]:
    """Split a ``search_notes`` snippet back into ``(file, section)``.

    ``search_notes`` prefixes each hit with ``_From <file>:_\\n<section>`` so the
    agent knows the source. Parse that prefix out again so ``--json`` can expose
    ``file`` / ``section`` cleanly. Falls back to ``(None, whole snippet)`` if the
    prefix isn't present — the caller always keeps the full snippet regardless.
    """
    first, sep, rest = snippet.partition("\n")
    m = re.match(r"^_From (.+):_$", first)
    if sep and m:
        return m.group(1), rest
    return None, snippet


def _render_notes_human(query: str, notes_dir: Path, snippets: list[str], off: str | None = None) -> None:
    """Compact, colored render of note-recall hits — mirrors ``search``'s
    discovery render (cyan header, source id per hit, dim body). ASCII markers.

    ``off`` is why the agent won't recall these notes (``None`` when it will). The
    preview still runs, but says so, since ``memory.provider`` is unset by default (gh #261).
    """
    from langstage_hermes.plugins.builtin.markdown_provider import skipped_notes_note

    off_line = f"note: the agent won't recall these notes: {off}." if off else None
    if not snippets:
        # Distinguish "no notes authored yet" from "notes exist, none matched" —
        # the first is a setup gap worth pointing at, the second is just a miss.
        has_notes = notes_dir.is_dir() and any(notes_dir.glob("*.md"))
        skipped = skipped_notes_note(notes_dir)
        if not has_notes and skipped:
            click.echo(click.style(f"No notes directly in {notes_dir}. {skipped}", fg="yellow"))
        elif not has_notes:
            click.echo(click.style(f"No notes yet at {notes_dir}.", fg="yellow"))
            if off:
                hint = (
                    f"  Hand-authored *.md files in {notes_dir} can give the agent context on demand, "
                    f"but recall is off: {off}. Re-run this to preview what it would recall."
                )
            else:
                hint = (
                    f"  Drop hand-authored context in {notes_dir} as one or more *.md files "
                    "and the agent surfaces relevant sections on demand. Re-run this to preview "
                    "what it will recall."
                )
            click.echo(click.style(hint, fg="bright_black"))
        else:
            click.echo(f'No notes match "{query}".' + (f" {skipped}" if skipped else ""))
            if off_line:
                click.echo(click.style(off_line, fg="yellow"))
        return
    click.echo(click.style(f'Notes matching "{query}" — {len(snippets)} section(s):', fg="cyan"))
    for snip in snippets:
        file, section = _parse_note_snippet(snip)
        if file:
            click.echo(click.style(f"  {file}", fg="cyan"))
        for line in section.splitlines():
            click.echo(click.style(f"      {line}", fg="bright_black"))
        click.echo("")
    if off_line:
        click.echo(click.style(off_line, fg="yellow"))


@cli.group()
def memory() -> None:
    """Inspect the memory layers offline (keyless): `show` dumps the frozen-snapshot
    memory (MEMORY.md + USER.md); `notes` previews MarkdownProvider recall."""


@memory.command("notes")
@click.argument("query", nargs=-1)
@click.option("--limit", type=int, default=5, show_default=True, help="Max note sections to surface.")
@click.option("--json", "as_json", is_flag=True, help="Emit structured JSON for scripting / CI.")
def memory_notes(query: tuple[str, ...], limit: int, as_json: bool) -> None:
    """Preview what the bundled MarkdownProvider will recall — keyless, offline, no model.

    The MarkdownProvider keyword-searches ``<HERMES_HOME>/memories/notes/*.md`` and
    surfaces relevant sections to the agent on demand — but its only reader was the
    live agent (needs an API key + a model turn). This exposes the SAME recall to a
    human so note authors get an offline feedback loop:

    \b
      langstage-hermes memory notes "rollback" [--limit N] [--json]

    Reads only ``<HERMES_HOME>/memories/notes`` (the home ``doctor`` /
    ``--show-config`` report). Prints the source file + section so hits are
    actionable. (gh #94)
    """
    import json as _json

    from langstage_hermes.config import hermes_home
    from langstage_hermes.plugins.builtin.markdown_provider import search_notes
    from langstage_hermes.tools.toolsets import recall_off_reason

    query_str = " ".join(query).strip()
    notes_dir = hermes_home() / "memories" / "notes"
    # Whether the agent would recall these notes at all (gh #261). A config that
    # doesn't resolve shouldn't block the offline preview, so it's then unknown.
    try:
        off = recall_off_reason(_load_config(), provider="markdown")
        enabled: bool | None = off is None
    except Exception:
        off, enabled = None, None

    # An empty query can't match anything (search_notes drops <3-char tokens and a
    # bare query tokenizes to nothing) — name the requirement instead of silently
    # reporting "no notes match".
    if not query_str:
        if as_json:
            click.echo(_json.dumps({"query": "", "count": 0, "results": [], "enabled": enabled, "off_reason": off}))
        else:
            click.echo(click.style('Provide a query, e.g. `langstage-hermes memory notes "rollback"`.', fg="yellow"))
        return

    snippets = search_notes(query_str, notes_dir, limit=max(1, limit))

    if as_json:
        results = [
            {"file": file, "section": section, "snippet": snip}
            for snip in snippets
            for file, section in [_parse_note_snippet(snip)]
        ]
        click.echo(
            _json.dumps({"query": query_str, "count": len(results), "results": results, "enabled": enabled, "off_reason": off})
        )
        return

    _render_notes_human(query_str, notes_dir, snippets, off)


@memory.command("show")
@click.option("--user", "only_user", is_flag=True, help="Show only USER.md (what the agent has learned about you).")
@click.option("--session", "only_session", is_flag=True, help="Show only MEMORY.md (the current session snapshot).")
@click.option("--json", "as_json", is_flag=True, help="Emit structured JSON for scripting / CI.")
@click.option(
    "--history",
    is_flag=True,
    help="Show what changed instead of the current text (same as `audit log --memory`).",
)
@click.pass_context
def memory_show(ctx: click.Context, only_user: bool, only_session: bool, as_json: bool, history: bool) -> None:
    """Print the frozen-snapshot memory (MEMORY.md + USER.md) — keyless, offline, no model.

    The frozen-snapshot memory is the README's *first* headline bullet, yet its only
    reader was the `/memory` slash command inside a keyed `chat`: offline there was
    no way to answer "what has the agent learned about me?" (USER.md) or "what's in
    the current session snapshot?" (MEMORY.md) short of `cat`-ing the files by hand.
    This reads `<HERMES_HOME>/memories/{USER.md,MEMORY.md}` — the same home `doctor`
    / `--show-config` report — and prints each layer with its char count vs the
    configured truncation budget, so authors get the near/over-budget feedback loop
    `/memory` in chat never gave. Pure file read: no key, no model, no side effects.

    \b
      langstage-hermes memory show                 # both USER.md + MEMORY.md
      langstage-hermes memory show --user          # just USER.md
      langstage-hermes memory show --session       # just MEMORY.md
      langstage-hermes memory show --json          # {"user": {...}, "memory": {...}}
      langstage-hermes memory show --history       # what changed, and when (audit log --memory)

    A missing/empty layer prints a clear one-line message, never a traceback — the
    same graceful-empty contract as `memory notes`. `--json` emits stable keys
    (`path`, `exists`, `chars`, `limit`, `over_limit`, `enabled`, `content`) per layer
    (gh #101). A layer switched off in config is still printed, marked OFF (gh #231).
    """
    import json as _json

    from langstage_hermes.config import HermesConfig, hermes_home

    if history:
        # A thin alias for the audit log, so "what changed?" sits next to
        # "what is there?" (gh #222).
        layer = None
        if only_user != only_session:
            layer = "memory:user" if only_user else "memory:memory"
        ctx.invoke(audit_log_cmd, skill_name=layer, memory_only=True, as_json=as_json, limit=20, full=False)
        return

    cfg: Any = None
    try:
        cfg = HermesConfig.resolve()
        user_limit = cfg.memory_user_char_limit
        session_limit = cfg.memory_char_limit
    except Exception:
        # A malformed config must never turn an offline read into a traceback;
        # fall back to the documented defaults (SPEC §2).
        cfg = None
        user_limit, session_limit = 1375, 2200

    mem_dir = hermes_home() / "memories"

    # Default (no flags) shows both layers; either flag narrows to just that one.
    show_user = only_user or not only_session
    show_session = only_session or not only_user

    layers: list[tuple[str, str, int]] = []  # (json key, filename, char limit)
    if show_user:
        layers.append(("user", "USER.md", user_limit))
    if show_session:
        layers.append(("memory", "MEMORY.md", session_limit))

    def _read(fname: str) -> tuple[Path, str]:
        path = mem_dir / fname
        try:
            return path, (path.read_text(encoding="utf-8") if path.is_file() else "")
        except OSError:
            return path, ""

    if as_json:
        out: dict[str, Any] = {}
        for key, fname, limit in layers:
            path, text = _read(fname)
            out[key] = {
                "path": str(path),
                "exists": path.is_file(),
                "chars": len(text),
                "limit": limit,
                "over_limit": len(text) > limit,
                # False when the layer is switched off: on disk, but not what the agent sees (gh #231).
                "enabled": _memory_layer_off(key, cfg) is None,
                "content": text,
            }
        click.echo(_json.dumps(out))
        return

    shown_anything = False
    for key, fname, limit in layers:
        path, text = _read(fname)
        if text.strip():
            shown_anything = True
            chars = len(text)
            over = chars > limit
            budget = click.style(f"{chars:,} / {limit:,} chars", fg="yellow" if over else "bright_black")
            if over:
                # The runtime never truncates: the whole layer is injected, and the
                # memory tool rejects further adds until it's trimmed (gh #130).
                budget += click.style(
                    "  (over budget — injected in full; the memory tool rejects new entries until it is trimmed)",
                    fg="yellow",
                )
            off = _memory_layer_off(key, cfg)
            if off:
                budget += click.style(f"  {_memory_off_note(off)}", fg="yellow")
            click.echo(click.style(f"{fname}  ", fg="cyan", bold=True) + budget)
            click.echo(click.style(f"  {path}", fg="bright_black"))
            click.echo(text.rstrip("\n"))
            click.echo()
        else:
            noun = "user memory" if key == "user" else "session memory"
            off = _memory_layer_off(key, cfg)
            click.echo(click.style(f"no {noun} yet at {path}" + (f"  ({off})" if off else ""), fg="bright_black"))

    if not shown_anything:
        click.echo(
            click.style(
                "  Memory grows as the reflection subagent decides something is worth saving,",
                fg="bright_black",
            )
        )
        # `demo` alone never writes USER.md here: its loop runs in a throwaway home and
        # only its session is copied back (gh #114), so point at the kept home (gh #174).
        click.echo(
            click.style(
                '  or by user request ("remember that I prefer X" in `chat`). To see one populated without a key,',
                fg="bright_black",
            )
        )
        click.echo(
            click.style(
                "  run `langstage-hermes demo --keep-workspace`, then set HERMES_HOME to the kept workspace"
                " and run `langstage-hermes memory show`.",
                fg="bright_black",
            )
        )


# ``memory dump`` is a documented alias for ``memory show`` (gh #101).
memory.add_command(memory_show, name="dump")


# ── tools ──────────────────────────────────────────────────────────


@cli.command()
@click.option("--toolset", "toolset_filter", default=None, help="Show only one toolset.")
@click.option(
    "--implemented-only",
    is_flag=True,
    help="Hide stubbed toolsets (those declared by SPEC §11 but not yet implemented).",
)
def tools(toolset_filter: str | None, implemented_only: bool) -> None:
    """List declared toolsets and the tool names each ships.

    Shows the toolset taxonomy from SPEC §11 — both implemented sets
    (file, skills, memory, etc.) and stubbed-but-declared sets
    (homeassistant, spotify, etc.). Implemented sets the resolved config
    turns off (``agent.disabled_toolsets``, or ``cronjob`` without
    ``[cron] agent_tool = true``) are marked ✗, matching what the model is
    actually given (gh #220). For live check-status info, run
    ``langstage-hermes doctor``.
    """
    from langstage_hermes.tools.toolsets import (
        IMPLEMENTED_TOOLSETS,
        TOOLSETS,
        config_off_reason,
        given_tools_for,
        toolset_note,
    )

    try:
        cfg = _load_config()
    except Exception as e:  # a broken config shouldn't hide the taxonomy
        cfg = None
        click.echo(click.style(f"  (config not resolved, showing the static taxonomy: {e})", fg="yellow"))

    declared = sorted(TOOLSETS.keys())
    shown = 0
    any_off = False
    for ts in declared:
        if toolset_filter and ts != toolset_filter:
            continue
        is_impl = ts in IMPLEMENTED_TOOLSETS
        if implemented_only and not is_impl:
            continue
        off = config_off_reason(ts, cfg) if (is_impl and cfg is not None) else None
        any_off = any_off or bool(off)
        mark = ("✗" if off else "●") if is_impl else "○"
        # An implemented toolset lists the names the model is given, which for
        # deepagents' tools differ from the Hermes names in TOOLSETS (gh #205).
        # memory_recall is listed only when memory.provider binds it (gh #261).
        names = given_tools_for(ts, cfg) if is_impl else TOOLSETS[ts]
        header_color = "cyan" if (is_impl and not off) else "bright_black"
        if not is_impl:
            suffix = "  (declared, not bound into the agent)"
        elif off:
            suffix = f"  ({off}; not given to the model)"
        else:
            suffix = ""
        click.echo(
            click.style(f"  {mark} {ts:<20}", fg=header_color) + click.style(f" {len(names)} tool(s){suffix}", fg="bright_black")
        )
        for name in names:
            click.echo(click.style(f"      · {name}", fg="bright_black"))
        note = toolset_note(ts, cfg) if is_impl else None
        if note:
            click.echo(click.style(f"      ({note})", fg="yellow"))
        shown += 1
    if shown == 0:
        if toolset_filter and toolset_filter not in TOOLSETS:
            # A named toolset that doesn't exist is a lookup failure — exit 1, like
            # `skills show <missing>` (gh #134).
            click.echo(f"No toolset named {toolset_filter!r}. Try `langstage-hermes tools` for all.")
            sys.exit(1)
        if toolset_filter:
            click.echo(f"Toolset {toolset_filter!r} is declared but not implemented (hidden by --implemented-only).")
        else:
            click.echo("No toolsets declared.")
        return
    click.echo("")
    click.echo(click.style(f"  ● implemented  ({len(IMPLEMENTED_TOOLSETS)} of {len(TOOLSETS)})", fg="cyan"))
    if any_off:
        click.echo(click.style("  ✗ implemented but turned off by your config", fg="bright_black"))
    click.echo(click.style("  ○ declared but stubbed", fg="bright_black"))


# ── skills ─────────────────────────────────────────────────────────


@cli.group()
def skills() -> None:
    """Inspect / install / audit bundled and user skills."""


def _skill_library(*, with_audit: bool = True) -> Any:
    """Build a SkillLibrary from defaults (bundled + user + project).

    By default attaches the per-home audit log so CLI mutations land in
    the same ``skill_mutations`` table the agent writes to. Read-only
    commands (``list``, ``show``) pass ``with_audit=False`` to skip
    SQLite startup.
    """
    from langstage_hermes.config import HermesConfig, hermes_home
    from langstage_hermes.skills.library import SkillLibrary

    cfg = HermesConfig.resolve()
    # The agent's own search order (bundled < user < project < external_dirs), so
    # list/show/audit see the external skills the agent loads (gh #52) and the CLI
    # and agent agree that external dirs are read-only (gh #241).
    from langstage_hermes.skills.library import skill_search_dirs

    dirs, external = skill_search_dirs(cfg, home=hermes_home())
    audit_log = None
    if with_audit:
        from langstage_hermes.skills.audit import SkillAuditLog

        db_path = hermes_home() / "state.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        audit_log = SkillAuditLog(db_path=str(db_path))
    # Thread the disabled-skill config so `skills list`/`show` honor
    # skills.disabled / skills.platform_disabled instead of ignoring them (gh #74).
    lib = SkillLibrary(dirs=dirs, config=cfg.skills_filter_config(), audit_log=audit_log, external_dirs=external)
    if audit_log is not None:
        lib.set_mutation_context(source="cli")
    return lib


def _warn_skill_load_errors(lib: Any) -> None:
    """Print one stderr warning per SKILL.md the last scan had to drop.

    Uses the library's own ``format_load_error`` so this line and the
    ``__error__/<dir>: parse failure: ...`` row ``skills audit`` prints are
    generated from the same detection and the same wording (gh #81). Never
    changes the caller's exit code: a broken skill is a warning, not a failure.
    """
    from langstage_hermes.skills.library import format_load_error

    for err in getattr(lib, "load_errors", []):
        click.echo(click.style(f"warning: {format_load_error(err)}", fg="yellow"), err=True)


def _audit_log() -> Any:
    """Open the per-home skill-mutation log."""
    from langstage_hermes.config import hermes_home
    from langstage_hermes.skills.audit import SkillAuditLog

    db_path = hermes_home() / "state.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return SkillAuditLog(db_path=str(db_path))


@skills.command("list")
@click.option("--category", default=None, help="Filter by category.")
@click.option("--query", default="", help="Substring match against name or description.")
@click.option("--json", "as_json", is_flag=True, help="Emit structured JSON for scripting / CI.")
def skills_list(category: str | None, query: str, as_json: bool) -> None:
    """List discovered skills (bundled + user)."""
    lib = _skill_library()
    items = lib.list()
    # A SKILL.md with broken frontmatter is dropped from the library, so it just
    # isn't in `items` — and `skills list` is exactly where a user checks "did my
    # skill load?". Say so instead of leaving them to guess (gh #81). On **stderr**:
    # stdout here is a listing that gets piped/grepped, and this is a diagnostic,
    # not a row. Warning only — the exit code stays 0 and the other skills still
    # list, matching how the loader itself tolerates one bad file. Emitted before
    # any --category/--query filtering, since the drop is independent of the filter
    # (and the `No skills match.` path returns early). In --json mode we keep stdout
    # a single pure JSON object and carry the same drop signal inside it (see below),
    # so we skip the stderr warning here.
    if not as_json:
        _warn_skill_load_errors(lib)
    if category:
        items = [s for s in items if (s.category or "") == category]
    if query:
        q = query.lower()
        items = [s for s in items if q in s.name.lower() or q in s.description.lower()]
    if as_json:
        # Structured twin of the human listing — same filtered set, machine-
        # readable, so CI can assert bundle contents instead of scraping the
        # table (gh #90). Mirrors `search --json`: one object on stdout, exit 0,
        # stable keys, a `count`. Full (untruncated) descriptions; dropped skills
        # surface under `load_errors` rather than as stderr noise.
        import json as _json

        from langstage_hermes.skills.library import format_load_error

        payload = {
            "skills": [
                {
                    "name": s.name,
                    "category": s.category,
                    "description": s.description,
                    "version": s.version,
                    "path": str(s.path),
                }
                for s in sorted(items, key=lambda x: (x.category or "", x.name))
            ],
            "count": len(items),
            "load_errors": [format_load_error(e) for e in getattr(lib, "load_errors", [])],
        }
        click.echo(_json.dumps(payload, default=str))
        return
    if not items:
        click.echo("No skills match.")
        return
    # Group by category.
    by_cat: dict[str, list[Any]] = {}
    for s in items:
        by_cat.setdefault(s.category or "", []).append(s)
    for cat in sorted(by_cat):
        click.echo(click.style(f"\n  {cat or '(uncategorized)'}", fg="cyan"))
        for s in sorted(by_cat[cat], key=lambda x: x.name):
            desc = (s.description or "").replace("\n", " ").strip()
            if len(desc) > 80:
                desc = desc[:77] + "..."
            click.echo(f"    {s.name:<32}  {desc}")
    click.echo(click.style(f"\n  {len(items)} skill(s).", fg="bright_black"))


@skills.command("show")
@click.argument("name")
def skills_show(name: str) -> None:
    """Show full SKILL.md body for ``name``."""
    lib = _skill_library()
    skill = lib.get(name)
    if skill is None:
        click.echo(click.style(f"No skill named {name!r}.", fg="yellow"))
        sys.exit(1)
    click.echo(click.style(f"# {skill.name}", fg="cyan", bold=True))
    click.echo(click.style(f"  category: {skill.category or '(uncategorized)'}", fg="bright_black"))
    click.echo(click.style(f"  path: {skill.path}", fg="bright_black"))
    if skill.version:
        click.echo(click.style(f"  version: {skill.version}", fg="bright_black"))
    click.echo()
    click.echo(skill.description)
    click.echo()
    click.echo(click.style("─" * 60, fg="bright_black"))
    click.echo(skill.body)


# Entries a DIRECTORY install never copies into the skill library (gh #159).
# The library feeds the agent's context and is meant to be shareable, so secrets,
# VCS metadata and build/env junk must never ride along with a skill.
_INSTALL_SKIP_DIR_NAMES = frozenset({"node_modules", "__pycache__", "venv", "site-packages"})
_INSTALL_SKIP_FILE_SUFFIXES = (".pyc", ".pyo")


def _install_skip_reason(entry: Path) -> str | None:
    """Why ``entry`` (inside a skill dir being installed) is excluded, or ``None``.

    Rule: skip symlinks (they can point anywhere, e.g. ``~/.ssh``), every hidden
    name (``.git``, ``.env*``, ``.venv``, ``.DS_Store``, ...), dependency / cache /
    virtualenv directories (``node_modules``, ``__pycache__``, ``venv``, any dir
    holding a ``pyvenv.cfg``, ``*.egg-info``) and compiled Python files.
    Everything else — ``references/``, ``templates/``, ``assets/``, ``scripts/``
    and top-level support files — is part of the skill and is copied.
    """
    name = entry.name
    if entry.is_symlink():
        return "symlink"
    if name.startswith("."):
        return "hidden"
    if entry.is_dir():
        if name in _INSTALL_SKIP_DIR_NAMES or name.endswith(".egg-info") or (entry / "pyvenv.cfg").exists():
            return "dependency/cache dir"
        return None
    if name.endswith(_INSTALL_SKIP_FILE_SUFFIXES):
        return "compiled file"
    return None


def _copy_skill_dir(src: Path, dst: Path, *, rel: str = "") -> list[str]:
    """Copy a skill directory's contents minus excluded entries; return skipped paths."""
    skipped: list[str] = []
    dst.mkdir(parents=True, exist_ok=True)
    for entry in sorted(src.iterdir()):
        shown = f"{rel}{entry.name}"
        if not rel and entry.name == "SKILL.md":
            continue  # copied explicitly by the caller
        if _install_skip_reason(entry) is not None:
            skipped.append(shown + ("/" if entry.is_dir() and not entry.is_symlink() else ""))
            continue
        if entry.is_dir():
            skipped.extend(_copy_skill_dir(entry, dst / entry.name, rel=shown + "/"))
        elif entry.is_file():
            shutil.copy2(entry, dst / entry.name)
        else:
            skipped.append(shown)  # sockets, FIFOs, devices
    return skipped


@skills.command("install")
@click.argument("path", type=click.Path(exists=True, path_type=Path))
def skills_install(path: Path) -> None:
    """Install one skill into ``<HERMES_HOME>/skills/<name>/``.

    PATH may be a skill FILE or a skill DIRECTORY; either way the skill is
    installed under its frontmatter ``name``, not the source's name.

    \b
    - A FILE (``SKILL.md`` or a differently-named draft) installs ONLY that file,
      as ``SKILL.md``. Nothing next to it is copied — to ship support files
      (``references/``, ``templates/``, ``assets/``, ``scripts/``), install the
      skill's directory instead.
    - A DIRECTORY (holding ``SKILL.md``) installs the skill's contents, but never
      hidden entries (``.git``, ``.env*``, ``.venv``, ...), symlinks,
      ``node_modules``, ``__pycache__``, virtualenvs, ``*.egg-info`` or
      ``*.pyc``. Anything skipped is listed in the output.
    """
    from langstage_hermes.config import hermes_home
    from langstage_hermes.skills.validator import validate as validate_frontmatter

    # Honor the EXACT path given (gh #107): a directory resolves to its SKILL.md,
    # but a FILE is used as-is rather than swapped for a sibling SKILL.md — so
    # `install ./draft.md` acts on draft.md, and never silently installs a
    # DIFFERENT skill (the sibling) than the one the user named.
    if path.is_dir():
        src_dir = path
        skill_md = src_dir / "SKILL.md"
    else:
        skill_md = path
        src_dir = path.parent
    if not skill_md.is_file():
        click.echo(click.style(f"No SKILL.md found at {path}.", fg="yellow"))
        sys.exit(EXIT_FAIL)

    import frontmatter

    post = frontmatter.load(skill_md)
    fm = dict(post.metadata)
    # Install under the skill's own `name`, not the source dir's — so pointing
    # `install` at a working dir whose name differs from the skill name just works
    # (and the installed layout has parent-dir == name, which the validator wants).
    # (gh #-dogfood)
    raw_name = fm.get("name")
    install_name = raw_name if isinstance(raw_name, str) and raw_name else src_dir.name
    errs = validate_frontmatter(fm, parent_dir_name=install_name, body=post.content)
    if errs:
        click.echo(click.style("SKILL.md is invalid:", fg="red"))
        for e in errs:
            click.echo(f"  - {e}")
        sys.exit(EXIT_FAIL)

    target = hermes_home() / "skills" / install_name
    if target.exists():
        click.echo(click.style(f"Already installed at {target} — won't overwrite.", fg="yellow"))
        sys.exit(1)
    target.parent.mkdir(parents=True, exist_ok=True)
    # A FILE installs only itself (gh #159): its parent is an arbitrary working
    # dir (a repo root, ~/Downloads), so copying siblings would drag .env
    # secrets, .git/ and unrelated binaries into the library. The named file
    # always becomes SKILL.md, so what's installed is what was validated (gh #107).
    skipped: list[str] = []
    if path.is_dir():
        skipped = _copy_skill_dir(src_dir, target)
    else:
        target.mkdir()
    shutil.copy2(skill_md, target / "SKILL.md")
    # Land an audit row so `audit log` shows the install and `audit rollback`
    # behaves like any other create — honoring the `audit` group's promise that
    # "every CLI skill mutation appends a row." Best-effort: never fail an
    # otherwise-successful install on an audit-log hiccup. (gh #31)
    try:
        lib = _skill_library()
        lib.set_mutation_context(source="cli")
        lib.record_install(install_name, target / "SKILL.md")
    except Exception:
        pass  # audit logging is non-critical; never fail the install over it
    click.echo(click.style(f"Installed {install_name} → {target}", fg="green"))
    if skipped:
        click.echo(
            click.style(
                f"Skipped {len(skipped)} path(s) that are not part of a skill "
                "(hidden/VCS/secrets, symlinks, dependency or cache dirs):",
                fg="yellow",
            )
        )
        for rel in skipped[:20]:
            click.echo(f"  - {rel}")
        if len(skipped) > 20:
            click.echo(f"  ... and {len(skipped) - 20} more")


def _skills_remove(name: str) -> None:
    """Archive an installed skill and record a rollback-able delete mutation."""
    from langstage_hermes.skills.library import ReadOnlySkillError

    lib = _skill_library()
    try:
        removed = lib.delete(name)
    except ReadOnlySkillError as exc:
        # A bundled skill lives inside the installed package — removing it would
        # delete it for every HERMES_HOME on this interpreter (gh #154). An
        # external_dirs skill belongs to that checkout (gh #241).
        click.echo(click.style(str(exc), fg="yellow"))
        sys.exit(1)
    if removed:
        # Print the exact, runnable restore command: `audit rollback` needs the
        # delete's mutation id, which the bare hint never gave (gh #157).
        mutation_id = lib.last_mutation_id
        if mutation_id is not None:
            restore = f"restore with `langstage-hermes audit rollback {name} {mutation_id}`"
        else:
            restore = "the audit log was unavailable, so restore it by moving it back from skills/_archived/"
        click.echo(click.style(f"Removed {name} — archived under skills/_archived/; {restore}.", fg="green"))
    else:
        click.echo(click.style(f"No installed skill named {name!r}.", fg="yellow"))
        sys.exit(1)


@skills.command("remove")
@click.argument("name")
def skills_remove(name: str) -> None:
    """Uninstall a skill: archive it and record a rollback-able delete.

    `install` had no inverse — a manual `rm` left the audit log out of sync, and
    `audit rollback` refuses on a `create` ("no before-state"). This archives the
    skill (under skills/_archived/<name>-<ts>/, not a hard delete) and lands a
    `delete` audit row, so `audit rollback <name> <id>` restores it. Removing a
    user skill that shadows a bundled one re-exposes the bundled skill. (gh #39)

    A bundled skill (shipped inside the installed package) is refused with exit 1:
    removing it would change the install for every HERMES_HOME and user. Hide it
    with `skills.disabled` instead. (gh #154)
    """
    _skills_remove(name)


@skills.command("uninstall")
@click.argument("name")
def skills_uninstall(name: str) -> None:
    """Alias for `skills remove`."""
    _skills_remove(name)


@skills.command("audit")
@click.option("--json", "as_json", is_flag=True, help="Emit structured JSON for scripting / CI.")
def skills_audit(as_json: bool) -> None:
    """Validate every skill against agentskills.io rules."""
    lib = _skill_library()
    errs_by_skill = lib.validate_all()
    if as_json:
        # Structured validation report for CI (gh #90). One object on stdout,
        # stable keys, mirroring `search --json`. Every validated skill is listed
        # with its own `ok`/`errors`, plus roll-up `ok`/`skill_count`/`failed_count`.
        # The exit code is deliberately identical to the human command — 1 when any
        # skill fails — so `--json` changes only the rendering, never the contract
        # (and CI keeps the pass/fail signal without parsing).
        import json as _json

        results = [{"name": name, "ok": not errs, "errors": errs} for name, errs in sorted(errs_by_skill.items())]
        failed = [r for r in results if not r["ok"]]
        payload = {
            "ok": len(failed) == 0,
            "skill_count": len(results),
            "failed_count": len(failed),
            "results": results,
        }
        click.echo(_json.dumps(payload, default=str))
        if failed:
            sys.exit(1)
        return
    if not errs_by_skill:
        n = len(lib.list())
        click.echo(click.style(f"All {n} skill(s) pass validation.", fg="green"))
        return
    n_bad = 0
    for skill_name, errs in errs_by_skill.items():
        if not errs:
            continue
        n_bad += 1
        click.echo(click.style(f"  ✗ {skill_name}", fg="red"))
        for e in errs:
            click.echo(f"      {e}")
    if n_bad == 0:
        click.echo(click.style("All skills pass validation.", fg="green"))
    else:
        click.echo(click.style(f"\n  {n_bad} skill(s) failed validation.", fg="red"))
        sys.exit(1)


@skills.command("validate")
@click.argument("path", type=click.Path(exists=True, path_type=Path))
@click.option("--json", "as_json", is_flag=True, help="Emit structured JSON for scripting / CI.")
def skills_validate(path: Path, as_json: bool) -> None:
    """Validate a SKILL.md at PATH WITHOUT installing it — keyless, non-mutating.

    The keyless-preview counterpart to ``search`` (gh #79) and ``memory notes``
    (gh #94), for skill authoring: run the same agentskills.io frontmatter
    validator ``skills install`` / ``skills audit`` use, against an arbitrary
    working tree, and write nothing — no copy into ``<HERMES_HOME>/skills`` and no
    ``audit`` row (the side effects that made ``skills install`` an awkward
    "did I get the frontmatter right?" check). Drops straight into a pre-commit
    hook or a CI gate for a skills repo (gh #98):

    \b
      langstage-hermes skills validate ./my-skill [--json]

    PATH mirrors ``skills install``: a SKILL.md file OR a directory containing
    one. Exit 0 when valid, 1 when invalid.
    """
    import json as _json

    from langstage_hermes.skills.validator import validate as validate_frontmatter

    # Honor the EXACT path given (gh #107): a directory resolves to its SKILL.md
    # (the documented convention), but a FILE is validated as-is — never swapped
    # for a sibling SKILL.md in the same directory. Pointing this at an invalid
    # draft that happens to sit next to a valid SKILL.md must report the DRAFT as
    # invalid, not a false `✓ valid` about the sibling — this command is
    # advertised as a CI/pre-commit gate, so a false PASS on a different file
    # defeats its whole purpose.
    if path.is_dir():
        skill_md = path / "SKILL.md"
    else:
        skill_md = path

    def _fail(errors: list[str], *, name: str | None = None) -> NoReturn:
        if as_json:
            click.echo(_json.dumps({"path": str(skill_md), "name": name, "valid": False, "errors": errors}))
        else:
            click.echo(click.style("SKILL.md is invalid:", fg="red"))
            for e in errors:
                click.echo(f"  - {e}")
        sys.exit(1)

    if not skill_md.is_file():
        # Only reachable for a directory with no SKILL.md — a file PATH always
        # exists (click's exists=True) and is used verbatim above.
        _fail([f"no SKILL.md found at {path}"])

    import frontmatter

    # A SKILL.md whose YAML won't even parse is an authoring error too — report it
    # cleanly (as `skills audit` does) instead of leaking a traceback.
    try:
        post = frontmatter.load(skill_md)
    except Exception as exc:
        _fail([f"parse failure: {exc}"])

    fm = dict(post.metadata)
    # Mirror `skills install`'s parent-dir resolution exactly, so `validate`
    # predicts install's verdict: install lands the skill under its frontmatter
    # `name` (falling back to the source dir), and validates the name against that.
    raw_name = fm.get("name")
    install_name = raw_name if isinstance(raw_name, str) and raw_name else skill_md.parent.name
    errs = validate_frontmatter(fm, parent_dir_name=install_name, body=post.content)
    display_name = raw_name if isinstance(raw_name, str) and raw_name else None
    if errs:
        _fail(errs, name=display_name)

    if as_json:
        click.echo(_json.dumps({"path": str(skill_md), "name": display_name, "valid": True, "errors": []}))
    else:
        click.echo(click.style(f"✓ valid — {display_name or install_name}", fg="green"))


# ── audit ──────────────────────────────────────────────────────────


@cli.group()
def audit() -> None:
    """Inspect / roll back the skill and memory mutation log.

    Every ``skill_manage`` action the agent runs, every CLI skill mutation,
    and every change the agent makes to USER.md / MEMORY.md appends a row to
    ``<HERMES_HOME>/state.db``. Use this group to see what changed and to
    revert. Memory rows are named ``memory:user`` and ``memory:memory``.
    """


def _format_mutation_row(row: Any, *, full: bool = False) -> str:
    """Render a :class:`MutationRow` for terminal output."""
    from datetime import datetime

    ts = datetime.fromtimestamp(row.timestamp).strftime("%Y-%m-%d %H:%M:%S")
    source = row.source or "?"
    head = f"#{row.id}  {ts}  {row.action:<10s}  {row.skill_name}  ({source})"
    lines = [head]
    if getattr(row, "kind", "skill") == "memory":
        # A memory row is only useful with the text that changed: one clipped
        # line per entry here, the whole layer in `audit show` (gh #222).
        from langstage_hermes.memory.audit import _short, describe_change

        removed, added = describe_change(row)
        lines.extend(f"    - {_short(e)}" for e in removed)
        lines.extend(f"    + {_short(e)}" for e in added)
    # Which conversation made the change, for skills as for memory (gh #224);
    # `--full` prints it below with the rest of the row.
    if row.session_id and not full:
        lines.append(f"    session: {row.session_id}")
    if not full:
        return "\n".join(lines)
    if row.skill_path:
        lines.append(f"    path: {row.skill_path}")
    if row.session_id:
        lines.append(f"    session: {row.session_id}")
    if row.tool_call_id:
        lines.append(f"    tool_call_id: {row.tool_call_id}")
    if row.before_hash:
        lines.append(f"    before sha256: {row.before_hash[:12]}…")
    if row.after_hash:
        lines.append(f"    after  sha256: {row.after_hash[:12]}…")
    return "\n".join(lines)


@audit.command("log")
@click.option(
    "--skill",
    "skill_name",
    default=None,
    help="Restrict to one skill, or one memory layer (memory:user / memory:memory).",
)
@click.option("--memory", "memory_only", is_flag=True, help="Only memory changes (USER.md / MEMORY.md).")
@click.option("--skills", "skills_only", is_flag=True, help="Only skill changes.")
@click.option("--limit", type=int, default=20, show_default=True, help="Max rows to show.")
@click.option("--full", is_flag=True, help="Show full row details (path, hashes, session).")
@click.option("--json", "as_json", is_flag=True, help="Emit structured JSON for scripting / CI.")
def audit_log_cmd(
    skill_name: str | None,
    limit: int,
    full: bool,
    as_json: bool,
    memory_only: bool = False,
    skills_only: bool = False,
) -> None:
    """Print recent skill and memory mutations, most recent first.

    Each row names who made the change, ``agent``, ``review`` (the review that
    runs after a turn, which writes skills and memory on its own) or ``cli``, and
    the session it happened in (``search`` prints the session id next to each
    hit). A memory row also shows the entry that was taken out (``-``) and the
    entry that was written (``+``). Undo one with
    ``audit rollback memory:user <MUTATION_ID>``.
    """
    if memory_only and skills_only:
        raise click.UsageError("--memory and --skills are mutually exclusive.")
    kind = "memory" if memory_only else "skill" if skills_only else None
    log = _audit_log()
    rows = log.list(skill_name=skill_name, limit=limit, kind=kind)
    # An edit made in an editor bypasses the log; say so when a layer on disk no
    # longer matches its newest recorded change (gh #222).
    drift: list[tuple[str, Any]] = []
    if not skills_only:
        from langstage_hermes.memory.audit import audit_name, disk_drift

        for target in ("user", "memory"):
            if skill_name is not None and skill_name != audit_name(target):
                continue
            try:
                latest = disk_drift(log, target)
            except Exception:  # never fail the listing over the drift check
                latest = None
            if latest is not None:
                drift.append((target, latest))
    if as_json:
        # Structured mutation log for CI — diff skill state across runs (gh #90).
        # One object on stdout, exit 0, mirroring `search --json`. Honors --skill /
        # --limit (they feed the query). `--full` is a human-display toggle; JSON is
        # always complete, carrying every scalar field (the raw epoch `timestamp`,
        # both hashes) but NOT the SKILL.md blobs — those belong to `audit show`.
        import json as _json

        payload = {
            "mutations": [
                {
                    "id": r.id,
                    "timestamp": r.timestamp,
                    "skill_name": r.skill_name,
                    "action": r.action,
                    "source": r.source,
                    "session_id": r.session_id,
                    "tool_call_id": r.tool_call_id,
                    "skill_path": r.skill_path,
                    "before_hash": r.before_hash,
                    "after_hash": r.after_hash,
                    # Memory rows carry two more keys; a skill row's keys are
                    # unchanged. Entry text stays out, as SKILL.md does (gh #222).
                    **({"kind": "memory", "target": r.memory_target} if r.kind == "memory" else {}),
                }
                for r in rows
            ],
            "count": len(rows),
        }
        if drift:
            payload["memory_drift"] = [{"target": t, "last_mutation_id": latest.id} for t, latest in drift]
        click.echo(_json.dumps(payload, default=str))
        return
    if not rows:
        if skill_name:
            click.echo(f"No mutations recorded for {skill_name!r}.")
        elif memory_only:
            click.echo("No memory mutations recorded yet.")
        else:
            click.echo("No skill mutations recorded yet.")
    for r in rows:
        click.echo(_format_mutation_row(r, full=full))
    for target, latest in drift:
        fname = "USER.md" if target == "user" else "MEMORY.md"
        click.echo(
            click.style(
                f"note: {fname} on disk differs from its last recorded change (#{latest.id}); it was edited "
                f"outside the agent. See `langstage-hermes audit diff memory:{target} {latest.id}`.",
                fg="yellow",
            ),
            err=True,
        )


@audit.command("show")
@click.argument("mutation_id", type=int)
@click.option("--diff", "show_diff", is_flag=True, help="Show unified diff of before vs after.")
def audit_show_cmd(mutation_id: int, show_diff: bool) -> None:
    """Show full content (or diff) of a single mutation."""

    log = _audit_log()
    row = log.get(mutation_id)
    if row is None:
        click.echo(click.style(f"mutation #{mutation_id} not found", fg="red"))
        sys.exit(1)
    click.echo(_format_mutation_row(row, full=True))
    click.echo("")
    if show_diff:
        from langstage_hermes.skills.audit import render_unified_diff

        diff = render_unified_diff(
            row.before_content or b"",
            row.after_content or b"",
            fromfile=f"{row.skill_name}@before",
            tofile=f"{row.skill_name}@after",
        )
        click.echo(diff if diff else "(no textual change)")
        return
    if row.before_content is not None:
        click.echo(click.style("--- before ---", fg="yellow"))
        click.echo(row.before_content.decode("utf-8", errors="replace"))
    if row.after_content is not None:
        click.echo(click.style("--- after ---", fg="green"))
        click.echo(row.after_content.decode("utf-8", errors="replace"))


@audit.command("diff")
@click.argument("skill_name")
@click.argument("mutation_id", type=int)
def audit_diff_cmd(skill_name: str, mutation_id: int) -> None:
    """Diff the SKILL.md on disk against the recorded ``after_content`` of MUTATION_ID.

    SKILL_NAME may be a memory layer (``memory:user`` / ``memory:memory``): the
    diff then shows what changed in USER.md / MEMORY.md since that mutation.
    """
    from langstage_hermes.memory import audit as memory_audit
    from langstage_hermes.skills.audit import RollbackError

    log = _audit_log()
    try:
        if memory_audit.is_memory_name(skill_name):
            diff_text = memory_audit.diff_against_disk(log, skill_name, mutation_id)
        else:
            diff_text = log.diff_against_disk(skill_name, mutation_id)
    except RollbackError as exc:
        click.echo(click.style(str(exc), fg="red"))
        sys.exit(1)
    if not diff_text:
        click.echo(f"No drift — disk matches mutation #{mutation_id}.")
        return
    click.echo(diff_text)


def _audit_rollback_memory(log: Any, name: str, mutation_id: int, yes: bool) -> None:
    """``audit rollback memory:<target> <id>``: undo one memory change (gh #222)."""
    from langstage_hermes.memory import audit as memory_audit
    from langstage_hermes.skills.audit import RollbackError

    try:
        plan = memory_audit.preview_revert(log, name, mutation_id)
    except RollbackError as exc:
        click.echo(click.style(str(exc), fg="red"))
        sys.exit(1)

    def _show(plan: Any) -> None:
        for e in plan.taken_out:
            click.echo(f"    - {e}")
        for e in plan.put_back:
            click.echo(f"    + {e}")
        for e in plan.already_present:
            click.echo(click.style(f"    = already there: {e}", fg="bright_black"))

    fname = memory_audit.filename_for(plan.target)
    if not yes:
        click.echo(_format_mutation_row(log.get(mutation_id), full=True))
        click.echo(click.style(f"\nThis will change {plan.path}:", fg="yellow"))
        _show(plan)
        click.echo("Every other entry stays as it is.")
        if not click.confirm("Proceed?", default=False):
            click.echo("Cancelled.")
            return
    try:
        plan, new_id = memory_audit.rollback_memory(log, name, mutation_id, source="cli")
    except RollbackError as exc:
        click.echo(click.style(str(exc), fg="red"))
        sys.exit(1)
    click.echo(click.style(f"✓ undid mutation #{mutation_id} in {fname} ({plan.path})", fg="green"))
    if yes:
        _show(plan)
    if new_id is not None:
        click.echo(f"  recorded as #{new_id}; `langstage-hermes audit rollback {name} {new_id}` undoes this rollback.")
    else:
        click.echo(click.style("  note: the rollback itself could not be recorded in the audit log.", fg="yellow"))
    click.echo("  It reaches the agent's prompt from the next session on.")


@audit.command("rollback")
@click.argument("skill_name")
@click.argument("mutation_id", type=int)
@click.option("--yes", is_flag=True, help="Skip the confirmation prompt (use in scripts).")
def audit_rollback_cmd(skill_name: str, mutation_id: int, yes: bool) -> None:
    """Restore SKILL_NAME to the state recorded *before* MUTATION_ID.

    The rollback itself is logged as a new mutation (action=``rollback``),
    so the audit history remains complete. Get the MUTATION_ID from
    ``hermes audit log``.

    For a memory layer (``memory:user`` / ``memory:memory``) the rollback undoes
    that one change and leaves every other entry alone: the entry the mutation
    removed or replaced comes back, and the entry it wrote goes. If that entry
    has been changed since, or the result would not fit the layer's char limit,
    nothing is changed and the reason is printed. Keyless and offline.
    """
    from langstage_hermes.memory import audit as memory_audit
    from langstage_hermes.skills.audit import RollbackError

    log = _audit_log()
    if memory_audit.is_memory_name(skill_name):
        _audit_rollback_memory(log, skill_name, mutation_id, yes)
        return
    target = log.get(mutation_id)
    if target is None:
        click.echo(click.style(f"mutation #{mutation_id} not found", fg="red"))
        sys.exit(1)
    if target.skill_name != skill_name:
        click.echo(
            click.style(
                f"mutation #{mutation_id} is for skill {target.skill_name!r}, not {skill_name!r}",
                fg="red",
            )
        )
        sys.exit(1)
    if target.before_content is None:
        click.echo(
            click.style(
                f"mutation #{mutation_id} was a {target.action} with no before-state — nothing to roll back to.",
                fg="red",
            )
        )
        sys.exit(1)
    if not yes:
        click.echo(_format_mutation_row(target, full=True))
        click.echo(
            click.style(
                f"\nThis will rewrite {target.skill_path} with its pre-mutation content.",
                fg="yellow",
            )
        )
        if not click.confirm("Proceed?", default=False):
            click.echo("Cancelled.")
            return
    try:
        path = log.rollback_to(skill_name, mutation_id, source="cli")
    except RollbackError as exc:
        click.echo(click.style(f"rollback failed: {exc}", fg="red"))
        sys.exit(1)
    click.echo(click.style(f"Rolled back {skill_name} → {path}", fg="green"))


# ── cron ───────────────────────────────────────────────────────────


@cli.group()
def cron() -> None:
    """Manage scheduled cron jobs (SPEC §14)."""


def _cron_job_json(job: dict[str, Any]) -> dict[str, Any]:
    """Stable, machine-readable projection of a job dict for ``--json`` (gh #109).

    Picks the scalar fields a scheduler/monitor needs — id, name, schedule
    (display form), lifecycle state, run timestamps, last status, per-job model —
    out of the ~30-field internal record, mirroring the "one object with stable
    keys" convention the other ``--json`` surfaces use.
    """
    return {
        "id": job.get("id"),
        "name": job.get("name"),
        "schedule": job.get("schedule_display"),
        "state": job.get("state"),
        "next_run": job.get("next_run_at"),
        "last_run": job.get("last_run_at"),
        "last_status": job.get("last_status"),
        "model": job.get("model"),
        "workdir": job.get("workdir"),
    }


@cron.command("list")
@click.option("--json", "as_json", is_flag=True, help="Emit structured JSON for scripting / CI.")
def cron_list(as_json: bool) -> None:
    """List all scheduled cron jobs."""
    import json as _json

    from langstage_hermes.cron.jobs import list_jobs

    items = list_jobs()
    if as_json:
        # One object on stdout with stable keys, mirroring `search`/`skills list`
        # --json; the fixed-width human table is awkward to parse (gh #109).
        jobs = [_cron_job_json(job) for job in items]
        click.echo(_json.dumps({"jobs": jobs, "count": len(jobs)}, default=str))
        return
    if not items:
        click.echo("No cron jobs scheduled.")
        return
    for job in items:
        click.echo(
            f"  {job['id']}  {job.get('name', '?'):<30} "
            f"[{job.get('schedule_display', '?'):<20}] "
            f"state={job.get('state', '?'):<10} "
            f"next={job.get('next_run_at') or '—'}" + (f"  dir={job['workdir']}" if job.get("workdir") else "")
        )


@cron.command("create")
@click.option("--prompt", "prompt", required=True, help="Prompt to run on schedule.")
@click.option(
    "--schedule",
    "schedule_expr",
    required=True,
    help="Schedule: '30m' / 'every 2h', a cron expression ('0 9 * * MON-FRI', '@daily') or 'once at 2026-06-15T09:00'.",
)
@click.option("--name", default=None, help="Friendly name (defaults to first 50 chars of prompt).")
@click.option("--model", default=None, help="Per-job model override.")
@click.option(
    "--workdir",
    default=None,
    type=click.Path(exists=True, file_okay=False),
    help="Directory the job runs in (default: the workspace root, else the current directory).",
)
@click.option("--json", "as_json", is_flag=True, help="Emit structured JSON for scripting / CI.")
def cron_create(prompt: str, schedule_expr: str, name: str | None, model: str | None, workdir: str | None, as_json: bool) -> None:
    """Create a new cron job. It runs in the directory it was created in."""
    import json as _json

    from langstage_hermes.cron.jobs import create_job

    if not workdir:
        # The resolved workspace root (env > [workspace] root in the toml > cwd), the
        # value --show-config prints and chat's /cron create uses (gh #255).
        try:
            root = _load_config().workspace_root
        except Exception:  # an unreadable config falls back to the core accessor
            root = None
        if root:
            workdir = str(root)
            # A workspace root that doesn't exist yet is created, as chat does for the
            # same value; otherwise every run would fail with "workdir missing" (gh #259).
            try:
                Path(workdir).expanduser().mkdir(parents=True, exist_ok=True)
            except OSError as e:
                msg = f"workspace root {workdir} can't be created ({e}); set --workdir or fix [workspace] root"
                if as_json:
                    click.echo(_json.dumps({"error": msg}))
                else:
                    click.echo(click.style(f"Error: {msg}", fg="red"), err=True)
                sys.exit(EXIT_USAGE)

    try:
        job = create_job(prompt, schedule_expr, name=name, model=model, workdir=workdir)
    except ValueError as e:
        # An invalid --schedule is a usage error (64, ADR 0007); emit the reason as
        # a parseable object in --json mode instead of the human stderr line.
        if as_json:
            click.echo(_json.dumps({"error": str(e)}))
        else:
            click.echo(click.style(f"Error: {e}", fg="red"), err=True)
        sys.exit(EXIT_USAGE)
    if as_json:
        click.echo(
            _json.dumps(
                {
                    "id": job["id"],
                    "name": job["name"],
                    "schedule": job.get("schedule_display"),
                    "next_run": job.get("next_run_at"),
                    "workdir": job.get("workdir"),
                },
                default=str,
            )
        )
    else:
        click.echo(f"Created cron job {job['id']} ({job['name']}); next run {job['next_run_at']}; runs in {job['workdir']}.")


@cron.command("delete")
@click.argument("id")
@click.option("--json", "as_json", is_flag=True, help="Emit structured JSON for scripting / CI.")
def cron_delete(id: str, as_json: bool) -> None:
    """Delete a cron job by ID."""
    import json as _json

    from langstage_hermes.cron.jobs import delete_job

    if delete_job(id):
        click.echo(_json.dumps({"id": id, "action": "delete", "ok": True}) if as_json else "Deleted.")
    else:
        # A missing id is a lookup failure, not a no-op success — exit 1 like
        # every other not-found path (`skills remove`, `audit rollback`) so a
        # CI/script wrapper can tell a typo'd id from a real delete (gh #97). The
        # --json path preserves that exit code (gh #109).
        if as_json:
            click.echo(_json.dumps({"id": id, "action": "delete", "ok": False, "error": "not found"}))
        else:
            click.echo(f"No cron job with id {id!r}.")
        sys.exit(1)


@cron.command("pause")
@click.argument("id")
@click.option("--reason", default="", help="Optional reason recorded in paused_reason.")
@click.option("--json", "as_json", is_flag=True, help="Emit structured JSON for scripting / CI.")
def cron_pause(id: str, reason: str, as_json: bool) -> None:
    """Pause a cron job (disables without deleting)."""
    import json as _json

    from langstage_hermes.cron.jobs import pause_job

    if pause_job(id, reason):
        click.echo(_json.dumps({"id": id, "action": "pause", "ok": True}) if as_json else "Paused.")
    else:
        if as_json:
            click.echo(_json.dumps({"id": id, "action": "pause", "ok": False, "error": "not found"}))
        else:
            click.echo(f"No cron job with id {id!r}.")
        sys.exit(1)  # not-found → exit 1, matching the CLI norm (gh #97)


@cron.command("resume")
@click.argument("id")
@click.option("--json", "as_json", is_flag=True, help="Emit structured JSON for scripting / CI.")
def cron_resume(id: str, as_json: bool) -> None:
    """Resume a paused cron job."""
    import json as _json

    from langstage_hermes.cron.jobs import resume_job

    if resume_job(id):
        click.echo(_json.dumps({"id": id, "action": "resume", "ok": True}) if as_json else "Resumed.")
    else:
        if as_json:
            click.echo(_json.dumps({"id": id, "action": "resume", "ok": False, "error": "not found"}))
        else:
            click.echo(f"No cron job with id {id!r}.")
        sys.exit(1)  # not-found → exit 1, matching the CLI norm (gh #97)


@cron.command("run-due")
@click.option("--json", "as_json", is_flag=True, help="Emit structured JSON for scripting / CI.")
def cron_run_due(as_json: bool) -> None:
    """Run a single tick — execute every due job and exit."""
    import json as _json

    from langstage_hermes.cron.jobs import get_job
    from langstage_hermes.cron.scheduler import HermesCron

    results = HermesCron().tick()
    if as_json:
        # A JSON summary of what fired + whether anything failed is what makes an
        # external tick loop observable without log-scraping (gh #109). Name is a
        # best-effort lookup — a one-shot at its repeat limit is auto-deleted after
        # it runs, so its record may already be gone.
        ran = [
            {
                "id": r.get("job_id"),
                "name": (get_job(r.get("job_id")) or {}).get("name"),
                "status": "ok" if r.get("success") else "error",
                "error": r.get("error"),
            }
            for r in results
        ]
        click.echo(_json.dumps({"ran": ran, "count": len(ran)}, default=str))
    else:
        click.echo(f"Tick complete: {len(results)} job(s) run.")
        for r in results:
            click.echo(f"  {r['job_id']}: {'ok' if r['success'] else 'error'}")
    # An external tick loop (crontab, a systemd timer, a CI schedule) reads only the
    # exit code, so a job whose turn failed must fail the tick: the family's failure
    # code (ADR 0007), with or without --json. stdout stays the per-job detail; the
    # one-line summary goes to stderr. Nothing due, or every job ok, stays 0. The
    # long-running `cron daemon` keeps going after a failed job (gh #238).
    failed = [r.get("job_id") for r in results if not r.get("success")]
    if failed:
        click.echo(
            f"error: {len(failed)} of {len(results)} cron job(s) failed: {', '.join(map(str, failed))}",
            err=True,
        )
        sys.exit(EXIT_FAIL)


@cron.command("daemon")
def cron_daemon() -> None:
    """Run the cron daemon forever (alias for ``python -m langstage_hermes.cron``)."""
    from langstage_hermes.cron.__main__ import main as cron_main

    sys.exit(cron_main())


# ── curator ────────────────────────────────────────────────────────


@cli.group()
def curator() -> None:
    """Skill curator lifecycle controls (SPEC §9 + §10)."""


def _curator_store() -> Any:
    """Open the SQLite store at ``<HERMES_HOME>/state.db``."""
    from langstage_hermes.config import hermes_home
    from langstage_hermes.store.sqlite_fts import SqliteFtsStore

    db_path = hermes_home() / "state.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteFtsStore(db_path=str(db_path))


def _curator_state_get() -> dict[str, Any]:
    from langstage_hermes.curator import _load_curator_state

    return _load_curator_state(_curator_store())


def _curator_state_save(state: dict[str, Any]) -> None:
    from langstage_hermes.curator import _save_curator_state

    _save_curator_state(_curator_store(), state)


def _fmt_ts(ts: float | None) -> str:
    if not ts:
        return "—"
    import datetime as dt

    return dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


@curator.command("status")
def curator_status() -> None:
    """Print curator state (last run, last activity, paused flag, pinned skills)."""
    state = _curator_state_get()
    cfg = _load_config()
    last_run = float(state.get("last_run_at") or 0.0)
    last_act = float(state.get("last_user_activity") or 0.0)
    paused = bool(state.get("paused", False))
    interval_s = cfg.curator_interval_hours * 3600

    click.echo(click.style("Curator state", fg="cyan", bold=True))
    click.echo(f"  enabled:           {cfg.curator_enabled}")
    click.echo(f"  paused:            {paused}")
    click.echo(f"  interval:          {cfg.curator_interval_hours} h ({cfg.curator_interval_hours / 24:.1f} d)")
    click.echo(f"  min idle:          {cfg.curator_min_idle_hours} h")
    click.echo(f"  stale after:       {cfg.curator_stale_after_days} d")
    click.echo(f"  archive after:     {cfg.curator_archive_after_days} d")
    click.echo(f"  last_run_at:       {_fmt_ts(last_run)}")
    click.echo(f"  last_user_act.:    {_fmt_ts(last_act)}")

    import time

    now = time.time()
    if last_run > 0:
        next_run = last_run + interval_s
        delta_h = (next_run - now) / 3600
        if delta_h > 0:
            click.echo(click.style(f"  next eligible:     {_fmt_ts(next_run)}  (~{delta_h:.1f}h)", fg="bright_black"))
        else:
            click.echo(click.style(f"  next eligible:     overdue by {-delta_h:.1f}h", fg="yellow"))

    # Pinned skills
    lib = _skill_library()
    pinned = [s for s in lib.list() if s.pinned]
    if pinned:
        click.echo(click.style(f"\nPinned skills ({len(pinned)}):", fg="cyan"))
        for s in sorted(pinned, key=lambda x: x.name):
            click.echo(f"  · {s.name}")
    else:
        click.echo(click.style("\nPinned skills: none", fg="bright_black"))


@curator.command("run")
@click.option("--dry-run", is_flag=True, help="Print proposed actions without writing.")
def curator_run(dry_run: bool) -> None:
    """Manually run a curator lifecycle pass now (mark stale + archive).

    Bypasses the interval + idle gates — useful for one-off cleanup.
    """
    from langstage_hermes.curator import mark_stale_and_archive, read_skill_last_used

    cfg = _load_config()
    lib = _skill_library()
    # Age skills by recorded agent usage (skill_view / skill_manage stamps), not
    # just SKILL.md mtime — the same signal the in-agent CuratorMiddleware reads
    # (gh #141).
    store = _curator_store()

    def _last_used(name: str) -> float | None:
        return read_skill_last_used(store, name)

    if dry_run:
        # Run against a no-op library wrapper so nothing persists.
        class _Wrap:
            def __init__(self, inner: Any) -> None:
                self._i = inner

            def list(self) -> Any:
                return self._i.list()

            def update_frontmatter(self, *a: Any, **k: Any) -> Any:
                return None

            def delete(self, *a: Any, **k: Any) -> Any:
                return True

        result = mark_stale_and_archive(
            _Wrap(lib),
            stale_days=cfg.curator_stale_after_days,
            archive_days=cfg.curator_archive_after_days,
            state_meta_get=_last_used,
        )
        click.echo(click.style("(dry-run — no changes written)", fg="yellow"))
    else:
        result = mark_stale_and_archive(
            lib,
            stale_days=cfg.curator_stale_after_days,
            archive_days=cfg.curator_archive_after_days,
            state_meta_get=_last_used,
        )
        import time

        state = _curator_state_get()
        state["last_run_at"] = time.time()
        _curator_state_save(state)

    click.echo(click.style("Curator pass", fg="cyan", bold=True))
    for key in ("marked_stale", "archived", "skipped_pinned"):
        names = result.get(key, [])
        label = key.replace("_", " ")
        if names:
            click.echo(f"  {label} ({len(names)}):")
            for n in names:
                click.echo(f"    · {n}")
        else:
            click.echo(click.style(f"  {label}: none", fg="bright_black"))


@curator.command("pause")
def curator_pause() -> None:
    """Pause the curator's scheduled runs inside chat turns (`curator run` still works)."""
    state = _curator_state_get()
    state["paused"] = True
    _curator_state_save(state)
    click.echo("Curator paused. Resume with `curator resume`.")


@curator.command("resume")
def curator_resume() -> None:
    """Resume the curator's scheduled runs."""
    state = _curator_state_get()
    state["paused"] = False
    _curator_state_save(state)
    click.echo("Curator resumed.")


def _set_pinned(name: str, value: bool) -> int:
    # The agent's skill_manage(pin) writer, so CLI and agent pins land on the same
    # `metadata.hermes.pinned` key the curator reads (gh #119).
    from langstage_hermes.skills.tools import _action_pin

    lib = _skill_library()
    if lib.get(name) is None:
        click.echo(click.style(f"No skill named {name!r}.", fg="yellow"))
        return 1
    lib.set_mutation_context(source="cli")
    try:
        _action_pin(lib, name=name, pinned=value)
    except ValueError as exc:  # incl. BundledSkillError — never rewrite the installed package
        click.echo(click.style(str(exc), fg="yellow"))
        return 1
    verb = "pinned" if value else "unpinned"
    click.echo(click.style(f"{verb}: {name}", fg="green"))
    return 0


@curator.command("pin")
@click.argument("name")
def curator_pin(name: str) -> None:
    """Pin skill ``name`` so the curator never archives it."""
    sys.exit(_set_pinned(name, True))


@curator.command("unpin")
@click.argument("name")
def curator_unpin(name: str) -> None:
    """Unpin skill ``name`` so it's eligible for curator lifecycle."""
    sys.exit(_set_pinned(name, False))


# ── plugins ────────────────────────────────────────────────────────


@cli.group()
def plugins() -> None:
    """Discover / enable / disable plugins (SPEC §15)."""


@plugins.command("list")
def plugins_list() -> None:
    """List discovered plugins from all four sources."""
    from langstage_hermes.plugins.loader import HermesPluginLoader

    cfg = _load_config()
    loader = HermesPluginLoader(
        enabled=cfg.plugins_enabled or None,
        disabled=cfg.plugins_disabled,
    )
    loaded = loader.discover()
    if not loaded:
        click.echo("No plugins discovered.")
        return
    for p in loaded:
        flag = "on " if p.enabled else "off"
        click.echo(
            f"  [{flag}] {p.name:<24} ({p.source:<11}) "
            f"v{p.version or '?':<8} {p.description or ''}" + (f"  — {p.error}" if p.error else "")
        )


def _plugin_toggle_hint(name: str, enable: bool) -> int:
    """Tell the user how to enable/disable ``name``; the CLI doesn't edit config (gh #194).

    These verbs used to print "TBD" and exit 0, so a script took them as done.
    Plugins are configured in TOML (``[plugins].disabled``, or an ``enabled``
    allowlist) or ``LANGSTAGE_HERMES_PLUGINS_DISABLED``; writing the user's TOML
    would lose its comments, so the command names the exact setting instead and
    exits 1, because nothing changed. An unknown name is rejected like every
    other not-found path.
    """
    from langstage_hermes.config import _hermes_global_toml_path
    from langstage_hermes.plugins.loader import HermesPluginLoader

    cfg = _load_config()
    known = {p.name for p in HermesPluginLoader(enabled=cfg.plugins_enabled or None, disabled=cfg.plugins_disabled).discover()}
    if name not in known:
        click.echo(click.style(f"No plugin named {name!r}. See `langstage-hermes plugins list`.", fg="red"), err=True)
        return EXIT_FAIL
    verb = "enable" if enable else "disable"
    click.echo(f"`plugins {verb}` doesn't edit your config. To {verb} {name!r}:", err=True)
    if enable:
        click.echo(f"  remove {name!r} from [plugins] disabled = [...] in {_hermes_global_toml_path()}", err=True)
        click.echo("  (or ./langstage-hermes.toml, or LANGSTAGE_HERMES_PLUGINS_DISABLED)", err=True)
        if cfg.plugins_enabled:
            click.echo(f"  and add it to the [plugins] enabled allowlist: {cfg.plugins_enabled!r}", err=True)
    else:
        click.echo(f"  add it to [plugins] disabled = [...] in {_hermes_global_toml_path()}", err=True)
        click.echo(f"  or set LANGSTAGE_HERMES_PLUGINS_DISABLED={name}", err=True)
    return EXIT_FAIL


@plugins.command("enable")
@click.argument("name")
def plugins_enable(name: str) -> None:
    """Show how to enable plugin NAME (the CLI doesn't edit config; exits 1)."""
    sys.exit(_plugin_toggle_hint(name, True))


@plugins.command("disable")
@click.argument("name")
def plugins_disable(name: str) -> None:
    """Show how to disable plugin NAME (the CLI doesn't edit config; exits 1)."""
    sys.exit(_plugin_toggle_hint(name, False))


# ── verify ─────────────────────────────────────────────────────────


def _fts5_store_probe(home: Path) -> tuple[bool, str]:
    """Open ``<home>/state.db`` through the real store init and check FTS5 is on.

    Keyless and offline: the same ``SqliteFtsStore`` init that ``search``,
    ``memory`` and ``demo`` use, so ``verify`` catches "FTS5 init failing" on a
    fresh install BEFORE any key is configured, as its docstring and the README
    promise (gh #128). Returns ``(ok, detail)``.
    """
    from langstage_hermes.store.sqlite_fts import SqliteFtsStore

    db = home / "state.db"
    try:
        store = SqliteFtsStore(db_path=str(db))
    except Exception as exc:
        return False, f"FTS5 store failed to open ({db}): {type(exc).__name__}: {exc}"
    try:
        fts_ok = bool(getattr(store, "_fts_enabled", False))
    finally:
        store.close()
    if not fts_ok:
        return False, f"SQLite FTS5 unavailable in this Python build; session search is disabled ({db})"
    return True, f"FTS5 store initializes ({db})"


def _verify_json(*, model_id: str | None, keep_workspace: bool) -> NoReturn:
    """``verify --json``: the human path's readiness checks as one JSON object.

    Fail-SOFT (collects every check, like ``doctor``) rather than the human
    path's fail-fast, so the payload carries the full picture; the exit code still
    matches (2 on any failure, 0 on pass). The live round-trip is attempted only
    when the offline preflight passes AND the required key(s) are present —
    otherwise it is reported ``skipped`` (never a false failure, and never an
    accidental paid call in a keyless CI run), exactly as the issue example shows.
    """
    import json as _json
    import sqlite3
    import tempfile
    import time
    from pathlib import Path

    from langstage_hermes.config import HermesConfig, hermes_home

    checks: list[dict[str, Any]] = []

    def _add(name: str, ok: bool, detail: str, **extra: Any) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail, **extra})

    # ── (1) packaging / bundled assets ───────────────────────────────────
    pkg_dir = Path(__file__).resolve().parent
    prompts_dir = pkg_dir / "_prompts"
    skills_dir = pkg_dir / "_bundled_skills"
    needed_prompts = [
        "default_identity.md",
        "combined_review.md",
        "skill_review.md",
        "memory_review.md",
        "compression_summary.md",
    ]
    missing = [p for p in needed_prompts if not (prompts_dir / p).is_file()]
    _add("bundled_prompts", not missing, f"{len(needed_prompts)} critical present" if not missing else f"missing: {missing}")

    # Mirror the human exit gate: a load exception or "files ship but 0 load"
    # fails; an empty library (0 files) is a warning, not a failure.
    n_files = sum(1 for _ in skills_dir.rglob("SKILL.md")) if skills_dir.is_dir() else 0
    try:
        from langstage_hermes.skills.library import SkillLibrary, _bundled_skills_dir

        n_loaded = len(SkillLibrary(dirs=[_bundled_skills_dir()]).list())
        if n_files == 0:
            _add("bundled_skills", True, "no bundled SKILL.md files found (empty library)")
        elif n_loaded == 0:
            _add("bundled_skills", False, f"{n_files} SKILL.md files ship but the SkillLibrary loaded 0")
        else:
            suffix = "" if n_loaded == n_files else f" ({n_files} shipped; rest platform-gated)"
            _add("bundled_skills", True, f"{n_loaded} loaded{suffix}")
    except Exception as exc:  # pragma: no cover - defensive
        _add("bundled_skills", False, f"failed to load bundled skills: {exc}")

    # ── (2) HERMES_HOME writability ──────────────────────────────────────
    home = hermes_home()
    try:
        home.mkdir(parents=True, exist_ok=True)
        probe = home / ".verify_write_test"
        probe.write_text("ok")
        probe.unlink()
        _add("hermes_home", True, f"writable ({home})", writable=True)
    except OSError as e:
        _add("hermes_home", False, f"not writable ({home}): {e}", writable=False)

    # ── (2b) FTS5 store opens — keyless, no model call (gh #128) ─────────
    fts_ok, fts_detail = _fts5_store_probe(home)
    _add("fts5_init", fts_ok, fts_detail)

    # ── (3) model + aux key preflight (pure — no exit) ───────────────────
    cfg = HermesConfig.resolve()
    model_for_run = model_id or cfg.model_default
    aux_model = (cfg.model_aux or "").strip()

    main_key_detail = _required_key_detail(model_for_run)
    _add("model_key", main_key_detail is None, main_key_detail or "required key present")
    key_ok = main_key_detail is None
    # `--model` overrides only the MAIN model, so aux always comes from config;
    # preflight it when it's a distinct model id (gh #96), matching the human path.
    if aux_model and aux_model != model_for_run:
        aux_detail = _required_key_detail(aux_model, qualifier="aux ")
        _add("model_key_aux", aux_detail is None, aux_detail or "required aux key present")
        key_ok = key_ok and (aux_detail is None)
    memory_check = _memory_provider_check(cfg)
    if memory_check is not None:  # gh #263
        _add("memory_provider", *memory_check)

    offline_ok = all(c["ok"] for c in checks)

    # ── (4-6) one live round-trip — only when everything above is green ──
    if not offline_ok:
        # Skip (not fail) on a missing key so a keyless CI readiness check never
        # triggers a paid call; distinguish that from a genuine preflight failure.
        # "no key" only when the run's own (primary) key is missing: with the primary
        # key present and only the aux key missing, "no key" contradicted the
        # model_key check right above it (gh #146).
        if main_key_detail is not None:
            skip_detail = "skipped — no key"
        elif not key_ok:
            skip_detail = "skipped — preflight failed (aux model key missing; see model_key_aux)"
        else:
            skip_detail = "skipped — preflight failed"
        _add("round_trip", False, skip_detail)
    else:
        workspace = Path(tempfile.mkdtemp(prefix="dah-verify-"))
        try:
            overrides: dict[str, Any] = {"model_default": model_id} if model_id else {}
            cfg_for_run = HermesConfig.resolve(overrides=overrides) if overrides else cfg
            from langstage_hermes import create_hermes_agent

            agent: Any = None
            try:
                agent = create_hermes_agent(cfg_for_run, workspace=workspace, session_id="verify-001")
            except Exception as e:
                _add("round_trip", False, f"agent build failed: {type(e).__name__}: {e}")
            if agent is not None:
                try:
                    t0 = time.perf_counter()
                    result = agent.invoke(
                        {
                            "messages": [{"role": "user", "content": "Reply with one word, either YES or NO: are you working?"}],
                            "session_id": "verify-001",
                            "iteration_budget_remaining": 5,
                        },
                        config={"configurable": {"thread_id": "verify-001"}},
                    )
                    invoke_s = time.perf_counter() - t0
                    msgs = result.get("messages", [])
                    last_ai = next((m for m in reversed(msgs) if getattr(m, "type", None) == "ai"), None)
                    content = getattr(last_ai, "content", "")
                    if isinstance(content, list):
                        content = "".join(b.get("text", "") for b in content if isinstance(b, dict))
                    if not content:
                        _add("round_trip", False, "model returned an empty response")
                    else:
                        _add("round_trip", True, f"{content.strip()[:80]!r} in {invoke_s:.1f}s")
                        # FTS5 store wrote the turn (a missing session row is a
                        # warning in the human path, not a failure — mirror that).
                        db = home / "state.db"
                        if not db.exists():
                            _add("fts5_store", False, "FTS5 store wasn't created")
                        else:
                            conn = sqlite3.connect(str(db))
                            try:
                                n_sess = conn.execute("SELECT COUNT(*) FROM sessions WHERE id = ?", ("verify-001",)).fetchone()[0]
                                n_msgs = conn.execute(
                                    "SELECT COUNT(*) FROM messages WHERE session_id = ?", ("verify-001",)
                                ).fetchone()[0]
                            finally:
                                conn.close()
                            _add("fts5_store", True, f"{n_sess} session(s), {n_msgs} message(s) recorded")
                except Exception as e:
                    _add("round_trip", False, f"model invoke failed: {describe_error(e)}")
        finally:
            if not keep_workspace:
                shutil.rmtree(workspace, ignore_errors=True)

    overall_ok = all(c["ok"] for c in checks)
    click.echo(
        _json.dumps(
            {"ok": overall_ok, "model": model_for_run, "model_aux": aux_model or None, "checks": checks},
            default=str,
        )
    )
    sys.exit(EXIT_OK if overall_ok else EXIT_FAIL)


@cli.command()
@click.option("--model", "model_id", default=None, help="Override model for this verify run.")
@click.option(
    "--keep-workspace",
    is_flag=True,
    help="Keep the isolated /tmp workspace for post-mortem inspection instead of removing it.",
)
@click.option("--json", "as_json", is_flag=True, help="Emit structured JSON for scripting / CI.")
def verify(model_id: str | None, keep_workspace: bool, as_json: bool) -> None:
    """End-to-end smoke: one live model round-trip + write the side effects.

    Catches the kinds of fresh-install problems ``doctor`` misses — packaging
    bugs that hide bundled prompts or skills, an API key that the SDK can't
    actually authenticate with, FTS5 init failing, etc. If this passes, the
    chat REPL will work.

    Honest about cost: this makes a single model call (one prompt, ≤20 tokens
    of output). On the default Anthropic Sonnet 4.5 that's a fraction of a
    cent; on gpt-4o-mini via OpenRouter it's effectively free.

    ``--json`` emits ``{"ok", "model", "model_aux", "checks": [...]}`` for
    scripting/CI, mirroring the cross-command ``--json`` convention. It reports
    the live round-trip as ``skipped`` when a required key is absent, so a keyless
    CI readiness check never triggers a paid call; ``.ok`` matches the exit code
    (gh #108).
    """
    import tempfile
    import time
    from pathlib import Path

    from langstage_hermes.config import HermesConfig, hermes_home

    if as_json:
        # JSON mode is a self-contained, fail-soft collector (see `_verify_json`)
        # so the richly-formatted, fail-fast human path below stays byte-for-byte
        # unchanged. Both share the same offline predicates + live-invoke shape.
        _verify_json(model_id=model_id, keep_workspace=keep_workspace)

    click.echo(click.style("langstage-hermes verify — live end-to-end smoke", fg="cyan", bold=True))
    click.echo()

    # ── (1) packaging / bundled assets ───────────────────────────────────
    pkg_dir = Path(__file__).resolve().parent
    prompts_dir = pkg_dir / "_prompts"
    skills_dir = pkg_dir / "_bundled_skills"
    needed_prompts = [
        "default_identity.md",
        "combined_review.md",
        "skill_review.md",
        "memory_review.md",
        "compression_summary.md",
    ]
    missing = [p for p in needed_prompts if not (prompts_dir / p).is_file()]
    if missing:
        click.echo(click.style(f"  ✗ bundled prompts missing: {missing}", fg="red"))
        click.echo(click.style(f"    expected under {prompts_dir}", fg="bright_black"))
        click.echo(click.style("    this is the v0.1.0/v0.1.1 packaging bug — upgrade to v0.1.2+", fg="yellow"))
        sys.exit(EXIT_FAIL)
    click.echo(click.style(f"  ✓ bundled prompts ({len(needed_prompts)} critical) present", fg="green"))

    # Count what the SkillLibrary actually LOADS, not just files on disk. A
    # green check here must mean the agent can really use the skills: a path bug
    # once let the file glob report 26 while the library loaded 0 (gh #-dogfood),
    # so verify counted from a different path than the runtime and masked a dead
    # subsystem. Loading via the library makes that impossible to hide.
    n_files = sum(1 for _ in skills_dir.rglob("SKILL.md")) if skills_dir.is_dir() else 0
    try:
        from langstage_hermes.skills.library import (
            SkillLibrary,
            _bundled_skills_dir,
        )

        n_loaded = len(SkillLibrary(dirs=[_bundled_skills_dir()]).list())
    except Exception as exc:  # pragma: no cover - defensive
        n_loaded = 0
        click.echo(click.style(f"  ✗ failed to load bundled skills: {exc}", fg="red"))
        sys.exit(EXIT_FAIL)

    if n_files == 0:
        click.echo(click.style("  ⚠ no bundled SKILL.md files found", fg="yellow"))
        click.echo(
            click.style(
                f"    expected at {skills_dir} — agent will still run with an empty library",
                fg="bright_black",
            )
        )
    elif n_loaded == 0:
        click.echo(
            click.style(
                f"  ✗ {n_files} bundled SKILL.md files ship but the SkillLibrary loaded 0 — "
                "bundled skills are not reaching the agent",
                fg="red",
            )
        )
        sys.exit(EXIT_FAIL)
    else:
        suffix = "" if n_loaded == n_files else f" ({n_files} shipped; rest platform-gated)"
        click.echo(click.style(f"  ✓ bundled skills: {n_loaded} loaded{suffix}", fg="green"))

    # ── (2) HERMES_HOME writability ──────────────────────────────────────
    home = hermes_home()
    try:
        home.mkdir(parents=True, exist_ok=True)
        probe = home / ".verify_write_test"
        probe.write_text("ok")
        probe.unlink()
        click.echo(click.style(f"  ✓ HERMES_HOME writable ({home})", fg="green"))
    except OSError as e:
        click.echo(click.style(f"  ✗ HERMES_HOME not writable ({home}): {e}", fg="red"))
        sys.exit(EXIT_FAIL)

    # ── (2b) FTS5 store opens — keyless, before any key check (gh #128) ──
    fts_ok, fts_detail = _fts5_store_probe(home)
    if not fts_ok:
        click.echo(click.style(f"  ✗ {fts_detail}", fg="red"))
        sys.exit(EXIT_FAIL)
    click.echo(click.style(f"  ✓ {fts_detail}", fg="green"))

    # ── (3) model API key sanity ─────────────────────────────────────────
    cfg = HermesConfig.resolve()
    model_for_run = model_id or cfg.model_default
    click.echo(click.style(f"  · model:  {model_for_run}", fg="bright_black"))
    _preflight_model_key(model_for_run)
    # The reflection review subagent — the headline closed-loop feature — runs on
    # `model_aux`, which on the documented mixed-provider path is a DIFFERENT
    # provider/key than the main model (e.g. openai:* main + anthropic:* aux with
    # no ANTHROPIC_API_KEY). verify promises "if this passes, chat will work", so
    # it must preflight the aux model's key too or the loop fails at first
    # reflection while verify was green (gh #96). `--model` overrides only the
    # main model, so aux always comes from the resolved config. Skip when aux is
    # empty or identical to the main model id (already covered above).
    aux_model = (cfg.model_aux or "").strip()
    if aux_model and aux_model != model_for_run:
        click.echo(click.style(f"  · model (aux):  {aux_model}", fg="bright_black"))
        # Name it the AUX model so a user with a working openai:* main model isn't
        # misled into thinking their main model is the anthropic one at fault (gh #103).
        _preflight_model_key(aux_model, qualifier="aux ")

    # ── (3b) memory.provider names a registered provider (gh #263) ───────
    memory_check = _memory_provider_check(cfg)
    if memory_check is not None:
        ok, detail = memory_check
        if not ok:
            click.echo(click.style(f"  ✗ {detail}", fg="red"))
            click.echo(click.style(f"    {_MEMORY_PROVIDER_FIX}", fg="bright_black"))
            sys.exit(EXIT_FAIL)
        click.echo(click.style(f"  ✓ memory.provider: {detail}", fg="green"))

    # ── (4) build the agent in an isolated workspace ─────────────────────
    # The workspace is a throwaway temp dir; wrap everything that follows in a
    # try/finally so it's removed on EVERY exit path — build failure, invoke
    # failure, and the VERIFY: PASS success path alike (gh #68). `--keep-workspace`
    # is the opt-out for anyone who wants to poke at it post-mortem.
    workspace = Path(tempfile.mkdtemp(prefix="dah-verify-"))
    click.echo(click.style(f"  · isolated workspace: {workspace}", fg="bright_black"))

    try:
        overrides: dict[str, Any] = {}
        if model_id:
            overrides["model_default"] = model_id

        t0 = time.perf_counter()
        try:
            cfg_for_run = HermesConfig.resolve(overrides=overrides) if overrides else cfg
            from langstage_hermes import create_hermes_agent

            agent = create_hermes_agent(cfg_for_run, workspace=workspace, session_id="verify-001")
        except Exception as e:
            click.echo(click.style(f"  ✗ agent build failed: {type(e).__name__}: {e}", fg="red"))
            # A missing provider package surfaces langchain's raw "install
            # langchain-openai" message; point at the hermes extra that bundles
            # it, from the table chat/doctor share (gh #78).
            install_line = _missing_provider_install_line(model_for_run, e)
            if install_line:
                click.echo(click.style(f"    {install_line}", fg="yellow"))
            sys.exit(EXIT_FAIL)
        build_s = time.perf_counter() - t0
        click.echo(click.style(f"  ✓ agent built in {build_s:.1f}s", fg="green"))

        # ── (5) one real round-trip ──────────────────────────────────────────
        click.echo(click.style("  · invoking model with 'reply yes/no: are you working?' ...", fg="bright_black"))
        t0 = time.perf_counter()
        try:
            result = agent.invoke(
                {
                    "messages": [{"role": "user", "content": "Reply with one word, either YES or NO: are you working?"}],
                    "session_id": "verify-001",
                    "iteration_budget_remaining": 5,
                },
                config={"configurable": {"thread_id": "verify-001"}},
            )
        except Exception as e:
            click.echo(click.style(f"  ✗ model invoke failed: {describe_error(e)}", fg="red"))
            click.echo(click.style("    (auth error? rate limit? check the API key + model id)", fg="bright_black"))
            sys.exit(EXIT_FAIL)
        invoke_s = time.perf_counter() - t0

        msgs = result.get("messages", [])
        last_ai = next((m for m in reversed(msgs) if getattr(m, "type", None) == "ai"), None)
        content = getattr(last_ai, "content", "")
        if isinstance(content, list):
            content = "".join(b.get("text", "") for b in content if isinstance(b, dict))
        if not content:
            click.echo(click.style("  ✗ model returned an empty response", fg="red"))
            sys.exit(EXIT_FAIL)
        click.echo(click.style(f"  ✓ model round-trip in {invoke_s:.1f}s: {content.strip()[:80]!r}", fg="green"))

        # ── (6) FTS5 store wrote the turn ────────────────────────────────────
        import sqlite3

        db = home / "state.db"
        if not db.exists():
            click.echo(click.style("  ✗ FTS5 store wasn't created", fg="red"))
            sys.exit(EXIT_FAIL)
        conn = sqlite3.connect(str(db))
        try:
            n_sess = conn.execute("SELECT COUNT(*) FROM sessions WHERE id = ?", ("verify-001",)).fetchone()[0]
            n_msgs = conn.execute("SELECT COUNT(*) FROM messages WHERE session_id = ?", ("verify-001",)).fetchone()[0]
        finally:
            conn.close()
        if n_sess == 0:
            click.echo(click.style("  ⚠ session row not recorded in FTS5 store", fg="yellow"))
        else:
            click.echo(click.style(f"  ✓ FTS5 store: {n_sess} session(s), {n_msgs} message(s) recorded", fg="green"))

        click.echo()
        click.echo(click.style("VERIFY: PASS — runtime is wired end-to-end.", fg="green", bold=True))
        click.echo(
            click.style(
                "  next: `langstage-hermes chat`  (or set LANGSTAGE_AGENT_SPEC=langstage_hermes.agent:graph in a host)",
                fg="bright_black",
            )
        )
    finally:
        if keep_workspace:
            click.echo(click.style(f"  · workspace kept at {workspace} for inspection", fg="bright_black"))
        else:
            shutil.rmtree(workspace, ignore_errors=True)


@cli.command()
@click.option(
    "--nudge-interval",
    type=int,
    default=3,
    show_default=True,
    help="Tool-using iterations before the reflection review fires (drives the demo pace).",
)
@click.option(
    "--keep-workspace",
    is_flag=True,
    help="Keep the throwaway demo home so you can inspect the generated SKILL.md / USER.md yourself.",
)
def demo(nudge_interval: int, keep_workspace: bool) -> None:
    """Watch the reflection→skill-creation loop close — keyless, offline, deterministic.

    The whole point of this runtime is the closed loop: the agent works for a
    while, a review subagent reflects, and a reusable ``SKILL.md`` is written to
    the skill library. Normally you can only see that with a paid API key and a
    live multi-turn session (see ``examples/dogfood_procedural.py``).

    This runs the SAME machinery — ``create_hermes_agent`` with the genuine
    ``ReflectionMiddleware``, the review it runs when one is due, ``skill_manage``
    / ``memory`` tools, ``SkillLibrary.write()``, the audit log and FTS5 store —
    against a scripted fake model instead of a live provider. No network, no key.
    It prints the generated skill so you can see exactly what the loop produces.

    The loop always runs in a throwaway ``mkdtemp`` home, removed on exit
    (``--keep-workspace`` keeps it): the generated skill and the scripted user
    memory note are illustrations and never land in your real skill library or
    ``USER.md`` (gh #114).

    \b
      - ``HERMES_HOME`` set   → additionally copies the demo *session* (only) into
        that real ``<HERMES_HOME>/state.db``, so ``langstage-hermes search`` reads
        it straight back — exactly what the README and the empty-store hint
        promise (gh #88). Re-running replaces the previous demo session.
      - ``HERMES_HOME`` unset → nothing is written outside the throwaway home, so
        a bare ``demo`` never litters the default ``~/.langstage-hermes`` (gh #69).
    """
    import tempfile

    from langstage_hermes.demo import publish_session, run_demo

    click.echo(click.style("langstage-hermes demo — reflection→skill loop (offline, no API key)", fg="cyan", bold=True))
    click.echo()

    # gh #88: an explicitly-set HERMES_HOME receives the demo session so `search`
    # reads it back (the documented populate->search loop). gh #114: but ONLY the
    # session — the loop itself runs in a throwaway home either way, so the demo
    # skill + fabricated USER.md note never enter the user's real library/memory.
    configured_home = _configured_hermes_home()
    persistent = configured_home is not None
    home = Path(tempfile.mkdtemp(prefix="dah-demo-"))
    try:
        if persistent:
            click.echo(click.style(f"  · throwaway demo home: {home}", fg="bright_black"))
            click.echo(
                click.style(
                    f"    (only the demo session is copied into HERMES_HOME={configured_home} for `search`)",
                    fg="bright_black",
                )
            )
        else:
            click.echo(click.style(f"  · throwaway HERMES_HOME: {home}", fg="bright_black"))
            click.echo(
                click.style(
                    "    (set HERMES_HOME to persist the demo session for `langstage-hermes search`)",
                    fg="bright_black",
                )
            )
        click.echo(
            click.style(
                f"  · running the agent with a scripted model (nudge_interval={nudge_interval}) ...",
                fg="bright_black",
            )
        )
        try:
            res = run_demo(home=home, nudge_interval=nudge_interval)
        except Exception as e:  # pragma: no cover - defensive; surfaces a real regression
            click.echo(click.style(f"  ✗ demo run failed: {type(e).__name__}: {e}", fg="red"))
            sys.exit(EXIT_FAIL)

        click.echo(
            click.style(
                f"  ✓ agent ran {res.tool_iterations} tool-using iteration(s), crossing the skills nudge interval",
                fg="green",
            )
        )

        if not res.skill_created:
            click.echo(click.style("  ✗ the review subagent did not write a skill — the loop did not close", fg="red"))
            sys.exit(EXIT_FAIL)

        click.echo(click.style("  ✓ the review subagent reflected and called skill_manage(create)", fg="green"))
        click.echo(
            click.style(
                f"  ✓ SKILL.md written: {res.skill_path}",
                fg="green",
            )
        )
        if res.memory_path is not None:
            click.echo(
                click.style(
                    f"  ✓ memory note written to {res.memory_target}: {res.memory_path}",
                    fg="green",
                )
            )
        if res.audit_actions:
            click.echo(click.style(f"  ✓ audit log recorded: {', '.join(res.audit_actions)}", fg="green"))
        if res.sessions_recorded:
            click.echo(click.style(f"  ✓ FTS5 store recorded {res.sessions_recorded} session(s)", fg="green"))
        if configured_home is not None:
            configured_home.mkdir(parents=True, exist_ok=True)
            publish_session(src_home=home, dest_home=configured_home)
            click.echo(
                click.style(
                    f"  ✓ demo session copied into {configured_home / 'state.db'}"
                    " (skill + memory note stay in the throwaway home)",
                    fg="green",
                )
            )

        # ── show what the loop actually produced ─────────────────────────────
        click.echo()
        click.echo(click.style(f"── generated skill: {res.skill_name} " + "─" * 20, fg="cyan"))
        for key, val in res.skill_frontmatter.items():
            click.echo(click.style(f"  {key}: {val}", fg="bright_black"))
        click.echo()
        click.echo(res.skill_body.rstrip())
        if res.memory_entries:
            click.echo()
            click.echo(click.style(f"── {res.memory_target} memory " + "─" * 24, fg="cyan"))
            for entry in res.memory_entries:
                click.echo(f"  • {entry}")

        click.echo()
        click.echo(click.style("DEMO: PASS — the reflection→skill-creation loop closed with no API key.", fg="green", bold=True))
        if persistent:
            # The store is real and staying put — point the user at the exact next
            # command the README promises works (gh #88).
            click.echo(
                click.style(
                    '  next: `langstage-hermes search "python"` — read the session the demo just recorded',
                    fg="bright_black",
                )
            )
    finally:
        # `home` is always the throwaway — the user's real HERMES_HOME only ever
        # received the copied session above and is never removed.
        if keep_workspace:
            click.echo()
            click.echo(click.style(f"  · workspace kept for inspection: {home}", fg="bright_black"))
            click.echo(
                click.style(
                    "    its memory: set HERMES_HOME to that path and run `langstage-hermes memory show`",
                    fg="bright_black",
                )
            )
        else:
            shutil.rmtree(home, ignore_errors=True)


@cli.command()
@click.option("--json", "as_json", is_flag=True, help="Emit structured JSON for scripting / CI.")
def doctor(as_json: bool) -> None:
    """Sanity check: Python version, deps, env vars, HERMES_HOME writability.

    ``--json`` emits ``{"ok": bool, "checks": [{"name", "ok", "detail", ...}]}``
    for scripting/CI, mirroring the ``skills audit --json`` convention — top-level
    ``ok`` plus a per-check list. ``.ok`` equals ``exit code == 0`` (so
    ``doctor --json | jq -e .ok`` is a one-liner readiness gate); the exit code
    and the human render are otherwise unchanged (gh #108).
    """
    import json as _json

    from langstage_hermes.config import hermes_home

    checks: list[dict[str, Any]] = []

    def _emit(line: str) -> None:
        if not as_json:
            click.echo(line)

    _emit("langstage-hermes doctor:")

    py_ok = sys.version_info >= (3, 11)
    py_detail = f"{sys.version.split()[0]} (need >= 3.11)"
    _emit(f"  python: {py_detail}")
    _emit(f"    {'OK' if py_ok else 'FAIL'}")
    checks.append({"name": "python", "ok": py_ok, "detail": py_detail})

    try:
        import langstage_core  # noqa: F401

        _emit("  langstage-core: installed")
        checks.append({"name": "langstage-core", "ok": True, "detail": "installed"})
    except ImportError as e:
        _emit(f"  langstage-core: MISSING ({e})")
        checks.append({"name": "langstage-core", "ok": False, "detail": f"MISSING ({e})"})

    # Check the key the CONFIGURED model actually needs — not a hardcoded
    # ANTHROPIC_API_KEY. Mirrors verify's provider-aware gate so the two
    # diagnostics agree, and so a missing OpenAI/OpenRouter key on the README's
    # documented openai:* / OpenRouter path is flagged instead of silent. (gh #35)
    from langstage_hermes.config import HermesConfig

    try:
        _cfg = HermesConfig.resolve()
        model_for_run = _cfg.model_default
        aux_model = (_cfg.model_aux or "").strip()
    except Exception:
        _cfg = None
        model_for_run = ""
        aux_model = ""
    key_missing, main_checks = _doctor_report_model_key(model_for_run, label="model", as_json=as_json)
    checks.extend(main_checks)
    # Surface `model_aux` too — the reflection review subagent runs on it, and on
    # the mixed-provider path it needs a DIFFERENT key than the main model (the
    # #96 gap: a green doctor while the aux provider's key is unset). Only report
    # it when it introduces a new provider scheme; a same-scheme aux shares the
    # key line already printed above.
    if aux_model and _model_scheme(aux_model) != _model_scheme(model_for_run):
        # A missing aux key is just as fatal to the reflection loop as a missing
        # main key, so it feeds the exit gate too (gh #104).
        aux_missing, aux_checks = _doctor_report_model_key(aux_model, label="model (aux)", as_json=as_json)
        key_missing = aux_missing or key_missing
        checks.extend(aux_checks)

    # Provider PACKAGE importability — the dep most likely to be missing on a
    # fresh `pip install langstage-hermes` (no extras): the openai:* path needs
    # langchain-openai, which ships only behind the [openai] extra. doctor
    # advertises that it checks "deps", and verify already fails (exit 1) here
    # naming the extra; doctor must agree instead of green-lighting a config that
    # cannot build. Mirror verify's gold-standard hint. (gh #41)
    # The prefix→package/extra table lives in _PROVIDER_PACKAGES so chat/verify
    # can't drift from it (gh #78).
    provider_pkg_missing = False
    _entry = _doctor_provider_package(model_for_run)
    if _entry is not None:
        if importlib.util.find_spec(_entry.module) is None:
            _emit(f"  ✗ provider package '{_entry.module}' not importable for {model_for_run} — {_entry.install}")
            provider_pkg_missing = True
            checks.append(
                {
                    "name": "provider_pkg",
                    "ok": False,
                    "detail": f"'{_entry.module}' not importable for {model_for_run}",
                    "hint": _entry.install,
                }
            )
        else:
            _emit(f"  provider package: {_entry.module} installed")
            checks.append({"name": "provider_pkg", "ok": True, "detail": f"{_entry.module} installed"})
    # The aux model's provider package too — the reflection review subagent runs on
    # it, so a missing one crashes that subagent at runtime after a green doctor.
    # Same new-provider-scheme rule as the aux key above (gh #158, the package twin
    # of gh #96 / #104). A miss feeds the same exit gate.
    if aux_model and _model_scheme(aux_model) != _model_scheme(model_for_run):
        _aux_entry = _doctor_provider_package(aux_model)
        if _aux_entry is not None:
            if importlib.util.find_spec(_aux_entry.module) is None:
                _emit(f"  ✗ provider package '{_aux_entry.module}' not importable for {aux_model} (aux) — {_aux_entry.install}")
                provider_pkg_missing = True
                checks.append(
                    {
                        "name": "provider_pkg_aux",
                        "ok": False,
                        "detail": f"'{_aux_entry.module}' not importable for {aux_model} (aux)",
                        "hint": _aux_entry.install,
                    }
                )
            else:
                _emit(f"  provider package (aux): {_aux_entry.module} installed")
                checks.append({"name": "provider_pkg_aux", "ok": True, "detail": f"{_aux_entry.module} installed"})

    home = hermes_home()
    try:
        home.mkdir(parents=True, exist_ok=True)
        probe = home / ".doctor_write_test"
        probe.write_text("ok")
        probe.unlink()
        _emit(f"  HERMES_HOME ({home}): writable")
        checks.append({"name": "hermes_home", "ok": True, "detail": str(home), "writable": True})
    except OSError as e:
        _emit(f"  HERMES_HOME ({home}): NOT writable — {e}")
        checks.append({"name": "hermes_home", "ok": False, "detail": f"{home}: {e}", "writable": False})

    # gh #202: before 0.4.53 an unexpanded `~` in HERMES_HOME wrote the store under
    # a literal `<cwd>/~/`. Point at it (never move or delete it: a careless
    # `rm -rf ~` cleanup would hit the real home).
    from langstage_hermes.config import stray_tilde_home

    stray = stray_tilde_home()
    if stray is not None:
        stray_detail = (
            f"found {stray} (a directory literally named '~', left by an unexpanded HERMES_HOME "
            f"before 0.4.53); move what you need into {home}, then remove it with "
            f"`rm -rf ./~` (quote the ./ prefix; never `rm -rf ~`)"
        )
        _emit(f"  note: {stray_detail}")
        checks.append({"name": "stray_tilde_home", "ok": True, "detail": stray_detail})

    # gh #263: an unregistered memory.provider (a typo, the wrong case) falls back to
    # the no-op provider at build time, so the agent never recalls the notes. A set
    # but unusable provider is a readiness failure; unset (the default) is fine.
    memory_problem = _memory_provider_check(_cfg)
    if memory_problem is not None:
        ok, detail = memory_problem
        # A problem already starts with "memory.provider = ...", so don't prefix it twice.
        _emit(f"  memory.provider: {detail}" if ok else f"  {detail}")
        if not ok:
            _emit(f"    FAIL ({_MEMORY_PROVIDER_FIX})")
        checks.append({"name": "memory_provider", "ok": ok, "detail": detail})
    memory_bad = memory_problem is not None and not memory_problem[0]

    cron_dir = home / "cron"
    cron_detail = "exists" if cron_dir.exists() else "absent (created on first use)"
    _emit(f"  cron dir: {'exists' if cron_dir.exists() else 'absent (will be created on first use)'}")
    checks.append({"name": "cron_dir", "ok": True, "detail": cron_detail})

    bash_path = shutil.which("bash")
    _emit(f"  shutil.which('bash'): {bash_path or 'not on PATH (no_agent shell scripts will fail)'}")
    checks.append(
        {"name": "bash", "ok": bash_path is not None, "detail": bash_path or "not on PATH (no_agent shell scripts will fail)"}
    )

    # A missing provider package OR a missing required API key means the configured
    # agent cannot make a single model call, so doctor must NOT return a clean exit
    # — it would disagree with verify (exit 1) and with doctor's own missing-package
    # path. We defer the exit to here (rather than bailing mid-report) so the full
    # diagnostic still prints — doctor's value over verify is the complete picture —
    # while the exit code matches verify. (gh #41 for the package; gh #104 for the key.)
    ready = not (provider_pkg_missing or key_missing or memory_bad)
    if as_json:
        # `ok` mirrors the EXIT CODE (readiness), not "every check passed": doctor
        # only gates its exit on the required key + provider package (an old Python
        # or a missing bash is informational, never a non-zero exit), so
        # `doctor --json | jq -e .ok` matches `doctor; echo $?`. (gh #108)
        click.echo(_json.dumps({"ok": ready, "checks": checks}, default=str))
    if not ready:
        sys.exit(EXIT_FAIL)


# ── entry point ────────────────────────────────────────────────────


def main() -> None:
    """Console-script entry point (``langstage-hermes`` in pyproject)."""
    # On Windows the default stdout codec is cp1252; that chokes on the
    # unicode characters bundled skills + agent responses routinely contain
    # (em-dashes, arrows, the section sign). Reconfigure to UTF-8 with a
    # `replace` errors handler so we never crash the CLI on a bad byte.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
    prog_name = _invoked_prog_name(sys.argv[0] if sys.argv else "")
    if prog_name == LEGACY_PROG_NAME:
        _warn_legacy_command()
    cli(prog_name=prog_name)


LEGACY_PROG_NAME = "deepagent-hermes"


def _invoked_prog_name(argv0: str) -> str:
    """``deepagent-hermes`` when invoked through the deprecated alias, else the canonical name.

    Handles POSIX and Windows launcher paths (``deepagent-hermes.exe``,
    ``deepagent-hermes-script.py``) regardless of the host OS.
    """
    base = re.split(r"[\\/]", argv0)[-1].lower()
    for suffix in (".exe", "-script.py", ".py"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
    return LEGACY_PROG_NAME if base == LEGACY_PROG_NAME else "langstage-hermes"


def _warn_legacy_command() -> None:
    """One stderr notice per run for the deprecated console script (gh #155).

    Same wording and ``LANGSTAGE_SUPPRESS_LEGACY_NOTICE`` opt-out as the legacy
    ``DEEPAGENT_*`` env vars and ``deepagent-hermes.toml`` notices (gh #125).
    """
    from langstage_hermes.config import _env_bool

    if _env_bool(os.getenv("LANGSTAGE_SUPPRESS_LEGACY_NOTICE")):
        return
    print(
        f"note: the `{LEGACY_PROG_NAME}` command is deprecated; use `langstage-hermes`. "
        "(Legacy support will be removed in a future release; "
        "set LANGSTAGE_SUPPRESS_LEGACY_NOTICE=1 to silence.)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()


__all__ = ["BUILTIN_SLASH_COMMANDS", "cli", "main"]
