from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any

# from lmnr.sdk.decorators import observe
from browser_use.agent.gif import create_history_gif
from browser_use.agent.service import Agent, AgentHookFunc
from browser_use.agent.views import (
    ActionResult,
    AgentHistory,
    AgentHistoryList,
    AgentStepInfo,
    ToolCallingMethod,
)
from browser_use.browser.views import BrowserStateHistory
from browser_use.utils import time_execution_async
from dotenv import load_dotenv
from browser_use.agent.message_manager.utils import is_model_without_tool_support

load_dotenv()
logger = logging.getLogger(__name__)

SKIP_LLM_API_KEY_VERIFICATION = (
        os.environ.get("SKIP_LLM_API_KEY_VERIFICATION", "false").lower()[0] in "ty1"
)


# Marker used in ``ActionResult.extracted_content`` when an action was
# intercepted by Dry-Run (Plan-Only) mode. Allows the UI layer to
# reliably detect planned-but-not-executed actions regardless of
# localisation / formatting tweaks.
DRY_RUN_MARKER = "[dry-run]"


def _describe_action(action: Any) -> str:
    """Return a short, human-readable description of an ``ActionModel``.

    Falls back gracefully if the action does not expose a ``model_dump``
    method or contains non-serialisable payloads so a malformed action
    never blocks plan rendering.
    """
    try:
        dump = action.model_dump(exclude_unset=True, exclude_none=True)
    except Exception:  # pragma: no cover - defensive path
        try:
            dump = dict(action)
        except Exception:
            return repr(action)

    for name, params in dump.items():
        if params is None:
            continue
        try:
            params_json = json.dumps(params, ensure_ascii=False, default=str)
        except Exception:
            params_json = str(params)
        return f"{name}({params_json})"
    # No populated field - can happen if the LLM emits an empty action.
    return "<no-op>"


class BrowserUseAgent(Agent):
    # --- Dry-Run (Plan-Only) support -------------------------------------
    # When ``dry_run`` is ``True`` the agent will still prompt the LLM,
    # build its plan and emit the usual step callback, but every browser
    # action is short-circuited: no controller call is made and a
    # synthetic ``ActionResult`` is returned in its place. After the first
    # planning step the agent marks itself as done so the run loop exits
    # cleanly without ever mutating the live browser session.
    # ---------------------------------------------------------------------
    dry_run: bool = False

    # Captured list of actions that *would* have been executed on the most
    # recent dry-run. Exposed so the UI can render a nicely formatted
    # human-readable plan without having to re-parse the agent history.
    dry_run_planned_actions: list[dict[str, Any]] | None = None

    def enable_dry_run(self, enabled: bool = True) -> None:
        """Enable or disable Dry-Run (Plan-Only) mode.

        Resetting the captured plan on every state change ensures stale
        plans from a previous run can never leak into a fresh one.
        """
        self.dry_run = bool(enabled)
        self.dry_run_planned_actions = [] if self.dry_run else None
        logger.info(
            "🧪 Dry-Run (Plan-Only) mode %s.",
            "ENABLED" if self.dry_run else "disabled",
        )

    # NOTE: ``multi_act`` is the single chokepoint through which every
    # browser-side action flows (the base ``Agent.step`` implementation
    # invokes it once per step with the LLM-proposed actions). Intercepting
    # here is therefore both minimal and exhaustive - we are guaranteed no
    # real action is executed in dry-run mode regardless of how the step
    # loop or controller evolve upstream.
    async def multi_act(self, actions: list[Any], **kwargs: Any) -> list[ActionResult]:
        if not getattr(self, "dry_run", False):
            return await super().multi_act(actions, **kwargs)

        logger.info(
            "🧪 Dry-Run: intercepting %d planned action(s); no browser "
            "activity will be performed.",
            len(actions),
        )

        captured: list[dict[str, Any]] = []
        results: list[ActionResult] = []
        for idx, action in enumerate(actions, start=1):
            desc = _describe_action(action)
            try:
                raw = action.model_dump(exclude_unset=True, exclude_none=True)
            except Exception:
                raw = {"repr": repr(action)}

            captured.append({"index": idx, "description": desc, "raw": raw})
            logger.info("🧪 Dry-Run planned action %d: %s", idx, desc)

            results.append(
                ActionResult(
                    extracted_content=(
                        f"{DRY_RUN_MARKER} Planned action {idx}: {desc} "
                        "(not executed)"
                    ),
                    include_in_memory=True,
                    # ``is_done`` on the **last** synthetic result causes
                    # ``AgentHistoryList.is_done()`` to return ``True``
                    # immediately after this step, so the main run loop
                    # exits without attempting a second (pointless) LLM
                    # round-trip against an unchanged browser state.
                    is_done=(idx == len(actions)),
                )
            )

        # Edge case: LLM returned zero actions. We still want the run
        # loop to terminate cleanly, so emit a single terminal result.
        if not results:
            results.append(
                ActionResult(
                    extracted_content=(
                        f"{DRY_RUN_MARKER} No actions were planned."
                    ),
                    include_in_memory=True,
                    is_done=True,
                )
            )

        self.dry_run_planned_actions = captured
        return results

    def _set_tool_calling_method(self) -> ToolCallingMethod | None:
        tool_calling_method = self.settings.tool_calling_method
        if tool_calling_method == 'auto':
            if is_model_without_tool_support(self.model_name):
                return 'raw'
            elif self.chat_model_library == 'ChatGoogleGenerativeAI':
                return None
            elif self.chat_model_library == 'ChatOpenAI':
                return 'function_calling'
            elif self.chat_model_library == 'AzureChatOpenAI':
                return 'function_calling'
            else:
                return None
        else:
            return tool_calling_method

    @time_execution_async("--run (agent)")
    async def run(
            self, max_steps: int = 100, on_step_start: AgentHookFunc | None = None,
            on_step_end: AgentHookFunc | None = None
    ) -> AgentHistoryList:
        """Execute the task with maximum number of steps"""

        loop = asyncio.get_event_loop()

        # Set up the Ctrl+C signal handler with callbacks specific to this agent
        from browser_use.utils import SignalHandler

        signal_handler = SignalHandler(
            loop=loop,
            pause_callback=self.pause,
            resume_callback=self.resume,
            custom_exit_callback=None,  # No special cleanup needed on forced exit
            exit_on_second_int=True,
        )
        signal_handler.register()

        try:
            self._log_agent_run()

            # Execute initial actions if provided
            if self.initial_actions and not getattr(self, 'dry_run', False):
                result = await self.multi_act(self.initial_actions, check_for_new_elements=False)
                self.state.last_result = result

            for step in range(max_steps):
                # Check if waiting for user input after Ctrl+C
                if self.state.paused:
                    signal_handler.wait_for_resume()
                    signal_handler.reset()

                # Check if we should stop due to too many failures
                if self.state.consecutive_failures >= self.settings.max_failures:
                    logger.error(f'❌ Stopping due to {self.settings.max_failures} consecutive failures')
                    break

                # Check control flags before each step
                if self.state.stopped:
                    logger.info('Agent stopped')
                    break

                while self.state.paused:
                    await asyncio.sleep(0.2)  # Small delay to prevent CPU spinning
                    if self.state.stopped:  # Allow stopping while paused
                        break

                if on_step_start is not None:
                    await on_step_start(self)

                step_info = AgentStepInfo(step_number=step, max_steps=max_steps)
                await self.step(step_info)

                if on_step_end is not None:
                    await on_step_end(self)

                if self.state.history.is_done():
                    if self.settings.validate_output and step < max_steps - 1:
                        if not await self._validate_output():
                            continue

                    await self.log_completion()
                    break
            else:
                error_message = 'Failed to complete task in maximum steps'

                self.state.history.history.append(
                    AgentHistory(
                        model_output=None,
                        result=[ActionResult(error=error_message, include_in_memory=True)],
                        state=BrowserStateHistory(
                            url='',
                            title='',
                            tabs=[],
                            interacted_element=[],
                            screenshot=None,
                        ),
                        metadata=None,
                    )
                )

                logger.info(f'❌ {error_message}')

            return self.state.history

        except KeyboardInterrupt:
            # Already handled by our signal handler, but catch any direct KeyboardInterrupt as well
            logger.info('Got KeyboardInterrupt during execution, returning current history')
            return self.state.history

        finally:
            # Unregister signal handlers before cleanup
            signal_handler.unregister()

            if self.settings.save_playwright_script_path:
                logger.info(
                    f'Agent run finished. Attempting to save Playwright script to: {self.settings.save_playwright_script_path}'
                )
                try:
                    # Extract sensitive data keys if sensitive_data is provided
                    keys = list(self.sensitive_data.keys()) if self.sensitive_data else None
                    # Pass browser and context config to the saving method
                    self.state.history.save_as_playwright_script(
                        self.settings.save_playwright_script_path,
                        sensitive_data_keys=keys,
                        browser_config=self.browser.config,
                        context_config=self.browser_context.config,
                    )
                except Exception as script_gen_err:
                    # Log any error during script generation/saving
                    logger.error(f'Failed to save Playwright script: {script_gen_err}', exc_info=True)

            await self.close()

            if self.settings.generate_gif and not getattr(self, 'dry_run', False):
                output_path: str = 'agent_history.gif'
                if isinstance(self.settings.generate_gif, str):
                    output_path = self.settings.generate_gif

                create_history_gif(task=self.task, history=self.state.history, output_path=output_path)
