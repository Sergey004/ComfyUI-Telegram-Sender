import functools
import inspect

from . import hook
import execution


def _wrap_prompt_executor(function):
    if inspect.iscoroutinefunction(function):
        @functools.wraps(function)
        async def async_run(*args, **kwargs):
            with hook.capture_prompt(*args, **kwargs):
                return await function(*args, **kwargs)
        return async_run

    @functools.wraps(function)
    def sync_run(*args, **kwargs):
        with hook.capture_prompt(*args, **kwargs):
            return function(*args, **kwargs)
    return sync_run


# ComfyUI 0.48+ calls execute_async directly. On versions exposing it, the
# synchronous execute method delegates to it, so wrap the shared entry point.
_executor = execution.PromptExecutor
_entry_point = "execute_async" if hasattr(_executor, "execute_async") else "execute"
setattr(_executor, _entry_point, _wrap_prompt_executor(getattr(_executor, _entry_point)))
