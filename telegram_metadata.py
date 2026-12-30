"""
Metadata extraction for TelegramSender
Updated for ComfyUI 0.48+ (execute_async entry point)

Capture runs inside the active PromptRun (ContextVar set by the
telegram_modules executor wrapper), so get_inputs() reads the current
prompt from the run rather than from globals. The caller must pass its
own node id (unique_id) so the trace is anchored at this node.
"""

try:
    from .telegram_modules.capture import Capture
    from .telegram_modules.trace import Trace
    from .telegram_modules.runtime import find_save_node
    CAPTURE_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    CAPTURE_AVAILABLE = False


class TelegramMetadata:
    """
    Metadata extraction supporting async Capture.get_inputs()
    ComfyUI 0.48+ compatible
    """

    @classmethod
    async def gen_pnginfo(cls, prompt, prefer_nearest=True, batch_index=0, save_node_id=None):
        """
        Extract metadata from workflow using async capture.
        """
        prompt = prompt or {}
        inputs = await Capture.get_inputs(batch_index=batch_index, save_node_id=save_node_id)

        trace_start_node_id = find_save_node(prompt, save_node_id)
        trace_tree_from_this_node = Trace.trace(trace_start_node_id, prompt)
        inputs_before_this_node = Trace.filter_inputs_by_trace_tree(
            inputs, trace_tree_from_this_node, prefer_nearest
        )

        sampler_node_id = Trace.find_sampler_node_id(
            trace_tree_from_this_node,
            prompt,
        )
        if sampler_node_id:
            trace_tree_from_sampler_node = Trace.trace(sampler_node_id, prompt)
            inputs_before_sampler_node = Trace.filter_inputs_by_trace_tree(
                inputs, trace_tree_from_sampler_node, prefer_nearest
            )
        else:
            inputs_before_sampler_node = {}

        return Capture.gen_pnginfo_dict(
            inputs_before_sampler_node, inputs_before_this_node, prompt,
            batch_index=batch_index, sampler_node_id=sampler_node_id,
        )

    @staticmethod
    async def get_metadata(prompt, prefer_nearest=True, batch_index=0, save_node_id=None):
        """
        Extract metadata from workflow (async version)
        """
        if not CAPTURE_AVAILABLE:
            return {}

        try:
            return await TelegramMetadata.gen_pnginfo(prompt, prefer_nearest, batch_index, save_node_id)
        except Exception as e:
            print(f"[TelegramMetadata] Warning: Could not extract metadata: {e}")
            return {}

    @staticmethod
    def get_parameters_str(pnginfo_dict):
        """
        Get A1111-style parameters string (sync method)
        """
        if not CAPTURE_AVAILABLE:
            return ""

        try:
            return Capture.gen_parameters_str(pnginfo_dict)
        except Exception as e:
            print(f"[TelegramMetadata] Warning: Could not format parameters: {e}")
            return ""
