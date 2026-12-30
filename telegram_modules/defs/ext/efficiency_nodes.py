# https://github.com/jags111/efficiency-nodes-comfyui
from ..meta import MetaField
from ..formatters import calc_model_hash, calc_lora_hash, convert_skip_clip


def get_lora_model_name_stack(node_id, obj, prompt, extra_data, outputs, input_data):
    return get_lora_data_stack(input_data, "lora_name")


def get_lora_model_hash_stack(node_id, obj, prompt, extra_data, outputs, input_data):
    return [
        calc_lora_hash(model_name, input_data)
        for model_name in get_lora_data_stack(input_data, "lora_name")
    ]


def get_lora_strength_model_stack(
    node_id, obj, prompt, extra_data, outputs, input_data
):
    if input_data[0]["input_mode"][0] == "advanced":
        return get_lora_data_stack(input_data, "model_str")
    return get_lora_data_stack(input_data, "lora_wt")


def get_lora_strength_clip_stack(node_id, obj, prompt, extra_data, outputs, input_data):
    if input_data[0]["input_mode"][0] == "advanced":
        return get_lora_data_stack(input_data, "clip_str")
    return get_lora_data_stack(input_data, "lora_wt")


def get_lora_data_stack(input_data, attribute):
    lora_count = input_data[0]["lora_count"][0]
    return [
        v[0]
        for k, v in input_data[0].items()
        if k.startswith(attribute) and v[0] != "None"
    ][:lora_count]


def _is_link(value):
     return (
         isinstance(value, (list, tuple))
         and len(value) == 2
         and isinstance(value[0], (str, int))
         and isinstance(value[1], int)
     )


def _resolve_link(value, prompt, visited=None):
     if isinstance(value, (str, int, float, bool)):
         return value
     if not _is_link(value):
         return None

     node_id, output_slot = str(value[0]), value[1]
     visited = set() if visited is None else visited
     marker = (node_id, output_slot)
     if marker in visited:
         return None
     visited = visited | {marker}

     node = prompt.get(node_id)
     if node is None:
         return None
     inputs = node.get("inputs", {})
     class_type = node.get("class_type", "")

     if class_type == "mxSlider" and output_slot == 0:
         key = "Xf" if inputs.get("isfloatX") else "Xi"
         return _resolve_link(inputs.get(key), prompt, visited)
     if class_type == "PrimitiveFloat":
         return _resolve_link(inputs.get("value"), prompt, visited)
     if class_type == "CR Seed":
         return _resolve_link(inputs.get("seed"), prompt, visited)
     if class_type == "Sampler Scheduler Settings (JPS)" and output_slot == 0:
         return _resolve_link(inputs.get("sampler_name"), prompt, visited)

     for field_name in (
         "value",
         "seed",
         "noise_seed",
         "seed_value",
         "int_value",
         "int",
         "float",
         "string",
         "text",
         "sampler_name",
         "scheduler",
         "steps",
         "cfg",
         "denoise",
         "Xi",
         "Xf",
     ):
         if field_name in inputs:
             resolved = _resolve_link(inputs[field_name], prompt, visited)
             if resolved is not None:
                 return resolved
     return None


def _efficiency_field(field_name, source_field=None, runtime_first=False):
     def select(node_id, obj, prompt, extra_data, outputs, input_data):
         inputs = obj.get("inputs", {})
         runtime_inputs = input_data[0] if isinstance(input_data, (list, tuple)) and input_data else {}
         runtime_value = runtime_inputs.get(source_field or field_name)
         if runtime_first and isinstance(runtime_value, (str, int, float, bool)):
             return runtime_value
         value = inputs.get(source_field or field_name)
         resolved = _resolve_link(value, prompt)
         if resolved is not None:
             return resolved
         if isinstance(runtime_value, (str, int, float, bool)):
             return runtime_value
         value = inputs.get(source_field or field_name)
         return value if isinstance(value, (str, int, float, bool)) else None
     return {"selector": select}


SAMPLERS = {
    "KSampler (Efficient)": {
        "positive": "positive",
        "negative": "negative",
    },
    "KSampler Adv. (Efficient)": {
        "positive": "positive",
        "negative": "negative",
    },
    "KSampler SDXL (Eff.)": {
        "positive": "positive",
        "negative": "negative",
    },
}

CAPTURE_FIELD_LIST = {
    "Efficient Loader": {
        MetaField.MODEL_NAME: {"field_name": "ckpt_name"},
        MetaField.MODEL_HASH: {"field_name": "ckpt_name", "format": calc_model_hash},
        MetaField.LORA_MODEL_NAME: {"field_name": "lora_name"},
        MetaField.LORA_MODEL_HASH: {
            "field_name": "lora_name",
            "format": calc_lora_hash,
        },
        MetaField.LORA_STRENGTH_MODEL: {"field_name": "lora_model_strength"},
        MetaField.LORA_STRENGTH_CLIP: {"field_name": "lora_clip_strength"},
        MetaField.CLIP_SKIP: {"field_name": "clip_skip", "format": convert_skip_clip},
        MetaField.POSITIVE_PROMPT: {"field_name": "positive"},
        MetaField.NEGATIVE_PROMPT: {"field_name": "negative"},
        MetaField.IMAGE_WIDTH: {"field_name": "empty_latent_width"},
        MetaField.IMAGE_HEIGHT: {"field_name": "empty_latent_height"},
    },
    "Eff. Loader SDXL": {
        MetaField.MODEL_NAME: {"field_name": "base_ckpt_name"},
        MetaField.MODEL_HASH: {
            "field_name": "base_ckpt_name",
            "format": calc_model_hash,
        },
        MetaField.CLIP_SKIP: {
            "field_name": "base_clip_skip",
            "format": convert_skip_clip,
        },
        MetaField.POSITIVE_PROMPT: {"field_name": "positive"},
        MetaField.NEGATIVE_PROMPT: {"field_name": "negative"},
        MetaField.IMAGE_WIDTH: {"field_name": "empty_latent_width"},
        MetaField.IMAGE_HEIGHT: {"field_name": "empty_latent_height"},
    },
    "KSampler (Efficient)": {
        MetaField.SEED: _efficiency_field("seed", runtime_first=True),
        MetaField.STEPS: _efficiency_field("steps"),
        MetaField.CFG: _efficiency_field("cfg"),
        MetaField.SAMPLER_NAME: _efficiency_field("sampler_name"),
        MetaField.SCHEDULER: _efficiency_field("scheduler"),
        MetaField.DENOISE: _efficiency_field("denoise"),
    },
    "CR Seed": {
        MetaField.SEED: {"field_name": "seed"},
    },
    "KSampler Adv. (Efficient)": {
        MetaField.SEED: {"field_name": "noise_seed"},
        MetaField.STEPS: {"field_name": "steps"},
        MetaField.CFG: {"field_name": "cfg"},
        MetaField.SAMPLER_NAME: {"field_name": "sampler_name"},
        MetaField.SCHEDULER: {"field_name": "scheduler"},
    },
    "KSampler SDXL (Eff.)": {
        MetaField.SEED: {"field_name": "noise_seed"},
        MetaField.STEPS: {"field_name": "steps"},
        MetaField.CFG: {"field_name": "cfg"},
        MetaField.SAMPLER_NAME: {"field_name": "sampler_name"},
        MetaField.SCHEDULER: {"field_name": "scheduler"},
    },
    "LoRA Stacker": {
        MetaField.LORA_MODEL_NAME: {"selector": get_lora_model_name_stack},
        MetaField.LORA_MODEL_HASH: {"selector": get_lora_model_hash_stack},
        MetaField.LORA_STRENGTH_MODEL: {"selector": get_lora_strength_model_stack},
        MetaField.LORA_STRENGTH_CLIP: {"selector": get_lora_strength_clip_stack},
    },
}
