from .nodes import PCKVFIExtension


async def comfy_entrypoint() -> PCKVFIExtension:
    return PCKVFIExtension()
