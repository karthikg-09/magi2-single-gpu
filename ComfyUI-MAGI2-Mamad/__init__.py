"""ComfyUI nodes that run the full MAGI-2 on one home PC."""
if __package__:                                     # ComfyUI imports a package; the tests import the engine directly
    import logging
    from . import attention_node, nodes, small_node
    from .engine import inputs
    from .engine.report import VERSION
    logging.getLogger("MAGI-2 Home").info("ComfyUI-MAGI2-Mamad %s", VERSION)
    NODE_CLASS_MAPPINGS = {**nodes.NODE_CLASS_MAPPINGS, **inputs.NODE_CLASS_MAPPINGS, **attention_node.NODE_CLASS_MAPPINGS, **small_node.NODE_CLASS_MAPPINGS}
    NODE_DISPLAY_NAME_MAPPINGS = {**nodes.NODE_DISPLAY_NAME_MAPPINGS, **inputs.NODE_DISPLAY_NAME_MAPPINGS, **attention_node.NODE_DISPLAY_NAME_MAPPINGS, **small_node.NODE_DISPLAY_NAME_MAPPINGS}
    try:
        from .engine import official
        NODE_CLASS_MAPPINGS = {**NODE_CLASS_MAPPINGS, **official.NODE_CLASS_MAPPINGS}
        NODE_DISPLAY_NAME_MAPPINGS = {**NODE_DISPLAY_NAME_MAPPINGS, **official.NODE_DISPLAY_NAME_MAPPINGS}
    except Exception as e:                          # the four main nodes do not need it
        logging.getLogger("MAGI-2 Home").warning("The nodes for ComfyUI's own KSampler are not available: %r", e)

    try:
        from .engine import generations, texts
        NODE_CLASS_MAPPINGS = {**NODE_CLASS_MAPPINGS, **texts.NODE_CLASS_MAPPINGS, **generations.NODE_CLASS_MAPPINGS}
        NODE_DISPLAY_NAME_MAPPINGS = {**NODE_DISPLAY_NAME_MAPPINGS, **texts.NODE_DISPLAY_NAME_MAPPINGS, **generations.NODE_DISPLAY_NAME_MAPPINGS}
    except Exception as e:                          # needs a ComfyUI with inputs that grow
        logging.getLogger("MAGI-2 Home").warning("The nodes for several prompts are not available: %r", e)

    try:
        from . import nodes_estimate
        NODE_CLASS_MAPPINGS = {**NODE_CLASS_MAPPINGS, **nodes_estimate.NODE_CLASS_MAPPINGS}
        NODE_DISPLAY_NAME_MAPPINGS = {**NODE_DISPLAY_NAME_MAPPINGS, **nodes_estimate.NODE_DISPLAY_NAME_MAPPINGS}
    except Exception as e:                          # clips are made without it
        logging.getLogger("MAGI-2 Home").warning("The time estimate is not available: %r", e)
    try:
        from .engine.trouble import watch
        watch(NODE_CLASS_MAPPINGS)                  # a node that fails writes a block for a report into the console
    except Exception as e:                          # clips are made without it
        logging.getLogger("MAGI-2 Home").warning("Errors will come without the block for a report: %r", e)
    WEB_DIRECTORY = "./web"
    __all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
