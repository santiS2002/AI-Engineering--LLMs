tokens = {"input":0,"output":0,"reasoning":0}

def add_tokens(response)->None:
    meta = getattr(response, "usage_metadata",None) or {}
    details = meta.get("output_token_details") or {}
    tokens["input"] += meta.get("input_tokens",0) or 0
    tokens["output"] += meta.get("output_tokens",0) or 0
    tokens["reasoning"] += details.get("reasoning_tokens",0) or 0