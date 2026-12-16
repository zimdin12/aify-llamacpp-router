"""Per-model request defaults: what an alias entry fills in for clients that cannot send it.

Some clients only send model/messages/tools (Opensky, for one), so they have no way to
pass chat_template_kwargs or sampling settings. A catalog entry's `request_defaults`
fills those fields in. The client's own values always win, and nested dicts merge key by
key, so a client that sets one template kwarg keeps the alias's other kwargs.
"""

import copy


def apply_request_defaults(request: dict, defaults: dict) -> bool:
    """Fill unset fields of `request` from `defaults` in place; return whether anything changed."""
    changed = False
    for key, value in defaults.items():
        if key not in request:
            request[key] = copy.deepcopy(value)
            changed = True
        elif isinstance(value, dict) and isinstance(request[key], dict):
            merged = {**copy.deepcopy(value), **request[key]}
            if merged != request[key]:
                request[key] = merged
                changed = True
    return changed
