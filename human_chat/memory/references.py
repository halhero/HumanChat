"""Resolve selected memory references against their canonical versions."""

def context_references(context):
    return {"diagnostics": context.diagnostics,
            "bundles": [{"critical": b.critical, "required": b.required,
                         "entries": [{"id": c.entry.id, "parent_id": c.entry.parent_id,
                                      "parent_version": c.entry.parent_version,
                                      "purpose": d.purpose} for c, d in b.entries]}
                        for b in context.bundles]}


def _selected_memory_record(entry, item):
    prefix = f'{entry["parent_id"]}@'
    entry_id = entry["id"]
    if not entry_id.startswith(prefix):
        return None
    version_text = entry_id[len(prefix):]
    if not version_text.isdecimal():
        return None
    selected_version = int(version_text)
    if selected_version < 1 or item.version != entry["parent_version"] or item.status == "deleted":
        return None

    if selected_version == item.version:
        if not item.usable_now():
            return None
        selected = item
        status = "current"
        ended_at = None
    else:
        selected = next(
            (version for version in item.history if version.version == selected_version),
            None,
        )
        if selected is None or selected.status != "historical" or entry["purpose"] != "history":
            return None
        status = selected.status
        ended_at = selected.ended_at

    return {
        "id": entry_id,
        "parent_id": item.id,
        "version": selected.version,
        "text": selected.text,
        "status": status,
        "assertion": (
            selected.assertion.model_dump(mode="json")
            if selected.assertion
            else None
        ),
        "observed_at": str(selected.observed_at) if selected.observed_at else None,
        "ended_at": str(ended_at) if ended_at else None,
        "purpose": entry["purpose"],
    }


def resolve_memory_bundles(references, service):
    """Yield complete bundles in priority order; an empty result marks a stale group."""
    parent_ids = list(dict.fromkeys(
        entry["parent_id"]
        for bundle in references.get("bundles", [])
        for entry in bundle["entries"]
    ))
    if not parent_ids:
        return
    items = {item.id: item for item in service.get_items(parent_ids)}
    for bundle in sorted(references.get("bundles", []), key=lambda b: (not b["critical"], not b["required"])):
        records = []
        for entry in bundle["entries"]:
            item = items.get(entry["parent_id"])
            record = _selected_memory_record(entry, item) if item else None
            if record is None:
                records = []
                break
            records.append(record)
        yield bundle, records
