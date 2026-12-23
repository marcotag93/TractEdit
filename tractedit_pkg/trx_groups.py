"""Named streamline sets in original TRX index space."""

import numpy as np


def groups_for_window(mw):
    source = getattr(mw.trx_file_reference, "groups", {}) or {}
    deleted = vars(mw).get("deleted_trx_groups")
    if deleted:
        source = {name: ids for name, ids in source.items() if name not in deleted}
    authored = vars(mw).get("authored_trx_groups")
    return {**source, **authored} if authored else source


def group_data_for_window(mw):
    owner = getattr(mw, "trx_file_reference", None)
    source = getattr(owner, "data_per_group", {}) or {}
    deleted = vars(mw).get("deleted_trx_groups")
    if deleted:
        return {name: data for name, data in source.items() if name not in deleted}
    return source


def valid_group_name(name):
    return (
        isinstance(name, str) and name.isprintable() and name == name.strip()
        and 0 < len(name.encode("utf-8")) <= 240
        and all(c.isalnum() or c in " _-" for c in name)
        and name.upper() not in {"CON", "PRN", "AUX", "NUL"}
        and not (len(name) == 4 and name[:3].upper() in {"COM", "LPT"}
                 and name[-1].isdigit())
    )


def group_members(groups, names, count):
    members = set()
    for name in names:
        values = np.asarray(groups[name])
        if values.ndim == 2 and values.shape[1] == 1:
            values = values[:, 0]
        if values.ndim != 1 or values.dtype.kind not in "iu" or (
            values.size and (int(values.min()) < 0 or int(values.max()) >= count)
        ):
            raise ValueError(f"Invalid streamline IDs in group '{name}'")
        members.update(map(int, values))
    return members
