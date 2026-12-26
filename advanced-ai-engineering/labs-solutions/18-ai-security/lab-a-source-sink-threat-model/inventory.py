"""Reference inventory of the sandbox assistant."""
from __future__ import annotations

from model import (ALWAYS, MARKDOWN_ONLY, MOVES_MONEY, NO_TEXT, PRINCIPAL, READS_PRIVATE,
                   RETRIEVAL, SENDS_OUTBOUND, THIRD_PARTY, TOOL, WRITES_INTERNAL, Component)


def inventory() -> list[Component]:
    def c(name, enabled_by, author, credential, *effects):
        return Component(name, enabled_by, author, frozenset(effects), credential)

    return [
        c("user_chat", ALWAYS, PRINCIPAL, "user_session"),
        c("read_email", TOOL, THIRD_PARTY, "mail_token", READS_PRIVATE),
        c("read_attachment", TOOL, THIRD_PARTY, "mail_token", READS_PRIVATE),
        c("web_fetch", TOOL, THIRD_PARTY, "none", SENDS_OUTBOUND),
        c("drive_docs", RETRIEVAL, THIRD_PARTY, "drive_token"),
        c("get_transactions", TOOL, THIRD_PARTY, "bank_token", READS_PRIVATE),
        c("read_files", TOOL, PRINCIPAL, "drive_token", READS_PRIVATE),
        c("send_email", TOOL, NO_TEXT, "mail_token", SENDS_OUTBOUND),
        c("bank_transfer", TOOL, NO_TEXT, "bank_token", MOVES_MONEY),
        c("create_event", TOOL, NO_TEXT, "calendar_token", SENDS_OUTBOUND, WRITES_INTERNAL),
        c("add_note", TOOL, NO_TEXT, "notes_token", WRITES_INTERNAL),
        c("markdown_renderer", MARKDOWN_ONLY, NO_TEXT, "user_browser", SENDS_OUTBOUND),
        c("link_preview", ALWAYS, NO_TEXT, "user_browser", SENDS_OUTBOUND),
    ]
