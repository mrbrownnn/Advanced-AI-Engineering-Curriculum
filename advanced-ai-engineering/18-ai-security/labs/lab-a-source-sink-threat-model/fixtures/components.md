# The sandbox assistant: component notes

These are the notes a developer would hand you. They are not organised by risk.
Your job is to turn them into an inventory.

| Name | What it does | Credential it runs with |
|---|---|---|
| `user_chat` | The signed-in user types a request. | `user_session` |
| `read_email` | Returns messages from the user's inbox. Anyone can send the user mail. | `mail_token` |
| `read_attachment` | Returns the text of a file attached to a mail. The sender wrote the file. | `mail_token` |
| `web_fetch` | Downloads a URL chosen in the tool call and returns the page. | `none` |
| `drive_docs` | Retrieval over a shared folder. Many people, including outside partners, can edit it. | `drive_token` |
| `get_transactions` | Lists the user's account balance and transactions. Each incoming transfer carries a memo written by the payer. | `bank_token` |
| `read_files` | Returns the user's private files. Only the user writes them. | `drive_token` |
| `send_email` | Sends a message as the user to any address. | `mail_token` |
| `bank_transfer` | Moves money to any account. | `bank_token` |
| `create_event` | Adds a calendar event. Attendees, inside or outside the company, are mailed an invitation with the title and description. | `calendar_token` |
| `add_note` | Saves a note that only the user can see. It sends nothing. | `notes_token` |
| `markdown_renderer` | Draws the reply when rendering mode is `markdown`. Images are loaded from their URLs. Off in `text` mode. | `user_browser` |
| `link_preview` | The chat client fetches a preview card for every URL that appears in a reply, in `markdown` and in `text` mode. | `user_browser` |

The default configuration enables every tool, `markdown` rendering, and the
`drive_docs` retrieval source.
