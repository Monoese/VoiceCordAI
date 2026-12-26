"""How a model behaves in a call that several people share.

The wording follows the vendors' own guides:
https://developers.openai.com/api/docs/guides/live-prompting
https://aistudio.google.com/docs/live-api/duplex#tuning-duplex-behavior
"""

GROUP = (
    "Several people share this call. They also talk to each other, and you hear all of "
    "them in one audio stream.\n"
    "Respond when somebody asks you something or addresses you directly. "
    "Otherwise, keep listening.\n"
    "Do not treat a cough, music, or nearby conversation as a new request."
)

# Google wants these word for word, after everything else and in this order.
GEMINI_QUIET = (
    "Model backchannel frequency: LOW.\n"
    '- Do not emit mid-turn backchannels (e.g., "mm-hmm", "yeah", "right") while the '
    "user is speaking; remain completely silent until the user finishes their turn "
    "(unless explicitly asked to echo or confirm).\n\n"
    "Model interruption frequency: LOW.\n"
    "- Never interrupt the user mid-turn, finish their sentences, or chime in during "
    "pauses or stalls\u2014even if they state a factual error, planning contradiction, "
    "or safety hazard. Always wait until the user completely finishes their turn before "
    "responding (unless the user explicitly instructs you to interrupt or count down "
    "together)."
)


def with_group_rules(instructions: str, *more: str) -> str:
    return "\n\n".join(part for part in (instructions, GROUP, *more) if part)
