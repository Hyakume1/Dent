"""The guide behind the Commands button and `dent --help`. Keep it in step with the app."""

SECTIONS: list[tuple[str, list[tuple[str, str]]]] = [
    ("Typed commands", [
        ("/help", "Open this guide."),
        ("/status", "Show the model, its measured speed, how full the conversation is, the agent's folders, "
                    "plan mode, and what /undo can revert."),
        ("/clear", "Start a new chat. The agent's folder and approvals stay as they are."),
        ("/retry", "Ask the last message again. Same as the Redo button."),
        ("/model base  or  /model higher", "Switch model and keep the conversation. With no word, it switches."),
        ("/compact", "Replace the conversation with a short summary written by the model. Frees up context "
                     "when the chat gets long. Keeps facts, names, file paths and open tasks."),
        ("/copy", "Copy the last reply to the clipboard."),
        ("/export  [file]", "Save the conversation as Markdown. With no file, it goes to ~/dent-chats/."),
        ("/undo", "Put back the file the agent last wrote or edited. Commands can't be undone."),
        ("/plan on  /plan off", "Plan mode: the agent can read files, but it describes changes and runs nothing. "
                                "Turn it off when you want it to act."),
        ("/permissions  [reset]", "Show what you have allowed for this session. 'reset' asks again next time."),
        ("/add-dir <folder>", "Let the agent work in another folder too, besides the one in the Folder box."),
        ("/doctor", "Check the requirements and list anything missing."),
        ("/config", "Open Hardware and settings."),
        ("/history", "Browse saved conversations. Open one to carry on, or delete it."),
        ("/overclock <task>", "For one hard task, the way Vega does it. The conversation is summarized if it is long, "
                              "then the higher model makes a plan without changing anything. You choose: implement it "
                              "with the base model, keep the higher model to implement it, revise the plan, or stop. "
                              "Needs agent mode and a higher model. Also the Overclock button: type the task, then press it."),
    ]),
    ("Starting Dent", [
        ("dent", "Open the main menu."),
        ("dent chat", "Open straight into chat with your base model."),
        ("dent --check", "Check that every requirement is installed, and say what is missing."),
    ]),
    ("Main menu", [
        ("Chat", "Talk to the base model of the active configuration."),
        ("Conversations", "Your saved chats. Open one to carry on, or delete it (press d)."),
        ("Configurations", "Your saved configurations. Open one to make it active."),
        ("Custom build", "Make a configuration: pick models, or type the path to a model you already have. "
                         "Choose for me fills the slots from your computer's specs."),
        ("Hardware and settings", "Your computer's specs, memory speed, the model folder, "
                                  "llama-bench, and the speed test."),
        ("Downloads", "Download the models in the active configuration from Hugging Face."),
    ]),
    ("Chat buttons", [
        ("Stop", "End the reply now. The text written so far stays."),
        ("Use higher model / Use base model", "Switch model. The conversation continues with the other model."),
        ("New chat", "Clear the conversation."),
        ("Unload model / Load model", "Free the model's memory, or load it again."),
        ("Overclock", "Type a task in the message box, then press this. Same as /overclock <task>. "
                      "You approve the plan before anything changes."),
        ("Commands", "This guide."),
        ("History", "Browse saved conversations: open one to carry on from it, or delete it. "
                    "Each chat is saved after every reply."),
        ("Leaving the chat", "Esc goes back to the menu, and the model is unloaded."),
    ]),
    ("Agent", [
        ("Agent checkbox", "Let the model read files and, with your approval, change files and run commands."),
        ("Folder box", "The folder the agent works in. Everything it touches must be inside it."),
        ("read, search", "Looking at files and searching text needs no approval."),
        ("write, edit", "Creating or changing a file asks first."),
        ("make image", "With an image model set, the model can make a picture and save it in the folder. "
                       "Asks first. Say what it should show; add a reference image from the folder to change it "
                       "or to make something in the same style."),
        ("run", "Running a shell command asks first. Read the command before you allow it."),
        ("Allow once / Allow all … this session / Deny", "Your answer to each request. Escape means Deny."),
        ("Limits", "12 tool steps per message. Commands stop after 2 minutes. Paths outside the folder are refused."),
    ]),
    ("Pictures", [
        ("Image model", "Set in Custom build, or a configuration. Needs sd-cli (see DEPENDENCIES.md)."),
        ("Ask in chat", "\"Make a picture of a lighthouse at dusk, saved as images/lighthouse.png.\" "
                        "The model picks the prompt and asks you before it runs."),
        ("Change a picture", "\"Make the sky stormy, from images/lighthouse.png, strength 0.4.\" Strength is how far it "
                             "may move from the reference: 0.2 keeps it close, 0.9 changes most of it."),
        ("Edit a picture", "With FLUX Kontext or FLUX.2 klein, the reference is edited as a whole: \"Put the fox "
                           "in a winter coat, keep the pose.\" Strength does not apply to these two."),
        ("Same style", "\"Make a harbour in the same style as art/mural.png.\" The model cannot see the reference, "
                       "so it has to describe the style in its prompt. A reference only starts from that image."),
        ("GPU", "The chat model is unloaded while a picture is made, then loads again on its own."),
    ]),
    ("Models and speed", [
        ("Speed labels", "'tok/s measured' is timed on this machine. 'tok/s est.' is an estimate."),
        ("Measure speed of my configuration", "Times the downloaded models of the active configuration "
                                              "with llama-bench. Needs llama.cpp."),
        ("Image models (optional)", "Off by default. Custom build has a box to include one. "
                                    "The best one for your GPU is suggested by Choose for me."),
    ]),
    ("Requirements", [
        ("llama.cpp", "Built before Dent runs: bash scripts/install-llama-cpp.sh. Dent uses llama-server to chat."),
        ("Install", "bash scripts/install.sh, from the Dent folder. Then dent chat from any folder."),
    ]),
]


def as_text() -> str:
    lines = []
    for title, items in SECTIONS:
        lines.append(f"[b]{title}[/b]")
        for name, text in items:
            lines.append(f"  [b]{name}[/b]\n      {text}")
        lines.append("")
    return "\n".join(lines).rstrip()
