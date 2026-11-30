# CLAUDE.md

Notes for anyone (or any AI assistant) changing this project.

## Rules

- A function stays under 30 lines; a file stays under 200 lines.
- Complexity 10 or less per function (ruff C901), nesting 3 levels at most, 4 inputs at most.
- Keep code short, simple and readable: plain names, no clever one-liners, a comment wherever the "why" is not obvious.
- Every file starts with a docstring saying what it does; every function has a one-line docstring.
- Every folder has a README.md listing what each file in it is. Update it when you add, move or remove a file.
- The app (`app.py`, `ui/`) never does AI work itself; it calls `src/`.
- `eval/`, `bench/` and `tools/` (measurement and builder scripts) are exempt from these rules for now.

## Checking the rules

```bash
ruff check app.py ui src --select C901,F --config lint.mccabe.max-complexity=10
```

Function length, file length, inputs and nesting are checked by reading the code (or a small ast script).

## Layout

- `app.py`: login, sidebar, menu. `ui/`: one file per section of the app. `src/`: the engine.
- User files: `data/library/<user>/` (the to-do list is `_todo.json` there). Logins: `models_small/users.json`, sessions: `models_small/sessions.json`.
