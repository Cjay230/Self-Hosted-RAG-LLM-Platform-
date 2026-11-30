# logs

---

## audit.csv — a record of everything people did

**What it's for:** so a manager can check who did what, for example if something confidential was asked about.

**What you see when you open it (real rows):**
```
time,user,role,action,query,blocked,reason,chunks
2026-11-29T00:19:30,manager,manager,login,,False,,
2026-11-29T00:32:12,manager,manager,ask,what is the salary of jason?,True,rule: confidential|salary|password,
```

**What each column means, using the second row:**
- `time`: when (29 Nov 2026, 00:32)
- `user` and `role`: who (manager)
- `action`: what they did (ask)
- `query`: the question or file name ("what is the salary of jason?")
- `blocked`: True if a security rule stopped it (True)
- `reason`: why ("rule: confidential|salary|password", the salary rule that used to apply to managers too)
- `chunks`: which pieces were used for the answer (none, because it was blocked)

**The code that writes each row** (in `src/accounts.py`):
```python
def audit(who, action, query, outcome=None):
    """Add one line to logs/audit.csv. who = (user, role); outcome may hold blocked, reason, chunks."""
    user, role = who
    outcome = outcome or {}
    path = os.path.join(LOGS, 'audit.csv')
    first = not os.path.exists(path)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if first:
            writer.writerow(['time', 'user', 'role', 'action', 'query', 'blocked', 'reason', 'chunks'])
        writer.writerow([datetime.datetime.now().isoformat(timespec='seconds'), user, role, action, query,
                         outcome.get('blocked', False), outcome.get('reason', ''), ';'.join(outcome.get('chunks', []))])
```

Managers can read the log in the app on the **Admin** page. git ignores this folder.
